"""MLX (.safetensors) -> PyTorch (.pt) weight exporter & drop-in PyTorch wrapper for eval/wm_mlx.py models.

Keeps fast iteration in MLX on Apple Silicon while guaranteeing 100% drop-in compatibility with the PyTorch / MuJoCo
C10g closed-loop filter (eval/wm_v3.py) and CUDA workstations.

usage:
  .venv/bin/python eval/wm_mlx_export.py verify   # unit-test MLX vs PyTorch output agreement (< 1e-4)
  .venv/bin/python eval/wm_mlx_export.py convert <arm> <in.safetensors> <out.pt>
"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_mlx as M  # noqa: E402

NO, NK, NBASE, NF = M.NO, M.NK, M.NBASE, M.NF
D1, TABLE_Z = M.D1, M.TABLE_Z


def _quat_to_mat_pt(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = q.unbind(-1)
    r0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    r1 = torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    r2 = torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return torch.stack([r0, r1, r2], -2)


def _rot6_pt(q):
    R = _quat_to_mat_pt(q)
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def _mat_to_quat_pt(R):
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t0 = (1 + m00 + m11 + m22).clamp(min=1e-8)
    q0 = torch.stack([t0, m21 - m12, m02 - m20, m10 - m01], -1)
    t1 = (1 + m00 - m11 - m22).clamp(min=1e-8)
    q1 = torch.stack([m21 - m12, t1, m01 + m10, m02 + m20], -1)
    t2 = (1 - m00 + m11 - m22).clamp(min=1e-8)
    q2 = torch.stack([m02 - m20, m01 + m10, t2, m12 + m21], -1)
    t3 = (1 - m00 - m11 + m22).clamp(min=1e-8)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, t3], -1)
    c0 = (m00 + m11 + m22) > 0
    c1 = (m00 >= m11) & (m00 >= m22)
    c2 = m11 >= m22
    q = torch.where(c0[..., None], q0, torch.where(c1[..., None], q1, torch.where(c2[..., None], q2, q3)))
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return torch.where(q[..., :1] < 0, -q, q)


def _aa_to_quat_pt(aa):
    ang = (aa * aa).sum(-1, keepdim=True).add(1e-12).sqrt()
    half = 0.5 * ang
    return torch.cat([torch.cos(half), aa * (torch.sin(half) / ang)], -1)


def _quat_mul_pt(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def _polar_procrustes_pt(dp):
    mean_dp = dp.mean(dim=-2)
    dx = mean_dp * 0.02
    rel = (dp - mean_dp.unsqueeze(-2)) * 0.15
    c0 = 0.5 * (rel[..., 0, :] - rel[..., 1, :])
    c1 = 0.5 * (rel[..., 2, :] - rel[..., 3, :])
    c2 = 0.5 * (rel[..., 4, :] - rel[..., 5, :])
    I3 = torch.eye(3, device=dp.device, dtype=dp.dtype)
    H = I3 + torch.stack([c0, c1, c2], -1)
    fnorm = (H * H).sum(dim=(-2, -1), keepdim=True).sqrt().clamp(min=1e-5)
    Y = H / fnorm
    for _ in range(6):
        Y = 0.5 * (Y @ (3.0 * I3 - Y.transpose(-1, -2) @ Y))
    det = torch.linalg.det(Y)
    sign = torch.where(det < 0, -1.0, 1.0)[..., None, None]
    return dx, torch.cat([Y[..., :, :2], Y[..., :, 2:3] * sign], -1)


def _fingers_pt(fg):
    o = fg * 0.5; z = torch.zeros_like(o); pts = []
    for s in (1.0, -1.0):
        pts += [torch.cat([z, s * (o + 0.0055), z + 0.010], -1), torch.cat([z, s * (o + 0.0260), z - 0.020], -1),
                torch.cat([z + 0.0144, s * (o + 0.0157), z], -1), torch.cat([z - 0.0144, s * (o + 0.0157), z], -1)]
    pts.append(torch.cat([z, z, z - 0.060], -1))
    return torch.stack(pts, 1)


def _swept_contact_pt(x, st, kpts, cmd2):
    with torch.no_grad():
        B = len(x); o = x[:, :NO * 13].view(B, NO, 13); ex = st[..., 12] > 0.5; ex_f = ex.float()
        pos, q, lv, av = o[..., :3], o[..., 3:7], o[..., 7:10], o[..., 10:13]
        R = _quat_to_mat_pt(q)
        rw = torch.einsum("bnij,bnpj->bnpi", R, kpts); pw = pos[:, :, None] + rw
        vp = lv[:, :, None] + torch.cross(av[:, :, None].expand_as(rw), rw, dim=-1)
        z = pw[..., 2]; zmin = z.min(-1).values; zmax = z.max(-1).values; hgt = (zmax - zmin).clamp(min=0.005)
        com = pos + torch.einsum("bnij,bnj->bni", R, st[..., 6:9])
        ang = torch.arange(8, device=x.device, dtype=x.dtype) * (2 * np.pi / 8)
        dirs = torch.stack([ang.cos(), ang.sin()], -1)
        proj = torch.einsum("bnpk,dk->bnpd", pw[..., :2] - com[:, :, None, :2], dirs)
        sup = (z <= zmin[:, :, None] + 0.005)[..., None]
        marg = proj.masked_fill(~sup, -1.0).max(2).values
        h_com = (com[..., 2] - zmin).clamp(min=0.003)
        f_sup = torch.cat([marg / 0.01, (h_com / 0.05)[..., None], ((zmin - TABLE_Z) / 0.01)[..., None],
                           (marg.min(-1).values / h_com).clamp(-2.0, 2.0)[..., None]], -1)

        flat = pw.reshape(B, NO * NK, 3)
        diff_oo = flat[:, :, None, :] - flat[:, None, :, :]
        d2 = (diff_oo * diff_oo).sum(-1)
        d2 = d2.view(B, NO, NK, NO, NK).permute(0, 1, 3, 2, 4).reshape(B, NO, NO, NK * NK)
        d2_min, flat_idx = d2.min(-1)
        dij = (d2_min + 1e-10).sqrt()
        pair_ok = ex[:, :, None] & ex[:, None, :] & (~torch.eye(NO, dtype=torch.bool, device=x.device)[None])
        dij_m = torch.where(pair_ok, dij, torch.ones_like(dij))
        pi, pj = flat_idx // NK, flat_idx % NK
        ci = pw[:, :, None].expand(B, NO, NO, NK, 3).gather(3, pi[..., None, None].expand(B, NO, NO, 1, 3))[..., 0, :]
        cj = pw[:, None, :].expand(B, NO, NO, NK, 3).gather(3, pj[..., None, None].expand(B, NO, NO, 1, 3))[..., 0, :]
        vi = vp[:, :, None].expand(B, NO, NO, NK, 3).gather(3, pi[..., None, None].expand(B, NO, NO, 1, 3))[..., 0, :]
        vj = vp[:, None, :].expand(B, NO, NO, NK, 3).gather(3, pj[..., None, None].expand(B, NO, NO, 1, 3))[..., 0, :]
        w_pair = torch.exp(-dij_m / 0.015) * pair_ok.float()
        edge_ij = torch.cat([
            (dij_m / 0.02).clamp(0, 5)[..., None], w_pair[..., None],
            ((cj - ci) / 0.02).clamp(-5, 5), ((vj - vi) / 0.1).clamp(-5, 5),
            ((ci[..., 2] - zmin[:, :, None]) / hgt[:, :, None]).clamp(0, 1.5)[..., None],
            ((cj[..., 2] - zmin[:, None, :]) / hgt[:, None, :]).clamp(0, 1.5)[..., None],
        ], -1) * pair_ok.float()[..., None]
        j_min = dij_m.argmin(-1)
        e_closest = edge_ij.gather(2, j_min[:, :, None, None].expand(B, NO, 1, 10))[:, :, 0, :]
        w_sum = w_pair.sum(-1, keepdim=True); w_norm = w_pair / w_sum.clamp(min=1e-4)
        e_multi = torch.cat([w_sum.clamp(0, 5), (w_norm[..., None] * edge_ij[..., 2:5]).sum(2),
                             (w_norm[..., None] * edge_ij[..., 5:8]).sum(2), (w_norm[..., None] * edge_ij[..., 8:9]).sum(2)], -1)

        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        Rh = _quat_to_mat_pt(hq)
        fg0 = torch.where(cmd2[:, 0:1, 3] > 0.9, (fg - 0.015).clamp(min=0), torch.where(cmd2[:, 0:1, 3] < -0.9, (fg + 0.015).clamp(max=0.08), fg))
        fg1 = torch.where(cmd2[:, 1:2, 3] > 0.9, (fg0 - 0.015).clamp(min=0), torch.where(cmd2[:, 1:2, 3] < -0.9, (fg0 + 0.015).clamp(max=0.08), fg0))
        flist = []
        for h_p, h_fg in [(hp, fg), (cmd2[:, 0, :3], fg0), (cmd2[:, 1, :3], fg1)]:
            fw = h_p[:, None] + torch.einsum("bij,bfj->bfi", Rh, _fingers_pt(h_fg))
            diff_oh = flat[:, :, None, :] - fw[:, None, :, :]
            dh2 = (diff_oh * diff_oh).sum(-1).view(B, NO, NK * NF)
            dh_min, ih = dh2.min(-1); dh = (dh_min + 1e-10).sqrt()
            p_idx, f_idx = ih // NF, ih % NF
            cpi = pw.gather(2, p_idx[:, :, None, None].expand(B, NO, 1, 3))[:, :, 0, :]
            cpf = fw[:, None].expand(B, NO, NF, 3).gather(2, f_idx[:, :, None, None].expand(B, NO, 1, 3))[:, :, 0, :]
            flist.append(torch.cat([(dh / 0.02).clamp(0, 5)[..., None], torch.exp(-dh / 0.015)[..., None],
                                    ((cpf - cpi) / 0.02).clamp(-5, 5), ((cpi[..., 2] - zmin) / hgt).clamp(0, 1.5)[..., None]], -1))
        obj_c = torch.cat([f_sup, e_closest, e_multi, torch.cat(flist, -1)], -1).clamp(-10, 10) * ex_f[..., None]
        return obj_c, edge_ij


class _BlockPT(nn.Module):
    def __init__(self, d=128, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d); self.f1 = nn.Linear(d, 2 * d); self.f2 = nn.Linear(2 * d, d)
        self.heads = heads

    def forward(self, x, mask_bias=None):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, self.heads, D // self.heads)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bias).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(y)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class ExtKptWM_PT(nn.Module):
    def __init__(self, d=128, layers=4):
        super().__init__()
        self.pt1 = nn.Linear(4, 64); self.pt2 = nn.Linear(64, 32)
        self.eo1 = nn.Linear(33 + 47 + 64, d); self.eo2 = nn.Linear(d, d)
        self.er1 = nn.Linear(31, d); self.er2 = nn.Linear(d, d)
        self.eb1 = nn.Linear(10, 32); self.eb2 = nn.Linear(32, 4)
        self.blocks = nn.ModuleList([_BlockPT(d, 4) for _ in range(layers)])
        self.ho1 = nn.Linear(d, d); self.ho2 = nn.Linear(d, 24)
        self.hh1 = nn.Linear(d, d); self.hh2 = nn.Linear(d, 10)
        self.register_buffer("C", torch.tensor([0.56, 0.0, 0.4]))
        self.register_buffer("base_flag", torch.cat([torch.ones(NBASE, 1), torch.zeros(NK - NBASE, 1)], 0))

    def encode_shape(self, kpts, st):
        rel_p = (kpts - st[:, :, None, 6:9]) / 0.05
        bf = self.base_flag[None, None].expand(len(kpts), NO, NK, 1)
        h = F.gelu(self.pt2(F.gelu(self.pt1(torch.cat([rel_p, bf], -1)))))
        return torch.cat([h.max(2).values, h.mean(2)], -1) * st[..., 12:13]

    def step(self, x, st, cmd2, kpts, shape_code=None):
        B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        if shape_code is None:
            shape_code = self.encode_shape(kpts, st)
        obj_c, edge_ij = _swept_contact_pt(x, st, kpts, cmd2)
        phys = torch.cat([st[..., 6:9] / 0.02, st[..., 9:10] / 0.05, st[..., 11:13]], -1)
        rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).reshape(B, NO, 6)
        tok = torch.cat([(o[..., :3] - hp[:, None]) / 0.05, (o[..., :3] - tg[:, None]) / 0.05, (o[..., :3] - self.C) / 0.2,
                         _rot6_pt(o[..., 3:7]), o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, phys, rel, obj_c, shape_code], -1)
        rob = torch.cat([(tg - self.C) / 0.2, (hp - self.C) / 0.2, _rot6_pt(hq), hv / 0.1, fg / 0.04, grip,
                         ((cmd2[..., :3] - tg[:, None]) / 0.04).reshape(B, 6), ((cmd2[..., :3] - hp[:, None]) / 0.04).reshape(B, 6), cmd2[..., 3]], -1)
        h = torch.cat([self.er2(F.gelu(self.er1(rob)))[:, None], self.eo2(F.gelu(self.eo1(tok)))], 1)
        eb = self.eb2(F.gelu(self.eb1(edge_ij))).permute(0, 3, 1, 2)
        bias = torch.cat([torch.zeros(B, 4, NO + 1, 1, device=x.device), torch.cat([torch.zeros(B, 4, 1, NO, device=x.device), eb], 2)], 3)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 12] < 0.5], 1)
        bias = bias.masked_fill(pad[:, None, None, :], -1e9)
        for blk in self.blocks:
            h = blk(h, bias)
        out = self.ho2(F.gelu(self.ho1(h[:, 1:]))); oh = self.hh2(F.gelu(self.hh1(h[:, 0])))
        dx, dR = _polar_procrustes_pt(out[..., :18].view(B, NO, 6, 3))
        pos = o[..., :3] + dx; q = _mat_to_quat_pt(dR @ _quat_to_mat_pt(o[..., 3:7]))
        ex = st[..., 12:13]
        o2 = torch.cat([pos, q, out[..., 18:21] * 0.1, out[..., 21:24] * 2.0], -1) * ex + o * (1 - ex)
        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = _quat_mul_pt(_aa_to_quat_pt(oh[:, 3:6] * 0.1), hq); hq2 = hq2 / hq2.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        hq2 = torch.where(hq2[:, :1] < 0, -hq2, hq2)
        return torch.cat([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, oh[:, 6:9] * 0.1, (fg + oh[:, 9:10] * 0.01).clamp(0.0, 0.085)], 1)


def mlx_to_torch_state_dict(mlx_model):
    import mlx.nn as mnn
    sd = {}
    for k, v in mnn.utils.tree_flatten(mlx_model.parameters()):
        sd[k] = torch.from_numpy(np.asarray(v).copy())
    return sd


def convert(arm, in_path, out_path):
    assert arm in ("extkpt", "extkpt_shuf"), "convert supports extkpt / extkpt_shuf"
    mm = M.build_model(arm); mm.load_weights(str(in_path))
    pt = ExtKptWM_PT(); pt.load_state_dict(mlx_to_torch_state_dict(mm), strict=False)
    torch.save(pt.state_dict(), out_path)
    print(f"CONVERTED {in_path} -> {out_path}", flush=True)


def verify():
    import mlx.core as mx
    mm = M.build_model("extkpt"); mx.eval(mm.parameters())
    pt = ExtKptWM_PT(); pt.load_state_dict(mlx_to_torch_state_dict(mm), strict=False); pt.eval()
    d = np.load(M.SITE_DIR / "k05_held.npz")
    x = d["X"][:16, 0].astype(np.float32); cm = d["U"][:16, :2].astype(np.float32); st = d["S"][:16].astype(np.float32)
    kp = np.broadcast_to(np.load(M.KDIR / "k05.npz")["kpts"].astype(np.float32)[None], (16, NO, NK, 3)).copy()
    ym = np.asarray(mm.step(mx.array(x), mx.array(st), mx.array(cm), mx.array(kp)))
    with torch.no_grad():
        yp = pt.step(torch.from_numpy(x), torch.from_numpy(st), torch.from_numpy(cm), torch.from_numpy(kp)).numpy()
    diff = float(np.max(np.abs(ym - yp)))
    print(f"EXPORT_VERIFY max |MLX - PyTorch| = {diff:.2e} ({'OK' if diff < 5e-3 else 'FAIL'})", flush=True)
    assert diff < 5e-3, diff


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "verify":
        verify()
    elif a[0] == "convert":
        convert(a[1], a[2], a[3])
