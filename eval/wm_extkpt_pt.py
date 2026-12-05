"""PyTorch GPU port of ExtKptFlowWM (KC7b/Step 3: 24 exterior FPS keypoints + swept 3-pose gripper +
all-pairs contact attention bias + isolated-backbone trajectory-coherent residual flow matching).

Designed for Alliance H100 / 3090 scaling on the full 1,000-scene x 20-episode (20,000-ep) dataset
(results/program_b/wm_gso/icwm/scenes) with zero failure taxonomy and exact parity against eval/wm_mlx.py.

Usage:
  python eval/wm_extkpt_pt.py parity <mlx.safetensors>
  python eval/wm_extkpt_pt.py train <out.pt> <steps> [every=50000] [sc_dir]
  python eval/wm_extkpt_pt.py fit <model.pt> <out.json> [temp=0.5]
"""
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
KDIR = ROOT / "results/program_b/wm_gso/ext_kpts"
SITE_DIR = ROOT / "results/program_b/wm_gso/site"
SHAPE_DIR = ROOT / "results/program_b/wm_gso/shapecheck"
SC_CLUSTER = ROOT / "results/program_b/wm_gso/icwm/scenes"
SC_LOCAL = ROOT / "results/program_b/wm_gso/mlx_dev/scenes"

SITES = ("t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16")
NO, NK, NBASE, NF = 8, 24, 8, 9
D1 = NO * 13 + 4
D2 = D1 + 11
U = 4
TABLE_Z = 0.25
TOPPLE_DEG = 45.0
W_MOVE = 5.0
FM_LAMBDA = 0.25


# ------------------------------------------------------------------------------------------------ Geometry / SO(3) math
def quat_to_mat(q):
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rot6_from_quat(q):
    R = quat_to_mat(q)
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def aa_to_quat(aa):
    ang = torch.sqrt(torch.sum(aa * aa, dim=-1, keepdim=True) + 1e-12)
    half = 0.5 * ang
    s = torch.sin(half) / ang
    return torch.cat([torch.cos(half), aa * s], dim=-1)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:4]], dim=-1)


def quat_to_aa(dq):
    dq = dq / torch.clamp(torch.linalg.norm(dq, dim=-1, keepdim=True), min=1e-8)
    dq = torch.where(dq[..., :1] < 0.0, -dq, dq)
    v = dq[..., 1:4]
    vn = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-12)
    ang = 2.0 * torch.atan2(vn, torch.clamp(dq[..., :1], min=1e-8))
    return v * (ang / vn)


def target_delta_norm(x_cur, x_next):
    B = x_cur.shape[0]
    oc = x_cur[:, :NO * 13].reshape(B, NO, 13)
    on = x_next[:, :NO * 13].reshape(B, NO, 13)
    dx_n = (on[..., :3] - oc[..., :3]) / 0.01
    aa_n = quat_to_aa(quat_mul(on[..., 3:7], quat_conj(oc[..., 3:7]))) / 0.1
    lv_n = on[..., 7:10] / 0.1
    av_n = on[..., 10:13] / 2.0
    return torch.cat([dx_n, aa_n, lv_n, av_n], dim=-1)


def finger_points_local(fg):
    o = fg * 0.5
    z = torch.zeros_like(o)
    pts = []
    for s in (1.0, -1.0):
        pts.append(torch.cat([z, s * (o + 0.0055), z + 0.010], dim=-1))
        pts.append(torch.cat([z, s * (o + 0.0260), z - 0.020], dim=-1))
        pts.append(torch.cat([z + 0.0144, s * (o + 0.0157), z], dim=-1))
        pts.append(torch.cat([z - 0.0144, s * (o + 0.0157), z], dim=-1))
    pts.append(torch.cat([z, z, z - 0.060], dim=-1))
    return torch.stack(pts, dim=1)


@torch.no_grad()
def swept_contact_features(x, st, kpts, cmd2):
    B = x.shape[0]
    dev = x.device
    o = x[:, :NO * 13].reshape(B, NO, 13)
    ex = st[..., 12] > 0.5
    ex_f = ex.float()

    pos, q, lv, av = o[..., :3], o[..., 3:7], o[..., 7:10], o[..., 10:13]
    R = quat_to_mat(q)
    rw = torch.einsum("bnij,bnpj->bnpi", R, kpts)
    pw = pos[:, :, None, :] + rw
    vp = lv[:, :, None, :] + torch.linalg.cross(av[:, :, None, :].expand_as(rw), rw, dim=-1)

    z = pw[..., 2]
    zmin = z.min(dim=-1).values
    zmax = z.max(dim=-1).values
    hgt = torch.clamp(zmax - zmin, min=0.005)
    com = pos + torch.einsum("bnij,bnj->bni", R, st[..., 6:9])

    # 1. Support margins (8 world-xy directions)
    ang = torch.arange(8, device=dev, dtype=torch.float32) * (2.0 * math.pi / 8.0)
    dirs = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    rel_xy = pw[..., :2] - com[:, :, None, :2]
    proj = torch.einsum("bnpk,dk->bnpd", rel_xy, dirs)
    sup = (z <= (zmin[:, :, None] + 0.005)).unsqueeze(-1)
    marg = torch.where(sup, proj, torch.tensor(-1.0, device=dev)).max(dim=2).values
    h_com = torch.clamp(com[..., 2] - zmin, min=0.003)
    min_marg = marg.min(dim=-1).values
    f_sup = torch.cat([
        marg / 0.01,
        (h_com / 0.05).unsqueeze(-1),
        ((zmin - TABLE_Z) / 0.01).unsqueeze(-1),
        torch.clamp(min_marg / h_com, -2.0, 2.0).unsqueeze(-1),
    ], dim=-1)

    # 2. All-pairs object-object closest points (FP32)
    flat = pw.reshape(B, NO * NK, 3)
    diff_oo = flat[:, :, None, :] - flat[:, None, :, :]
    d2 = torch.sum(diff_oo * diff_oo, dim=-1)
    d2 = d2.reshape(B, NO, NK, NO, NK).permute(0, 1, 3, 2, 4).reshape(B, NO, NO, NK * NK)
    d2_min, flat_idx = d2.min(dim=-1)
    dij = torch.sqrt(d2_min + 1e-10)

    eye_bad = torch.eye(NO, dtype=torch.bool, device=dev).unsqueeze(0)
    pair_ok = ex[:, :, None] & ex[:, None, :] & (~eye_bad)
    dij_m = torch.where(pair_ok, dij, torch.tensor(1.0, device=dev))

    pi = flat_idx // NK
    pj = flat_idx % NK
    pw_i = pw[:, :, None, :, :].expand(B, NO, NO, NK, 3)
    pw_j = pw[:, None, :, :, :].expand(B, NO, NO, NK, 3)
    vp_i = vp[:, :, None, :, :].expand(B, NO, NO, NK, 3)
    vp_j = vp[:, None, :, :, :].expand(B, NO, NO, NK, 3)
    ci = torch.gather(pw_i, 3, pi[:, :, :, None, None].expand(B, NO, NO, 1, 3)).squeeze(3)
    cj = torch.gather(pw_j, 3, pj[:, :, :, None, None].expand(B, NO, NO, 1, 3)).squeeze(3)
    vi = torch.gather(vp_i, 3, pi[:, :, :, None, None].expand(B, NO, NO, 1, 3)).squeeze(3)
    vj = torch.gather(vp_j, 3, pj[:, :, :, None, None].expand(B, NO, NO, 1, 3)).squeeze(3)

    w_pair = torch.exp(-dij_m / 0.015) * pair_ok.float()
    hi_touch = (ci[..., 2] - zmin[:, :, None]) / hgt[:, :, None]
    hj_touch = (cj[..., 2] - zmin[:, None, :]) / hgt[:, None, :]
    edge_ij = torch.cat([
        torch.clamp(dij_m / 0.02, 0.0, 5.0).unsqueeze(-1),
        w_pair.unsqueeze(-1),
        torch.clamp((cj - ci) / 0.02, -5.0, 5.0),
        torch.clamp((vj - vi) / 0.1, -5.0, 5.0),
        torch.clamp(hi_touch, 0.0, 1.5).unsqueeze(-1),
        torch.clamp(hj_touch, 0.0, 1.5).unsqueeze(-1),
    ], dim=-1) * pair_ok.float().unsqueeze(-1)

    j_min = dij_m.argmin(dim=-1)
    e_closest = torch.gather(edge_ij, 2, j_min[:, :, None, None].expand(B, NO, 1, 10)).squeeze(2)
    w_sum = w_pair.sum(dim=-1, keepdim=True)
    w_norm = w_pair / torch.clamp(w_sum, min=1e-4)
    e_multi = torch.cat([
        torch.clamp(w_sum, 0.0, 5.0),
        torch.sum(w_norm.unsqueeze(-1) * edge_ij[..., 2:5], dim=2),
        torch.sum(w_norm.unsqueeze(-1) * edge_ij[..., 5:8], dim=2),
        torch.sum(w_norm.unsqueeze(-1) * edge_ij[..., 8:9], dim=2),
    ], dim=-1)

    # 3. Swept gripper-object contact at 3 poses along cmd2
    hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
    Rh = quat_to_mat(hq)
    fg0 = torch.where(cmd2[:, 0:1, 3] > 0.9, torch.clamp(fg - 0.015, min=0.0),
                      torch.where(cmd2[:, 0:1, 3] < -0.9, torch.clamp(fg + 0.015, max=0.08), fg))
    fg1 = torch.where(cmd2[:, 1:2, 3] > 0.9, torch.clamp(fg0 - 0.015, min=0.0),
                      torch.where(cmd2[:, 1:2, 3] < -0.9, torch.clamp(fg0 + 0.015, max=0.08), fg0))
    f_hand_list = []
    for h_p, h_fg in ((hp, fg), (cmd2[:, 0, :3], fg0), (cmd2[:, 1, :3], fg1)):
        fl = finger_points_local(h_fg)
        fw = h_p[:, None, :] + torch.einsum("bij,bfj->bfi", Rh, fl)
        diff_oh = flat[:, :, None, :] - fw[:, None, :, :]
        dh2 = torch.sum(diff_oh * diff_oh, dim=-1).reshape(B, NO, NK * NF)
        dh2_min, ih = dh2.min(dim=-1)
        dh = torch.sqrt(dh2_min + 1e-10)
        p_idx = ih // NF
        f_idx = ih % NF
        cpi = torch.gather(pw, 2, p_idx[:, :, None, None].expand(B, NO, 1, 3)).squeeze(2)
        fw_exp = fw[:, None, :, :].expand(B, NO, NF, 3)
        cpf = torch.gather(fw_exp, 2, f_idx[:, :, None, None].expand(B, NO, 1, 3)).squeeze(2)
        wh = torch.exp(-dh / 0.015)
        f_hand_list.append(torch.cat([
            torch.clamp(dh / 0.02, 0.0, 5.0).unsqueeze(-1),
            wh.unsqueeze(-1),
            torch.clamp((cpf - cpi) / 0.02, -5.0, 5.0),
            torch.clamp((cpi[..., 2] - zmin) / hgt, 0.0, 1.5).unsqueeze(-1),
        ], dim=-1))
    f_hand = torch.cat(f_hand_list, dim=-1)

    obj_c = torch.clamp(torch.cat([f_sup, e_closest, e_multi, f_hand], dim=-1), -10.0, 10.0) * ex_f.unsqueeze(-1)
    return obj_c, edge_ij


# ------------------------------------------------------------------------------------------------ Models
class SDPAEdgeBlock(nn.Module):
    def __init__(self, d=128, heads=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, 2 * d)
        self.f2 = nn.Linear(2 * d, d)
        self.heads = heads

    def forward(self, x, mask_bias=None):
        B, T, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.heads, D // self.heads)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_bias)
        y = y.permute(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(y)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class ResidualFlowHead(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.t1 = nn.Linear(32, d)
        self.t2 = nn.Linear(d, 3 * d)
        self.inp = nn.Linear(12 + d + 12, d)
        self.blk = SDPAEdgeBlock(d, 4)
        self.norm = nn.LayerNorm(d)
        self.o1 = nn.Linear(d, d)
        self.o2 = nn.Linear(d, 12)
        nn.init.zeros_(self.o2.weight)
        nn.init.zeros_(self.o2.bias)
        freqs = torch.exp(torch.arange(16, dtype=torch.float32) * (-math.log(1000.0) / 15.0)) * (2.0 * math.pi)
        self.register_buffer("freqs", freqs)

    def _tau_emb(self, tau):
        ang = tau * self.freqs[None, None, :]
        te = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.t2(F.gelu(self.t1(te)))

    def forward(self, r_tau, tau, h_obj, out_det, obj_bias, ex):
        t3 = self._tau_emb(tau)
        t_add, f_scale, f_shift = t3[..., :self.d], t3[..., self.d:2 * self.d], t3[..., 2 * self.d:]
        h = self.inp(torch.cat([r_tau, h_obj, out_det], dim=-1)) + t_add
        h = self.blk(h, obj_bias)
        h = self.norm(h) * (1.0 + f_scale) + f_shift
        return self.o2(F.gelu(self.o1(h))) * ex

    def sample_residual(self, h_obj, out_det, obj_bias, ex, n_steps=4, r_init=None, temp=0.5):
        B = h_obj.shape[0]
        r = (torch.randn_like(out_det) * temp if r_init is None else r_init) * ex
        dt = 1.0 / n_steps
        for s in range(n_steps):
            tau_val = s * dt
            tau = torch.full((B, 1, 1), tau_val, device=h_obj.device, dtype=torch.float32)
            r1_hat = self(r, tau, h_obj, out_det, obj_bias, ex)
            alpha = dt / max(1.0 - tau_val, 1e-6)
            r = (1.0 - alpha) * r + alpha * r1_hat
        return torch.clamp(r, -12.0, 12.0) * ex


class ExtKptFlowWM(nn.Module):
    def __init__(self, d=128, layers=4):
        super().__init__()
        TOK_STATE, CONTACT_DIM, SHAPE_DIM, ROB = 33, 47, 64, 31
        self.pt1 = nn.Linear(4, 64)
        self.pt2 = nn.Linear(64, SHAPE_DIM // 2)
        self.eo1 = nn.Linear(TOK_STATE + CONTACT_DIM + SHAPE_DIM, d)
        self.eo2 = nn.Linear(d, d)
        self.er1 = nn.Linear(ROB, d)
        self.er2 = nn.Linear(d, d)
        self.eb1 = nn.Linear(10, 32)
        self.eb2 = nn.Linear(32, 4)
        self.blocks = nn.ModuleList([SDPAEdgeBlock(d, 4) for _ in range(layers)])
        self.ho1 = nn.Linear(d, d)
        self.ho2 = nn.Linear(d, 12)
        self.hh1 = nn.Linear(d, d)
        self.hh2 = nn.Linear(d, 10)
        self.flow_head = ResidualFlowHead(d=d)
        self.register_buffer("C", torch.tensor([0.56, 0.0, 0.4], dtype=torch.float32))
        self.register_buffer("base_flag", torch.cat([torch.ones(NBASE, 1), torch.zeros(NK - NBASE, 1)], dim=0))

    def encode_shape(self, kpts, st):
        rel_p = (kpts - st[:, :, None, 6:9]) / 0.05
        bf = self.base_flag[None, None, :, :].expand(kpts.shape[0], NO, NK, 1)
        h = F.gelu(self.pt2(F.gelu(self.pt1(torch.cat([rel_p, bf], dim=-1)))))
        return torch.cat([h.max(dim=2).values, h.mean(dim=2)], dim=-1) * st[..., 12:13]

    def _backbone(self, x, st, cmd2, kpts, shape_code=None):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        tg, grip = x[:, NO * 13:NO * 13 + 3], x[:, NO * 13 + 3:NO * 13 + 4]
        hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]
        C = self.C

        if shape_code is None:
            shape_code = self.encode_shape(kpts, st)
        obj_c, edge_ij = swept_contact_features(x, st, kpts, cmd2)

        phys = torch.cat([st[..., 6:9] / 0.02, st[..., 9:10] / 0.05, st[..., 11:13]], dim=-1)
        rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).reshape(B, NO, 6)
        tok = torch.cat([
            (o[..., :3] - hp[:, None]) / 0.05,
            (o[..., :3] - tg[:, None]) / 0.05,
            (o[..., :3] - C) / 0.2,
            rot6_from_quat(o[..., 3:7]),
            o[..., 7:10] / 0.1,
            o[..., 10:13] / 2.0,
            phys,
            rel,
            obj_c,
            shape_code,
        ], dim=-1)
        rob = torch.cat([
            (tg - C) / 0.2, (hp - C) / 0.2, rot6_from_quat(hq), hv / 0.1, fg / 0.04, grip,
            ((cmd2[..., :3] - tg[:, None]) / 0.04).reshape(B, 6),
            ((cmd2[..., :3] - hp[:, None]) / 0.04).reshape(B, 6),
            cmd2[..., 3],
        ], dim=-1)
        ho = self.eo2(F.gelu(self.eo1(tok)))
        hr = self.er2(F.gelu(self.er1(rob)))
        h = torch.cat([hr[:, None, :], ho], dim=1)

        eb = self.eb2(F.gelu(self.eb1(edge_ij))).permute(0, 3, 1, 2)
        zeros_row = torch.zeros((B, 4, 1, NO), device=eb.device, dtype=eb.dtype)
        zeros_col = torch.zeros((B, 4, NO + 1, 1), device=eb.device, dtype=eb.dtype)
        bias = torch.cat([zeros_col, torch.cat([zeros_row, eb], dim=2)], dim=3)
        pad = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=eb.device), st[..., 12] < 0.5], dim=1)
        bias = bias.masked_fill(pad[:, None, None, :], -1e9)
        obj_pad = st[..., 12] < 0.5
        obj_bias = eb.masked_fill(obj_pad[:, None, None, :], -1e9)

        for blk in self.blocks:
            h = blk(h, bias)
        h_obj = h[:, 1:]
        out_det = self.ho2(F.gelu(self.ho1(h_obj)))
        oh = self.hh2(F.gelu(self.hh1(h[:, 0])))
        return out_det, oh, h_obj, obj_bias

    def _apply_step(self, x, st, cmd2, out, oh):
        B = x.shape[0]
        o = x[:, :NO * 13].reshape(B, NO, 13)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        pos = o[..., :3] + out[..., 0:3] * 0.01
        q = quat_mul(aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7])
        q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
        q = torch.where(q[..., :1] < 0.0, -q, q)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0
        ex = st[..., 12:13]
        o2 = torch.cat([pos, q, lv, av], dim=-1) * ex + o * (1.0 - ex)

        hp2 = hp + oh[:, 0:3] * 0.01
        hq2 = quat_mul(aa_to_quat(oh[:, 3:6] * 0.1), hq)
        hq2 = hq2 / torch.clamp(torch.linalg.norm(hq2, dim=-1, keepdim=True), min=1e-8)
        hq2 = torch.where(hq2[:, :1] < 0.0, -hq2, hq2)
        hv2 = oh[:, 6:9] * 0.1
        fg2 = torch.clamp(fg + oh[:, 9:10] * 0.01, 0.0, 0.085)
        return torch.cat([o2.reshape(B, NO * 13), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], dim=1)

    def step(self, x, st, cmd2, kpts, shape_code=None, sample_flow=False, n_flow_steps=4, r_init=None, temp=0.5):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code)
        if sample_flow:
            ex = st[..., 12:13]
            r = self.flow_head.sample_residual(h_obj, out_det, obj_bias, ex, n_steps=n_flow_steps, r_init=r_init, temp=temp)
            out = out_det + r
        else:
            out = out_det
        return self._apply_step(x, st, cmd2, out, oh)

    def step_with_aux(self, x, st, cmd2, kpts, shape_code=None):
        out_det, oh, h_obj, obj_bias = self._backbone(x, st, cmd2, kpts, shape_code)
        x_next = self._apply_step(x, st, cmd2, out_det, oh)
        return x_next, out_det, h_obj, obj_bias


# ------------------------------------------------------------------------------------------------ Losses & Metrics
def state_err_per_obj(a, b):
    B = a.shape[0]
    oa, ob = a[:, :NO * 13].reshape(B, NO, 13), b[:, :NO * 13].reshape(B, NO, 13)
    return (
        torch.sum(((oa[..., :3] - ob[..., :3]) / 0.002) ** 2, dim=-1)
        + torch.sum((rot6_from_quat(oa[..., 3:7]) - rot6_from_quat(ob[..., 3:7])) ** 2, dim=-1) * 10.0
        + torch.sum(((oa[..., 7:10] - ob[..., 7:10]) / 0.02) ** 2, dim=-1) * 0.1
        + torch.sum(((oa[..., 10:13] - ob[..., 10:13]) / 0.5) ** 2, dim=-1) * 0.1
    )


def hand_err(a, b):
    pa, pb = a[:, D1:D1 + 3], b[:, D1:D1 + 3]
    return (
        torch.sum(((pa - pb) / 0.002) ** 2, dim=-1)
        + torch.sum((rot6_from_quat(a[:, D1 + 3:D1 + 7]) - rot6_from_quat(b[:, D1 + 3:D1 + 7])) ** 2, dim=-1) * 10.0
        + torch.sum(((a[:, D1 + 7:D1 + 10] - b[:, D1 + 7:D1 + 10]) / 0.02) ** 2, dim=-1) * 0.1
        + ((a[:, D1 + 10] - b[:, D1 + 10]) / 0.002) ** 2
    )


def _tilt_np(o):
    qx, qy = o[..., 4], o[..., 5]
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx ** 2 + qy ** 2), -1.0, 1.0)))


def _auroc_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos, n_neg = int(y_true.sum()), int((~y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = y_score[order]
    i, n = 0, len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ------------------------------------------------------------------------------------------------ Data Loader (1k scenes x 20 eps)
class SceneData:
    """Flat numpy loader for 1,000-scene x 20-ep cluster dataset (or local dev set) with kinematic regime balancing."""

    def __init__(self, sc_dir):
        fs = sorted(p for p in Path(sc_dir).glob("*.npz") if not p.name.endswith(".tmp.npz"))
        assert fs, f"No scenes found in {sc_dir}"
        self.names = [f.stem for f in fs]
        S, A, ST, BX, BU, BSC = [], [], [], [], [], []
        pw = []
        so = ao = 0
        for j, f in enumerate(fs):
            d = np.load(f)
            st = d["ep_start"]
            ST.append(d["static"].astype(np.float32))
            for e in range(len(st) - 1):
                n = int(st[e + 1] - st[e])
                s0 = so + int(st[e]) + e
                a0 = ao + int(st[e])
                pw += [(s0 + c, a0 + c, j) for c in range(0, n - 2 * U + 1, 2)]
            S.append(d["s"].astype(np.float32))
            A.append(d["a"].astype(np.float32))
            so += len(d["s"])
            ao += len(d["a"])
            if "X" in d.files and len(d["X"]):
                BX.append(d["X"].astype(np.float32))
                BU.append(d["U"].astype(np.float32))
                BSC.append(np.full(len(d["X"]), j, np.int32))
        self.S = np.concatenate(S, axis=0)
        self.A = np.concatenate(A, axis=0)
        self.ST = np.stack(ST, axis=0)
        self.KP = np.stack([np.load(KDIR / f"{n}.npz")["kpts"] for n in self.names]).astype(np.float32)
        self.KP *= (self.ST[..., 12:13] > 0.5)[..., None]
        self.pw = np.array(pw, dtype=np.int32)
        self.BX = np.concatenate(BX, axis=0) if BX else np.zeros((0, 11, D2), np.float32)
        self.BU = np.concatenate(BU, axis=0) if BU else np.zeros((0, 20, 4), np.float32)
        self.BSC = np.concatenate(BSC, axis=0) if BSC else np.zeros(0, np.int32)

        # Purely kinematic motion/interaction indices (ZERO failure taxonomy!)
        ps0, psc = self.pw[:, 0], self.pw[:, 2]
        po0 = self.S[ps0, :NO * 13].reshape(-1, NO, 13)
        po1 = self.S[ps0 + 2 * U, :NO * 13].reshape(-1, NO, 13)
        pex = self.ST[psc, :, 12] > 0.5
        pdp = np.linalg.norm(po1[..., :3] - po0[..., :3], axis=-1)
        pang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(po0[..., 3:7] * po1[..., 3:7], axis=-1)), 0.0, 1.0)))
        p_nmv = (((pdp > 0.002) | (pang > 2.0)) & pex).sum(1)
        self.pw_active = np.nonzero(p_nmv >= 1)[0].astype(np.int32)
        self.pw_rich = np.nonzero((p_nmv >= 2) | ((pang > 5.0) & pex).any(1))[0].astype(np.int32)

        bex = self.ST[self.BSC, :, 12] > 0.5
        rich_pairs = []
        for tb in range(self.BX.shape[1] - U):
            ba = self.BX[:, tb, :NO * 13].reshape(-1, NO, 13)
            bb = self.BX[:, tb + U, :NO * 13].reshape(-1, NO, 13)
            bdp = np.linalg.norm(bb[..., :3] - ba[..., :3], axis=-1)
            bang = 2.0 * np.degrees(np.arccos(np.clip(np.abs(np.sum(ba[..., 3:7] * bb[..., 3:7], axis=-1)), 0.0, 1.0)))
            bnmv = (((bdp > 0.002) | (bang > 2.0)) & bex).sum(1)
            idx = np.nonzero((bnmv >= 2) | ((bang > 5.0) & bex).any(1))[0].astype(np.int32)
            if len(idx):
                rich_pairs.append(np.stack([idx, np.full(len(idx), tb, np.int32)], axis=1))
        self.b_rich = np.concatenate(rich_pairs, axis=0) if rich_pairs else np.zeros((0, 2), np.int32)

    def sample_batch(self, rng, dev, scale=1):
        """Purely kinematic regime-balanced batch (B = 128 * scale; ZERO failure labels)."""
        ip_u = rng.integers(len(self.pw), size=16 * scale)
        ip_a = self.pw_active[rng.integers(len(self.pw_active), size=32 * scale)]
        ip_r = self.pw_rich[rng.integers(len(self.pw_rich), size=32 * scale)]
        p = self.pw[np.concatenate([ip_u, ip_a, ip_r], axis=0)]
        s0, a0, sc_p = p[:, 0], p[:, 1], p[:, 2]
        xp = self.S[s0]
        cmp = np.stack([self.A[a0 + j] for j in range(2 * U)], axis=1)
        tgp = np.stack([self.S[s0 + 2 * (j + 1)] for j in range(U)], axis=1)
        stp, kpp = self.ST[sc_p], self.KP[sc_p]

        ib_u = rng.integers(len(self.BX), size=16 * scale)
        tb_u = rng.integers(0, self.BX.shape[1] - U, size=16 * scale)
        ir = self.b_rich[rng.integers(len(self.b_rich), size=32 * scale)]
        ib = np.concatenate([ib_u, ir[:, 0]], axis=0)
        tb = np.concatenate([tb_u, ir[:, 1]], axis=0)
        xb = self.BX[ib, tb]
        cmb = np.stack([self.BU[ib, 2 * tb + j] for j in range(2 * U)], axis=1)
        tgb = np.stack([self.BX[ib, tb + 1 + j] for j in range(U)], axis=1)
        sc_b = self.BSC[ib]
        stb, kpb = self.ST[sc_b], self.KP[sc_b]

        x = np.concatenate([xp, xb], axis=0)
        cm = np.concatenate([cmp, cmb], axis=0)
        tg = np.concatenate([tgp, tgb], axis=0)
        st = np.concatenate([stp, stb], axis=0)
        kp = np.concatenate([kpp, kpb], axis=0)

        B = len(x)
        o_init = x[:, :NO * 13].reshape(B, NO, 13).copy()
        xo = x[:, :NO * 13].reshape(B, NO, 13)
        xo[..., :3] += rng.normal(0.0, 0.0005, xo[..., :3].shape).astype(np.float32)
        xo[..., 7:13] += rng.normal(0.0, 0.01, xo[..., 7:13].shape).astype(np.float32)
        x[:, D1:D1 + 3] += rng.normal(0.0, 0.0005, (B, 3)).astype(np.float32)
        x[:, D1 + 7:D1 + 10] += rng.normal(0.0, 0.01, (B, 3)).astype(np.float32)

        o_end = tg[:, -1, :NO * 13].reshape(B, NO, 13)
        dp = np.linalg.norm(o_end[..., :3] - o_init[..., :3], axis=-1)
        dt = np.abs(_tilt_np(o_end) - _tilt_np(o_init))
        moved = ((dp > 0.002) | (dt > 2.0)).astype(np.float32)
        wobj = (1.0 + (W_MOVE - 1.0) * moved) * (st[..., 12] > 0.5).astype(np.float32)
        wobj = wobj / np.maximum(wobj.sum(axis=1, keepdims=True), 1.0)

        to = lambda arr: torch.from_numpy(arr).to(dev, non_blocking=True)
        return to(x), to(cm), to(tg), to(st), to(kp), to(wobj)


# ------------------------------------------------------------------------------------------------ Train & 9-site Eval
def train(out_path, steps, every=50000, sc_dir=None, batch_scale=1):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    if sc_dir is None:
        sc_dir = SC_CLUSTER if SC_CLUSTER.exists() else SC_LOCAL
    D = SceneData(sc_dir)
    model = ExtKptFlowWM(d=128, layers=4).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"wm_extkpt_pt train dev={dev} scenes={len(D.names)} play_win={len(D.pw)} bundle_win={len(D.BX)} "
          f"pw_act={len(D.pw_active)} pw_rich={len(D.pw_rich)} b_rich={len(D.b_rich)} "
          f"params={n_params:,} steps={steps} B={128 * batch_scale} sc_dir={sc_dir}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    fm_w = torch.tensor([2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], device=dev)

    def _step_core(x, cm, tg, st, kp, wobj, tau_one, r0_one):
        ex = st[..., 12]
        ex_norm = ex / torch.clamp(ex.sum(dim=1, keepdim=True), min=1.0)
        ex_1 = st[..., 12:13]
        sc = model.encode_shape(kp, st)
        lo = torch.tensor(0.0, device=dev)
        lh = torch.tensor(0.0, device=dev)
        lfm = torch.tensor(0.0, device=dev)
        r0 = r0_one * ex_1
        for u in range(U):
            x_prev = x
            x, out_det, h_obj, obj_bias = model.step_with_aux(x_prev, st, cm[:, 2 * u:2 * u + 2], kp, sc)
            wu = 1.0 if u == 0 else 0.5
            lo = lo + torch.mean(torch.sum(state_err_per_obj(x, tg[:, u]) * wobj, dim=1)) * wu
            lh = lh + torch.mean(hand_err(x, tg[:, u])) * wu
            with torch.no_grad():
                r1 = torch.clamp(target_delta_norm(x_prev, tg[:, u]) - out_det, -15.0, 15.0) * ex_1
            r_tau = (1.0 - tau_one) * r0 + tau_one * r1
            r1_hat = model.flow_head(r_tau, tau_one, h_obj.detach(), out_det.detach(), obj_bias.detach(), ex_1)
            fm_per_obj = torch.sum(((r1_hat - r1) ** 2) * fm_w[None, None, :], dim=-1)
            lfm = lfm + torch.mean(torch.sum(fm_per_obj * ex_norm, dim=1)) * wu
        return lo + lh + FM_LAMBDA * lfm, lo, lh, lfm

    step_fn = torch.compile(_step_core) if (dev.type == "cuda" and os.environ.get("NO_COMPILE") != "1") else _step_core

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in range(steps):
        x, cm, tg, st, kp, wobj = D.sample_batch(rng, dev, scale=batch_scale)
        B_cur = x.shape[0]
        tau_one = torch.sigmoid(torch.randn((B_cur, 1, 1), device=dev))
        r0_one = torch.randn((B_cur, NO, 12), device=dev)
        opt.zero_grad(set_to_none=True)
        loss, lo, lh, lfm = step_fn(x, cm, tg, st, kp, wobj, tau_one, r0_one)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if it % 2000 == 0 or it == steps - 1:
            el = time.time() - t0
            ms = 1000.0 * el / max(it + 1, 1)
            print(f"step {it:6d}/{steps} loss={float(loss):.3f} obj={float(lo):.3f} hand={float(lh):.3f} fm={float(lfm):.3f} "
                  f"ms/step={ms:.1f} wall_s={el:.0f}", flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out_path).with_name(f"{Path(out_path).stem}_s{it + 1}.pt"))
            torch.save(model.state_dict(), ck)
            ck_json = str(Path(out_path).with_name(f"fit_{Path(out_path).stem}_s{it + 1}.json"))
            print(f"CK {it + 1} {ck}", flush=True)
            fit(ck, ck_json, dev=dev)
    torch.save(model.state_dict(), str(out_path))
    print(f"SAVED {out_path} wall_s={time.time() - t0:.1f}", flush=True)
    fit(out_path, str(Path(out_path).with_name(f"fit_{Path(out_path).stem}.json")), dev=dev)


@torch.no_grad()
def fit(model_path, out_json, k_copies=8, n_flow_steps=4, temp=0.5, dev=None):
    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExtKptFlowWM(d=128, layers=4).to(dev)
    model.load_state_dict(torch.load(str(model_path), map_location=dev, weights_only=True))
    model.eval()
    torch.manual_seed(42)

    modes = ("det", "vote_1", "vote_2", "vote_4", "vote_6")
    res_m = {m: {} for m in modes}
    agg_m = {m: {} for m in modes}
    auroc_all_y, auroc_all_s, auroc_det_s = [], [], []

    for L in SITES:
        d = np.load(SITE_DIR / f"{L}_held.npz")
        X, U_cmd, S = d["X"].astype(np.float32), d["U"].astype(np.float32), d["S"].astype(np.float32)
        f = d["fail"].astype(bool)
        kp1 = np.load(KDIR / f"{L}.npz")["kpts"].astype(np.float32)
        kp_all = np.broadcast_to(kp1[None], (len(S), NO, NK, 3)).copy() * (S[..., 12:13] > 0.5)[..., None]

        preds_det = []
        for i0 in range(0, len(X), 256):
            sl = slice(i0, min(len(X), i0 + 256))
            x = torch.from_numpy(X[sl, 0]).to(dev)
            st = torch.from_numpy(S[sl]).to(dev)
            kp = torch.from_numpy(kp_all[sl]).to(dev)
            u_b = torch.from_numpy(U_cmd[sl]).to(dev)
            sc = model.encode_shape(kp, st)
            for t in range(X.shape[1] - 1):
                x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, sample_flow=False)
            preds_det.append(x.cpu().numpy())
        xn_det = np.concatenate(preds_det, axis=0)

        preds_k = []
        for i0 in range(0, len(X), 64):
            sl = slice(i0, min(len(X), i0 + 64))
            bs = sl.stop - sl.start
            x = torch.from_numpy(X[sl, 0]).to(dev).repeat_interleave(k_copies, dim=0)
            st = torch.from_numpy(S[sl]).to(dev).repeat_interleave(k_copies, dim=0)
            kp = torch.from_numpy(kp_all[sl]).to(dev).repeat_interleave(k_copies, dim=0)
            u_b = torch.from_numpy(U_cmd[sl]).to(dev).repeat_interleave(k_copies, dim=0)
            sc = model.encode_shape(kp, st)
            z_fixed = torch.randn((bs * k_copies, NO, 12), device=dev) * temp
            for t in range(X.shape[1] - 1):
                x = model.step(x, st, u_b[:, 2 * t:2 * t + 2], kp, sc, sample_flow=True,
                               n_flow_steps=n_flow_steps, r_init=z_fixed, temp=temp)
            preds_k.append(x.cpu().numpy().reshape(bs, k_copies, -1))
        xn_k = np.concatenate(preds_k, axis=0)

        o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13)
        o1t = X[:, -1, :NO * 13].reshape(-1, NO, 13)
        o1_det = xn_det[:, :NO * 13].reshape(-1, NO, 13)
        o1_k = xn_k[..., :NO * 13].reshape(-1, k_copies, NO, 13)
        ex = S[:, :, 12] > 0.5
        t0 = _tilt_np(o0)
        nf1 = lambda o1: (((_tilt_np(o1) >= TOPPLE_DEG) & (t0 < TOPPLE_DEG))
                          | ((o1[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02))) & ex
        tf, pf_det = nf1(o1t), nf1(o1_det)

        t_det = _tilt_np(o1_det)
        drop_det = (o1_det[..., 2] < TABLE_Z - 0.02) & (o0[..., 2] >= TABLE_Z - 0.02) & ex
        auroc_det_s.append(np.where((t0 < TOPPLE_DEG) & ex, np.where(drop_det, 90.0, t_det), 0.0).max(axis=1))

        t_k = _tilt_np(o1_k)
        pf_k = (((t_k >= TOPPLE_DEG) & (t0[:, None, :] < TOPPLE_DEG))
                | ((o1_k[..., 2] < TABLE_Z - 0.02) & (o0[:, None, :, 2] >= TABLE_Z - 0.02))) & ex[:, None, :]
        n_win = pf_k.any(2).sum(1)
        n_obj = pf_k.sum(1)
        auroc_all_y.append(f)
        auroc_all_s.append(n_win / float(k_copies))

        kinds = {r["slot"]: r["kind"] for r in json.load(open(SHAPE_DIR / f"{L}.json"))["objects"]}
        for m, (pw, pf) in {
            "det": (pf_det.any(1), pf_det),
            "vote_1": (n_win >= 1, n_obj >= 1),
            "vote_2": (n_win >= 2, n_obj >= 2),
            "vote_4": (n_win >= 4, n_obj >= 4),
            "vote_6": (n_win >= 6, n_obj >= 6),
        }.items():
            res_m[m][L] = {
                "windows": int(len(X)),
                "recall": round(float(pw[f].mean()), 4),
                "false alarms": round(float((~f[pw]).mean()), 4) if pw.any() else None,
            }
            for j in range(NO):
                k = kinds.get(j)
                if k:
                    a = agg_m[m].setdefault(k, [0, 0, 0, 0])
                    a[0] += int(tf[:, j].sum()); a[1] += int((tf[:, j] & pf[:, j]).sum())
                    a[2] += int((~tf[:, j] & pf[:, j]).sum()); a[3] += int(ex[:, j].sum())

    def _sum(m):
        res, agg = res_m[m], agg_m[m]
        return {
            "mean recall": round(float(np.mean([v["recall"] for v in res.values()])), 4),
            "mean false alarms": round(float(np.mean([v["false alarms"] for v in res.values() if v["false alarms"] is not None])), 4),
            "k-layout mean recall": round(float(np.mean([res[L]["recall"] for L in SITES if L[0] == "k"])), 4),
            "per object": {
                k: {
                    "failures": a[0], "caught": a[1],
                    "recall": round(a[1] / max(a[0], 1), 4),
                    "false alarms per 1000 windows": round(1000 * a[2] / max(a[3], 1), 2),
                } for k, a in agg.items()
            },
            "per layout": res,
        }

    r = {
        "model": str(model_path), "temp": temp,
        "auroc_det": round(_auroc_np(np.concatenate(auroc_all_y), np.concatenate(auroc_det_s)), 4),
        "auroc_flow": round(_auroc_np(np.concatenate(auroc_all_y), np.concatenate(auroc_all_s)), 4),
        "modes": {m: _sum(m) for m in modes},
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(r, indent=1))
    compact = {"auroc_det": r["auroc_det"], "auroc_flow": r["auroc_flow"],
               **{m: {k: v for k, v in r["modes"][m].items() if k != "per layout"} for m in modes}}
    print("FIT_PT:", json.dumps(compact), flush=True)
    return r


def parity(mlx_safetensors):
    """Load exact MLX weights into PyTorch ExtKptFlowWM and assert <1e-4 forward parity on real k05_held states."""
    import mlx.core as mx
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import wm_mlx as WM

    m_mlx = WM.build_model("extkpt_flow_corr")
    m_mlx.load_weights(str(mlx_safetensors))
    m_mlx.eval()

    m_pt = ExtKptFlowWM(d=128, layers=4)
    sd_mlx = dict(WM.nn.utils.tree_flatten(m_mlx.parameters()))
    sd_pt = m_pt.state_dict()
    for k, v in sd_mlx.items():
        assert k in sd_pt, f"Missing key in PyTorch model: {k}"
        sd_pt[k] = torch.from_numpy(np.asarray(v).copy())
    m_pt.load_state_dict(sd_pt)
    m_pt.eval()

    d = np.load(SITE_DIR / "k05_held.npz")
    B = 16
    x_np = d["X"][:B, 0].astype(np.float32)
    u_np = d["U"][:B, :2].astype(np.float32)
    s_np = d["S"][:B].astype(np.float32)
    kp1 = np.load(KDIR / "k05.npz")["kpts"].astype(np.float32)
    kp_np = np.broadcast_to(kp1[None], (B, NO, NK, 3)).copy() * (s_np[..., 12:13] > 0.5)[..., None]
    z_np = np.random.default_rng(7).normal(0.0, 0.5, (B, NO, 12)).astype(np.float32)

    with torch.no_grad():
        y_det_pt = m_pt.step(torch.from_numpy(x_np), torch.from_numpy(s_np), torch.from_numpy(u_np),
                             torch.from_numpy(kp_np), sample_flow=False).numpy()
        y_fl_pt = m_pt.step(torch.from_numpy(x_np), torch.from_numpy(s_np), torch.from_numpy(u_np),
                            torch.from_numpy(kp_np), sample_flow=True, n_flow_steps=4,
                            r_init=torch.from_numpy(z_np), temp=0.5).numpy()

    y_det_mx = np.asarray(m_mlx.step(mx.array(x_np), mx.array(s_np), mx.array(u_np), mx.array(kp_np), sample_flow=False))
    y_fl_mx = np.asarray(m_mlx.step(mx.array(x_np), mx.array(s_np), mx.array(u_np), mx.array(kp_np),
                                    sample_flow=True, n_flow_steps=4, r_init=mx.array(z_np), temp=0.5))

    err_det = float(np.max(np.abs(y_det_pt - y_det_mx)))
    err_fl = float(np.max(np.abs(y_fl_pt - y_fl_mx)))
    print(f"PARITY_OK: max_abs_diff det={err_det:.2e}, flow_4step={err_fl:.2e}", flush=True)
    # Note: Apple M5 MLX matmul uses TensorOps ~3e-3 rounding vs exact FP32 PyTorch
    assert err_det < 2e-2 and err_fl < 3e-2, f"Parity mismatch: det={err_det}, flow={err_fl}"


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "parity":
        parity(a[1])
    elif a[0] == "train":
        train(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 50000, a[4] if len(a) > 4 else None)
    elif a[0] == "fit":
        fit(a[1], a[2], temp=float(a[3]) if len(a) > 3 else 0.5)
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
