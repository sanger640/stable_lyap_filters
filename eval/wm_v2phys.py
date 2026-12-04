"""World model v2 + a non-penetration loss (pnp_protocol state_filter_v2 wm_gso.physics_losses; user 2026-11-28 "u have the go ahead for
option 1"). Same data, architecture, batch, steps and seed as wm_v2.train; one change: every predicted rollout step is penalised for
penetration between pairs of existing objects and between objects and the tabletop beyond the true next state's own (oriented boxes from
the per-object descriptors, separating-axis test). Momentum is not constrained: table friction and the robot exchange momentum all the time.
  train <out.pt> <steps> <bundles.npz>     as wm_v2.train + the loss
  pen <model.pt> <bundles.npz>             mean / p95 predicted vs true penetration over 10-step rollouts
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_v2phys.py train|pen ..."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_v2 as W  # noqa: E402

NO, D1 = W.NO, W.D1
LAM, SLACK, SCALE = 1.0, 0.001, 0.002
TABLE_Z = 0.425


def _rot(q):
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def penetration(x, st):
    """x (B, D) states, st (B, NO, NS) -> (pair penetration (B, NO, NO) upper triangle, table penetration (B, NO)), metres"""
    import torch
    B = len(x); o = x[:, :NO * 13].view(B, NO, 13); q = o[..., 3:7] / o[..., 3:7].norm(dim=-1, keepdim=True)
    R = _rot(q); h = st[..., 0:3]; c = o[..., :3] + (R @ st[..., 3:6, None])[..., 0]; ex = st[..., 12] > 0.5
    A = R.transpose(-1, -2)                                       # (B, NO, 3 axes, 3)
    Ai, Aj = A[:, :, None].expand(B, NO, NO, 3, 3), A[:, None].expand(B, NO, NO, 3, 3)
    cross = torch.cross(Ai[:, :, :, :, None, :].expand(B, NO, NO, 3, 3, 3), Aj[:, :, :, None, :, :].expand(B, NO, NO, 3, 3, 3), dim=-1).reshape(B, NO, NO, 9, 3)
    L = torch.cat([Ai, Aj, cross], 3); n = L.norm(dim=-1, keepdim=True); ok = n[..., 0] > 1e-4; L = L / n.clamp_min(1e-4)
    hi, hj = h[:, :, None, None, :], h[:, None, :, None, :]
    ra = (hi * (Ai[:, :, :, None] * L[:, :, :, :, None]).sum(-1).abs()).sum(-1)
    rb = (hj * (Aj[:, :, :, None] * L[:, :, :, :, None]).sum(-1).abs()).sum(-1)
    T = (c[:, None] - c[:, :, None])[:, :, :, None, :]
    ov = ra + rb - (T * L).sum(-1).abs(); ov = torch.where(ok, ov, torch.full_like(ov, 1e3))
    pair = ov.min(-1).values.clamp_min(0)
    mask = torch.triu(torch.ones(NO, NO, dtype=torch.bool, device=x.device), 1) & ex[:, :, None] & ex[:, None]
    zmin = c[..., 2] - (h * R[..., 2, :].abs()).sum(-1)
    return pair * mask, (TABLE_Z - zmin).clamp_min(0) * ex


def pen_loss(xp, xt, st):
    pp, tp = penetration(xp, st); pt, tt = penetration(xt, st)
    e = (((pp - pt - SLACK).clamp_min(0) / SCALE) ** 2).sum((1, 2)) + (((tp - tt - SLACK).clamp_min(0) / SCALE) ** 2).sum(1)
    return e.mean()


def train(out, steps, bundles):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0)
    eps = [e for e in W.load_play() if e[0] < W.VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    P0 = [to(v) for v in W.play_windows(eps)]; N0 = [to(v) for v in W.bundle_windows(bundles)]
    nt = W.net().to(dev); m = W.WMv2(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); B = W.B_PLAY + W.B_NEW
    print("play windows", len(P0[0]), "bundle windows", len(N0[0]), "from", bundles, "batch", W.B_PLAY, "+", W.B_NEW, "penetration loss weight", LAM, flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=W.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=W.B_NEW), device=dev)
        x, cm, tg, st = (torch.cat([p[b0], n[b1]]) for p, n in zip(P0, N0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0; lp = 0.0
        for u in range(W.U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
            pl = pen_loss(x, tg[:, u], st); loss = loss + (W.state_err(x, tg[:, u], ex).mean() + LAM * pl) * w; lp = lp + float(pl) * w
            x = torch.cat([x[:, :D1], tg[:, u, D1:]], 1)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "penetration part", round(lp, 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def pen(path, data):
    import torch
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; wm = W.load(path, "cuda"); P, T = [], []
    for i0 in range(0, len(X), 1024):
        sl = slice(i0, min(len(X), i0 + 1024)); x = torch.as_tensor(X[sl, 0], device="cuda"); st = torch.as_tensor(S[sl], device="cuda")
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2], device="cuda")); xt = torch.as_tensor(X[sl, t + 1], device="cuda")
                pp, _ = penetration(x, st); pt, _ = penetration(xt, st); P.append(pp.amax((1, 2)).cpu().numpy()); T.append(pt.amax((1, 2)).cpu().numpy())
                x = torch.cat([x[:, :D1], xt[:, D1:]], 1)
    P, T = np.concatenate(P) * 1000, np.concatenate(T) * 1000; ex = P - T
    return {"pred_max_pen_mm_mean": round(float(P.mean()), 2), "true_max_pen_mm_mean": round(float(T.mean()), 2),
            "excess_mm_p95": round(float(np.percentile(ex, 95)), 2), "share_excess_over_3mm": round(float((ex > 3).mean()), 4)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3])
    elif a[0] == "pen":
        r = {Path(p).stem: pen(a[1], p) for p in a[2:]}; print(json.dumps(r), flush=True)
