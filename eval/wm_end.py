"""World model v3 + an END-STATE term (pnp_protocol state_filter_v2.wm_gso.end_state_loss; user 2026-12-01: "try ur proposed loss
term"). One change vs wm_v3.train (imported, unchanged): besides v3's per-step loss on 4-step (0.8 s) windows, every batch also rolls 64
bundle windows over their full 10 steps (2 s, fully on the model's own predictions, hand included) and scores WHERE EACH OBJECT ENDS UP:
  * final tilt: smooth-L1 on the cosine of the tilt (z-component of the body's up axis; 0.1 = scale), and final height (1 cm scale);
  * fell or not: binary cross-entropy of a soft version of the failure rule's own test on the predicted end state (tilt >= 45 deg, or
    height < table - 2 cm; softness 0.05 in cos tilt / 5 mm) against the true outcome of that object (newly toppled or off the table);
  both averaged over the objects that MOVED in the truth or in the prediction (tilt change > 10 deg or height change > 1 cm), so the
  term is about the objects whose outcome is at stake and not diluted by the still ones. Weight 1 (the per-step loss is ~6 when trained).
Why: v3's per-step pose loss is an average over every object and step; a fall that stops halfway costs little in it, and the point graph's
long run showed that loss falling while the falls did not (long_training). Data, network, steps (320k), optimiser, input noise: v3's.
The failure rule itself is not changed; the soft version is used only inside training.
  train <out.pt> <steps> <bundles.npz> [every]   from scratch; every `every` steps a checkpoint + the falls test on trainsub3k (report only)
usage: PNP_NOBJ=8 python3 eval/wm_end.py train ..."""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v3 as W3  # noqa: E402
import wm_v2 as V  # noqa: E402

NO, D1 = W3.NO, W3.D1
B_END, LAM, COS45, TABLE_Z = 64, 1.0, float(np.cos(np.radians(45))), 0.425


def end_windows(path):
    """full 10-step bundle windows: x0, commands (20), true end state, static"""
    d = np.load(path)
    return d["X"][:, 0], d["U"], d["X"][:, -1], d["S"]


def end_loss(x0, xp, xt, ex):
    """x0 start, xp predicted end, xt true end (B, D); ex (B, NO) existing -> scalar, stats"""
    import torch
    import torch.nn.functional as Fn
    B = len(x0); o0, op, ot = (v[:, :NO * 13].view(B, NO, 13) for v in (x0, xp, xt))
    upz = lambda o: 1 - 2 * (o[..., 4] ** 2 + o[..., 5] ** 2)                      # cos(tilt), quaternion w x y z at 3:7
    u0, up, ut = upz(o0), upz(op), upz(ot); z0, zp, zt = o0[..., 2], op[..., 2], ot[..., 2]
    cos10 = float(np.cos(np.radians(10)))
    moved_t = ((u0 - ut).abs() > 1 - cos10) | ((z0 - zt).abs() > 0.01)
    moved_p = ((u0 - up).abs() > 1 - cos10) | ((z0 - zp).abs() > 0.01)
    M = (ex > 0.5) & (moved_t | moved_p.detach())
    fell_t = (((ut <= COS45) & (u0 > COS45)) | ((zt < TABLE_Z - 0.02) & (z0 >= TABLE_Z - 0.02))).float()
    p_top = torch.sigmoid((COS45 - up) / 0.05); p_off = torch.sigmoid((TABLE_Z - 0.02 - zp) / 0.005)
    p = (1 - (1 - p_top) * (1 - p_off)).clamp(1e-5, 1 - 1e-5)
    if not M.any():
        return x0.new_zeros(()), {"moved": 0}
    reg = Fn.smooth_l1_loss((up - ut)[M] / 0.1, torch.zeros_like(up[M]), reduction="mean") + Fn.smooth_l1_loss((zp - zt)[M] / 0.01, torch.zeros_like(zp[M]), reduction="mean")
    bce = Fn.binary_cross_entropy(p[M], fell_t[M])
    return reg + bce, {"moved": int(M.sum()), "reg": float(reg), "bce": float(bce)}


def train(out, steps, bundles, every=0):
    import torch
    import wm_fitdiag as FD
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    eps = [e for e in V.load_play() if e[0] < V.VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    if os.environ.get("WM_PLAY_MAX"):                                       # smoke test only
        eps = eps[:int(os.environ["WM_PLAY_MAX"])]
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = [to(v) for v in V.bundle_windows(bundles)]; E0 = [to(v) for v in end_windows(bundles)]
    nt = W3.net().to(dev); m = W3.WMv3(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); B = V.B_PLAY + V.B_NEW
    Path(out).parent.mkdir(parents=True, exist_ok=True); ckdata = os.environ.get("WM_CK_DATA", str(V.OUT / "trainsub3k.npz"))
    print("v3 + end-state term: play windows", len(P0[0]), "bundle windows", len(N0[0]), "end windows", len(E0[0]), "batch", V.B_PLAY, "+", V.B_NEW, "+ end", B_END, flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=V.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=V.B_NEW), device=dev)
        x, cm, tg, st = (torch.cat([p[b0], n[b1]]) for p, n in zip(P0, N0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(V.U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5               # v3's loss, unchanged
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
        b2 = torch.as_tensor(rng.integers(len(E0[0]), size=B_END), device=dev)                # the one change: 2 s end state
        e0, ecm, eT, est = (v[b2] for v in E0); xe = e0
        for u in range(ecm.shape[1] // 2):
            xe = m.step(xe, est, ecm[:, 2 * u:2 * u + 2])
        le, es = end_loss(e0, xe, eT, est[..., 12])
        loss = lo + lh + LAM * le
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(float(lo), 4), "hand", round(float(lh), 4), "end", round(float(le), 4), es, "wall_s", round(time.time() - t0), flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out).with_name(f"{Path(out).stem}_s{it + 1}.pt")); torch.save(nt.state_dict(), ck); torch.cuda.empty_cache()
            print("CK step", it + 1, "falls", FD.damp(ck, ckdata), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3], int(a[4]) if len(a) > 4 else 0)
