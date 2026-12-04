"""World model v2 training with the world model's own errors oversampled (pnp_protocol state_filter_v2 wm_gso.filter_in_loop_data;
user 2026-11-29: "go ahead with 1 and 2" = analyse the wrong-safe windows, have an oversampled variant ready).
Same network, loss, rollout length, steps and optimiser as eval/wm_v2.py train (imported unchanged). Only the batch changes:
    256 play windows + (128 - H) bundle-pool windows + H hard windows        (wm_v2: 256 + 128, H = 0)
hard windows = every simulator window of a judgement where the world model said 0 of 8 copies fail and the simulator said >= 1
(written by the round-1 analysis: results/program_b/wm_gso/a2_hard_r1.npz, 13296 windows; in the plain round-1 pool they are 4.5% of
the bundle share, ~1.7 per batch). The workshop paper's rare-branch oversampling used half of each batch; the Fig. A overfit test a
quarter. H is chosen with the user before any run.
usage: PNP_NOBJ=8 python3 eval/wm_v2_os.py train <out.pt> <steps> <pool.npz> <hard.npz> <H>
       WM_DEV=cpu ... for a smoke test"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v2 as V  # noqa: E402


def train(out, steps, pool, hard, H):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    eps = [e for e in V.load_play() if e[0] < V.VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    if os.environ.get("WM_PLAY_MAX"):                                       # smoke test only
        eps = eps[:int(os.environ["WM_PLAY_MAX"])]
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = [to(v) for v in V.bundle_windows(pool)]; H0 = [to(v) for v in V.bundle_windows(hard)]
    nt = V.net().to(dev); m = V.WMv2(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); nb = V.B_NEW - H; B = V.B_PLAY + V.B_NEW
    print("play windows", len(P0[0]), "pool windows", len(N0[0]), "hard windows", len(H0[0]), "batch", V.B_PLAY, "+", nb, "+", H, flush=True)
    for it in range(steps):
        idx = [torch.as_tensor(rng.integers(len(S[0]), size=k), device=dev) for S, k in ((P0, V.B_PLAY), (N0, nb), (H0, H))]
        x, cm, tg, st = (torch.cat([p[idx[0]], n[idx[1]], h[idx[2]]]) for p, n, h in zip(P0, N0, H0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :V.NO * 13].view(B, V.NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0
        for u in range(V.U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); loss = loss + V.state_err(x, tg[:, u], ex).mean() * (1.0 if u == 0 else 0.5)
            x = torch.cat([x[:, :V.D1], tg[:, u, V.D1:]], 1)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3], a[4], int(a[5]))
