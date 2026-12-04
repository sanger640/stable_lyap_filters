"""World-model learner (a): Reptile meta-training of v3's network over generated scenes (pnp_protocol state_filter_v2.wm_gso.wm_learner;
user 2026-12-01: "yes go with (a) first and add the task-only arm"). NOT to be run on the GPU before the registered go rule (site
specialisation: the specialised models clearly beat v3).
Idea: the site test fine-tunes v3 on one scene's data. Reptile (Nichol et al. 2018, first-order meta-learning) trains the START of that
fine-tune so a few steps on a new scene's data already fit it: repeatedly take one scene, adapt a copy with a few Adam steps on that
scene's windows, and move the shared weights a little toward the adapted copy.
  meta <out.pt> <outer_steps> <bundles.npz>[,<bundles2.npz>...] [every]
      start wm_v3.pt; meta-task = one generated scene (rows grouped into contiguous (worker, scene) blocks of each file); per outer step
      4 scenes x 8 inner Adam steps (lr 1e-4, fresh optimiser) on 64 random 4-step sub-windows of that scene, v3's loss and input noise;
      theta += 0.1 * mean over the 4 scenes of (phi - theta). Checkpoint every `every` outer steps.
Data stays as 10-step windows on the device; 4-step sub-windows are cut on the fly (starts 0..6, as wm_v2.bundle_windows).
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_meta.py meta results/program_b/wm_gso/learner/wm_meta.pt 20000 a.npz,b.npz 5000"""
import copy
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v2 as V  # noqa: E402
import wm_v3 as W3  # noqa: E402

NO, D1 = W3.NO, W3.D1
META_B, INNER, INNER_LR, INNER_B, EPS = 4, 8, 1e-4, 64, 0.1


def load_scenes(paths, cap=None):
    """-> X (N, 11, D), U (N, 20, 4), S (N, NO, NS) as arrays + list of (start, end) row blocks, one per scene"""
    Xs, Us, Ss, blocks, off = [], [], [], [], 0
    for p in paths:
        d = np.load(p); n = len(d["scene"]) if cap is None else min(cap, len(d["scene"]))
        key = np.stack([d["worker"][:n], d["scene"][:n]], 1); cut = np.r_[0, np.nonzero((key[1:] != key[:-1]).any(1))[0] + 1, n]
        blocks += [(off + a, off + b) for a, b in zip(cut[:-1], cut[1:]) if b - a >= 6]
        Xs.append(d["X"][:n]); Us.append(d["U"][:n]); Ss.append(d["S"][:n]); off += n
    return np.concatenate(Xs), np.concatenate(Us), np.concatenate(Ss), blocks


def _noise(x):
    import torch
    B = len(x); xo = x[:, :NO * 13].view(B, NO, 13)
    xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
    x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
    return x


def v3_loss(m, x, cm, tg, st):
    """wm_v3's loss on 4-step windows (x0 noised as in v3)"""
    ex = st[..., 12]; x = _noise(x.clone()); lo = lh = 0.0
    for u in range(V.U):
        x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
        lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
    return lo + lh, float(lo), float(lh)


def meta(out, steps, paths, every=0):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    cap = int(os.environ["WM_META_MAX"]) if os.environ.get("WM_META_MAX") else None          # smoke test only
    X, Uc, S, blocks = load_scenes(paths, cap); to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    X, Uc, S = to(X), to(Uc), to(S); T = X.shape[1] - 1 - V.U + 1
    net = W3.net().to(dev); net.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); fast = copy.deepcopy(net)
    m_fast = W3.WMv3(fast); Path(out).parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    print("Reptile from wm_v3.pt: scenes", len(blocks), "windows", len(X), "meta batch", META_B, "inner", INNER, "x", INNER_B, "lr", INNER_LR, "eps", EPS, flush=True)
    for it in range(steps):
        delta = [torch.zeros_like(p) for p in net.parameters()]; ls = []
        for _ in range(META_B):
            a, b = blocks[int(rng.integers(len(blocks)))]
            fast.load_state_dict(net.state_dict()); opt = torch.optim.Adam(fast.parameters(), INNER_LR)
            for _k in range(INNER):
                i = torch.as_tensor(rng.integers(a, b, size=INNER_B), device=dev); t = torch.as_tensor(rng.integers(0, T, size=INNER_B), device=dev)
                x = X[i, t]; cm = torch.stack([Uc[i, 2 * t + j] for j in range(2 * V.U)], 1); tg = torch.stack([X[i, t + 1 + j] for j in range(V.U)], 1)
                loss, lo, lh = v3_loss(m_fast, x, cm, tg, S[i])
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(fast.parameters(), 1.0); opt.step()
            ls.append(float(loss))
            with torch.no_grad():
                for dp, pf, p in zip(delta, fast.parameters(), net.parameters()):
                    dp += pf - p
        with torch.no_grad():
            for dp, p in zip(delta, net.parameters()):
                p += EPS * dp / META_B
        if it % 200 == 0 or it == steps - 1:
            print("outer", it, "inner end loss (mean of", META_B, "scenes)", round(float(np.mean(ls)), 3), "wall_s", round(time.time() - t0), flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out).with_name(f"{Path(out).stem}_o{it + 1}.pt")); torch.save(net.state_dict(), ck); print("CK", it + 1, ck, flush=True)
    torch.save(net.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "meta":
        meta(a[1], int(a[2]), a[3].split(","), int(a[4]) if len(a) > 4 else 0)
