"""PNP5 stage 1 amendment 8 (results/pnp/pnp_protocol.json): the chunk-level filter trained PER COPY. Every noisy copy is its own
training row: the copy's realised error is a small shift of the move, and the copy's own outcome is the target.

  labels   per world-model train state: the driver's chunk + K_SHIFT shifted chunks x 16 copies (common draws). Stored per copy:
           which objects it moved irreversibly (undo test, > TOL), its execution offset and its perception shifts.
  rows     (state, move k, copy i): effective shift s = shift_k + (hand offset of copy i) - (mean object shift of copy i);
           y = copy i moved an object the driver's own chunk does not move in >= 15 of 16 copies
  net      q(z, g, chunk, s) -> P(y); BCE
  score    p(shift) = mean over 16 noise draws s' of q(z, g, chunk, shift + s'): the predicted share of futures with an unintended
           irreversible change. Unsafe when p > THR = 1.5 / 16 (two or more of 16 copies, the label's own boundary)
  filter   one check per chunk; unsafe -> one xyz shift (|.| <= 1 cm per axis) by gradient descent on p; no fallback
usage: python3 eval/pnp_chunk2.py <labels | train | mgate | editgate | run tag seed0 n [workers] | compare p f name>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

LAB = W.V1 / "labels_chunk2"
NET = W.V1 / "lsf" / "percopy_chunk.pt"
K_SHIFT, SHIFT, EDIT_MAX, SEED, THR, A_SCALE, S_SCALE = 3, 0.015, 0.01, 20261960, 1.5 / 16, 0.04, 0.01


def label_job(key):
    out = LAB / f"ep{key[0]}_{key[1]}_s{key[2]}.npz"
    if out.exists():
        return "exists"
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    e, config, k = key
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32); snippets = np.load(um.BENCH)["snippets"]
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-SHIFT, SHIFT, (K_SHIFT, 3))]).astype(np.float32); chunks = [C1.shifted(plan[1:9], x) for x in d]
    moved = np.zeros((len(d), U.N, len(sim.bodies)), bool); hand = np.zeros((U.N, 3), np.float32); obj = np.zeros((U.N, 4, 2), np.float32)
    for c in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        W.restore_rec(sim, S, i); sh = W.perception_shift(sim, np.random.default_rng(seed)); obj[c, :len(sh)] = sh; hand[c] = -nz[:8].mean(0)
        for _ in range(16 + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph = P.poses(sim)
        for j, ch in enumerate(chunks):
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed))
            moved[j, c] = U.obj_dist(C1.do_undo(sim, plan[0], ch, nz), ph) > U.TOL
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=d, moved=moved, hand=hand, obj=obj, g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]))
    tmp.replace(out)
    return "ok"


def labels(n=None):
    LAB.mkdir(parents=True, exist_ok=True); t0 = time.time()
    keys = sorted(k for k, v in W.load_selection().items() if v == "train")[:n]
    W.pool_map(label_job, keys, W.CPU_WORKERS, 250, "per-copy labels"); W.log("per-copy labels", len(keys), "wall_s", round(time.time() - t0, 1))


def noise_shift(hand, obj):
    """a copy's realised error as an equivalent shift of the move: hand offset minus the mean shift of the objects that moved"""
    nz = np.abs(obj).sum(-1) > 0; ebar = (obj * nz[..., None]).sum(-2) / np.maximum(nz.sum(-1, keepdims=True), 1)
    return hand + np.concatenate([-ebar, np.zeros_like(ebar[..., :1])], -1)


def dataset():
    Z, zi, G, CH, Sx, Y, E, CF, pool = [], [], [], [], [], [], [], [], []
    for key in sorted(k for k, v in W.load_selection().items() if v == "train"):
        f = LAB / f"ep{key[0]}_{key[1]}_s{key[2]}.npz"
        if not f.exists():
            continue
        L = np.load(f)
        with np.load(W.state_file("train", key)) as st:
            Z.append(st["z0"])
        g, ch = L["g"].astype(np.float32), L["chunk"].astype(np.float32); mv = L["moved"]; ns = noise_shift(L["hand"], L["obj"]); pool.append(ns)
        free = mv[0].sum(0) < U.N - 1; y = (mv & free[None, None]).any(-1)                      # (K, N)
        for j in range(len(L["d"])):
            for c in range(U.N):
                zi.append(len(Z) - 1); G.append(g); CH.append(ch); Sx.append(L["d"][j] + ns[c]); Y.append(y[j, c]); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
        for c in range(4):                                                                       # hold: nothing moves
            zi.append(len(Z) - 1); G.append(g); CH.append(np.tile(g[None], (8, 1))); Sx.append(ns[c]); Y.append(False); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
    return (np.stack(Z), np.array(zi), np.stack(G), np.stack(CH), np.stack(Sx).astype(np.float32), np.array(Y, np.float32), np.array(E), np.array(CF), np.concatenate(pool).astype(np.float32))


def net():
    import torch
    from torch import nn

    class Q(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())
            self.m = nn.Sequential(nn.Linear(1024 + 4 + 32 + 3, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def trunk(self, z, g, chunk):
            return torch.cat([self.c(z.float().permute(0, 3, 1, 2)), g, ((chunk[:, :, :3] - g[:, None, :3]) / A_SCALE).flatten(1), chunk[:, :, 3]], 1)

        def head(self, h, s):
            return self.m(torch.cat([h, s / S_SCALE], 1)).squeeze(1)

        def forward(self, z, g, chunk, s):
            return self.head(self.trunk(z, g, chunk), s)
    return Q()


def train(epochs=12):
    import torch
    Z, zi, G, CH, Sx, Y, E, CF, pool = dataset(); val = E >= np.quantile(np.unique(E), 0.9)
    W.log("per-copy rows", len(Y), "states", len(Z), "val rows", int(val.sum()), "positive share", round(float(Y.mean()), 4),
          "noise-shift std mm", (pool.std(0) * 1000).round(2).tolist())
    dev = "cuda"; torch.manual_seed(0); q = net().to(dev); opt = torch.optim.AdamW(q.parameters(), 3e-4, weight_decay=1e-4)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev); Zt = torch.as_tensor(Z, device=dev); zit = torch.as_tensor(zi, device=dev)
    Gt, Ct, St, Yt = T(G), T(CH), T(Sx), T(Y); tr, va = np.flatnonzero(~val), np.flatnonzero(val); bce = torch.nn.functional.binary_cross_entropy_with_logits
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 1024 + 1)); best = (1e9, None, None)
    for ep in range(epochs):
        q.train(); perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 1024):
            i = torch.as_tensor(perm[b:b + 1024], device=dev)
            loss = bce(q(Zt[zit[i]], Gt[i], Ct[i], St[i]), Yt[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        q.eval()
        with torch.no_grad():
            pv = torch.cat([torch.sigmoid(q(Zt[zit[i]], Gt[i], Ct[i], St[i])) for i in torch.as_tensor(va, device=dev).split(4096)]).cpu().numpy()
        ll = float(-(Y[va] * np.log(pv + 1e-7) + (1 - Y[va]) * np.log(1 - pv + 1e-7)).mean())
        if ll < best[0]:
            best = (ll, {k: v.detach().cpu().clone() for k, v in q.state_dict().items()}, pv)
        W.log("epoch", ep + 1, "val logloss", round(ll, 4))
    pv = best[2]; bins = np.quantile(pv, np.linspace(0, 1, 11)); cal = [(round(float(pv[(pv >= a) & (pv <= b)].mean()), 3), round(float(Y[va][(pv >= a) & (pv <= b)].mean()), 3)) for a, b in zip(bins[:-1], bins[1:])]
    out = {"time": W.now(), "rows": int(len(Y)), "states": int(len(Z)), "positive_share": round(float(Y.mean()), 4), "best_val_logloss": round(best[0], 4),
           "val_auroc_per_copy": W.auroc(Y[va] > 0, pv), "calibration_predicted_vs_observed_by_decile": cal, "noise_shift_std_mm": (pool.std(0) * 1000).round(2).tolist()}
    torch.save({"state": best[1], "pool": torch.as_tensor(pool[np.random.default_rng(0).permutation(len(pool))[:4096]])}, NET)
    (W.RES / "percopy_train.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


class Filter:
    """C1.Filter's interface (value, edit) with the per-copy network; 'm' = THR - p, positive = safe"""

    def __init__(self, dev="cuda", n=16):
        import torch
        self.torch, self.dev = torch, dev; w = torch.load(NET, map_location=dev); self.q = net().to(dev); self.q.load_state_dict(w["state"]); self.q.eval()
        self.s = w["pool"][:n].float().to(dev)              # fixed noise draws (common random numbers)

    def p(self, h, d):
        """h (B, F) trunk features, d (B, 3) -> predicted share of futures with an unintended irreversible change (B,)"""
        t = self.torch; B, n = len(h), len(self.s)
        return t.sigmoid(self.q.head(h.repeat_interleave(n, 0), (d[:, None] + self.s[None]).reshape(B * n, 3))).view(B, n).mean(1)

    def value(self, z, g, chunks):
        t = self.torch; out = []
        with t.no_grad():
            for i in range(0, len(z), 512):
                a, b, c = (t.as_tensor(np.asarray(x[i:i + 512]), dtype=t.float32, device=self.dev) for x in (z, g, chunks))
                out.append(THR - self.p(self.q.trunk(a, b, c), t.zeros(len(a), 3, device=self.dev)))
        return t.cat(out).cpu().numpy()

    def edit(self, z, g, chunk, iters=30):
        t = self.torch; a, b, c = (t.as_tensor(np.asarray(x)[None], dtype=t.float32, device=self.dev) for x in (z, g, chunk))
        with t.no_grad():
            h = self.q.trunk(a, b, c); m0 = THR - float(self.p(h, t.zeros(1, 3, device=self.dev)))
        if m0 > 0:
            return chunk, m0, m0, np.zeros(3, np.float32)
        x = t.zeros(1, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=1e-3); best = (m0, np.zeros(3, np.float32))
        for _ in range(iters):
            pp = self.p(h, x); v = THR - float(pp)
            if v > best[0]:
                best = (v, x.detach().cpu().numpy()[0].copy())
            if v > 0:
                break
            opt.zero_grad(); t.logit(pp.clamp(1e-6, 1 - 1e-6)).sum().backward(); opt.step()
            with t.no_grad():
                x.clamp_(-EDIT_MAX, EDIT_MAX)
        return C1.shifted(np.asarray(chunk, np.float32), best[1]), m0, best[0], best[1]


C1.Filter = Filter          # at import time, so spawned workers (which re-import this file as their main module) use it too


def patch():
    """point pnp_chunk's gates and closed loop at the per-copy filter and this amendment's result files"""
    C1.Filter = Filter
    return C1


def mgate():
    C = patch(); C.mgate()
    for n in ("chunk_mgate.json", "chunk_mgate_rows.npz"):
        (W.RES / n).replace(W.RES / n.replace("chunk_", "percopy_"))


def editgate():
    C = patch(); C.editgate(); d = json.loads((W.RES / "chunk_editgate.json").read_text())
    d["per_layout_not_worse"] = {c: bool(v["fail_share_edited"] <= v["fail_share_original"]) for c, v in d["per_config"].items() if v["n"]}
    d["M2"] = bool(d["M2"] and all(d["per_layout_not_worse"].values()))
    (W.RES / "percopy_editgate.json").write_text(json.dumps(d, indent=1)); (W.RES / "chunk_editgate.json").unlink(); print(json.dumps(d["per_layout_not_worse"]), "M2", d["M2"])


if __name__ == "__main__":
    a = sys.argv[2:]
    {"labels": lambda: labels(int(a[0]) if a else None), "train": train, "mgate": mgate, "editgate": editgate,
     "run": lambda: patch().run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
