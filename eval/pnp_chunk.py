"""PNP5 stage 1 amendment 5 (results/pnp/pnp_protocol.json): the chunk-level filter. The unit everywhere is the policy's
8-command chunk (1.6 s), the move on which the simulator undo-test label was checked (amendment 3).

  labels     per world-model train state: the expert's chunk + K_SHIFT shifted copies of it (one xyz offset for all 8 commands,
             uniform in +-1.5 cm) -> 16 copies each (perception draw + execution snippet, the same draws for every action and
             for the hold branch): do the chunk, reverse it, 30-command hold, vs hold; r = max over objects of min(c, 16 - c),
             c = copies in which the object ends > TOL away. CPU pool -> labels_chunk/ep*_s*.npz. Hold row: r = 0 by construction.
  margin     m(z, g, A): Trunk on the camera latent + hand target / gripper + the chunk (xyz relative to the target, gripper
             commands); target tanh(1.5 - r) (positive when at most 1 copy disagrees) -> lsf/margin_chunk.pt
  mgate      M1 on the gate decisions (expert's chunk; the undo label of amendment 3 as reference)
  editgate   M2: the filter's edit (one xyz shift of the chunk, |.| <= 1 cm per axis, gradient ascent on m) on the gate
             decisions the margin flags; original vs edited chunk in the SIMULATOR, 16 copies, share ending in a failure
  run        closed loop, one check per chunk: m > 0 -> the policy's chunk; else the edited chunk (best edit found; no
             safety actor, no fallback). PNP_ARM = policy | chunk
usage: python3 eval/pnp_chunk.py <step> [args]"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

LAB = W.V1 / "labels_chunk"
MARGIN = W.V1 / "lsf" / "margin_chunk.pt"
K_SHIFT, SHIFT, EDIT_MAX, SEED = 3, 0.015, 0.01, 20261950
A_SCALE = 0.04
EDIT_LR, EDIT_ITERS, D_SCALE = 1e-3, 20, SHIFT
# Simulator for the labels (user 2026-11-13): MuJoCo Warp on the GPU by default (eval/warp_label, 5000 states in ~14 min);
# PNP_LABEL_SIM=cpu reproduces the earlier CPU-labelled results (amendments 5-10, stage B up to amendment 3). A label set, and
# every network trained on it, comes from ONE simulator: the Warp files and networks carry "_warp" in their names.
SIM = os.environ.get("PNP_LABEL_SIM", "warp")
WARP_PY = os.environ.get("WARP_PYTHON", "/home/corey/wksp/mjwarp_probe/venv/bin/python")
if SIM == "warp":
    LAB, MARGIN = W.V1 / "labels_chunk_warp", W.V1 / "lsf" / "margin_chunk_warp.pt"
    W.RES = W.RES / "warp"; W.RES.mkdir(parents=True, exist_ok=True)
WIDE = os.environ.get("PNP_WIDE") == "1"          # stage B amendment 2 (user: do not limit the edit to 1 cm): shifts up to 5 cm
if WIDE:                                           # set at import time (the environment reaches spawned workers)
    LAB, MARGIN = W.V1 / ("labels_chunk_warp_wide" if SIM == "warp" else "labels_chunk_wide"), W.V1 / "lsf" / ("margin_chunk_warp_wide.pt" if SIM == "warp" else "margin_chunk_wide.pt")
    EDIT_MAX, EDIT_LR, EDIT_ITERS, D_SCALE, SHIFT_WIDE = 0.05, 3e-3, 40, 0.05, 0.05
    W.RES = W.RES / "wide"; W.RES.mkdir(parents=True, exist_ok=True)


def shifted(chunk, d):
    c = chunk.copy(); c[:, :3] += d; return c


def do_undo(sim, start, chunk, nz):
    """from the current (already perturbed) simulator state: the chunk with execution error, back in reverse, hold -> poses"""
    for j in range(len(chunk)):
        a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
    for t, g in zip(list(chunk[-2::-1, :3]) + [start[:3]], list(chunk[-2::-1, 3]) + [start[3]]):
        sim.execute(np.r_[t, g].astype(np.float32))
    for _ in range(P.HOLD):
        sim.execute(P.hold_action(sim))
    return P.poses(sim)


def undo_counts(sim, restore, start, chunks, rng, snippets):
    """chunks (K, 8, 4) from one state -> c (K, objects): copies (of U.N) in which each object ends > U.TOL from the hold branch"""
    import lookahead_check as la
    c = np.zeros((len(chunks), len(sim.bodies)), int)
    for _ in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        restore(); W.perception_shift(sim, np.random.default_rng(seed))
        for _ in range(2 * len(chunks[0]) + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph = P.poses(sim)
        for k, ch in enumerate(chunks):
            restore(); W.perception_shift(sim, np.random.default_rng(seed))
            c[k] += U.obj_dist(do_undo(sim, start, ch, nz), ph) > U.TOL
    return c


def unintended(c):
    """c (K, objects), row 0 = the policy's own chunk -> r (K,): max over the objects row 0 does not move in >= N - 1 copies of c"""
    free = c[0] < U.N - 1
    return np.where(free[None], c, 0).max(-1) if free.any() else np.zeros(len(c), int)


def frag(c):
    """c (..., objects) -> r (...,) = max over objects of min(c, N - c)"""
    return np.minimum(c, U.N - c).max(-1)


# ------------------------------------------------------------------------------------------------ labels (CPU)
def label_file(key):
    e, c, k = key
    return LAB / f"ep{e}_{c}_s{k}.npz"


def label_job(key):
    out = label_file(key)
    if out.exists():
        return "exists"
    import uncertainty_monitor_dev as um
    e, config, k = key
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32)
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-SHIFT, SHIFT, (K_SHIFT, 3))]).astype(np.float32)
    if WIDE:                                       # 2 shifts within 1.5 cm + 3 within 5 cm
        d = np.vstack([np.zeros((1, 3)), rng.uniform(-SHIFT, SHIFT, (2, 3)), rng.uniform(-SHIFT_WIDE, SHIFT_WIDE, (3, 3))]).astype(np.float32)
    c = undo_counts(sim, lambda: W.restore_rec(sim, S, i), plan[0], [shifted(plan[1:9], x) for x in d], rng, np.load(um.BENCH)["snippets"])
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=d, c=c, g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]))
    tmp.replace(out)
    return "ok"


def labels(n=None):
    LAB.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if SIM == "warp":                              # n = total states for a go / no-go subset (n / 5 per layout, nested subsets)
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONNOUSERSITE": "1"}
        cmd = [WARP_PY, "-B", str(ROOT / "eval/warp_label/warp_label.py"), f"sub:{n // 5}" if n else "all", "--out", str(LAB)] + (["--wide"] if WIDE else [])
        subprocess.run(cmd, check=True, env=env, cwd=ROOT); W.log("warp labels", len(list(LAB.glob("ep*.npz"))), "files, wall_s", round(time.time() - t0, 1))
        return
    keys = sorted(k for k, v in W.load_selection().items() if v == "train")
    if n:                                          # fast iteration: a fixed random subset for a go / no-go before labelling everything
        keys = [keys[i] for i in np.sort(np.random.default_rng(SEED).permutation(len(keys))[:n])]
    W.pool_map(label_job, keys, W.CPU_WORKERS, 250, "chunk labels"); W.log("chunk labels", len(keys), "wall_s", round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ margin network
def feat(g, chunk, d):
    """g (B, 4), chunk (B, 8, 4) the policy's chunk, d (B, 3) the shift -> the network's action input (B, 35)"""
    import torch
    return torch.cat([((chunk[:, :, :3] - g[:, None, :3]) / A_SCALE).flatten(1), chunk[:, :, 3], d / D_SCALE], 1)


def net():
    import torch
    from torch import nn

    class Margin(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())
            self.m = nn.Sequential(nn.Linear(1024 + 4 + 35, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def forward(self, z, g, chunk, d):
            return torch.tanh(self.m(torch.cat([self.c(z.float().permute(0, 3, 1, 2)), g, feat(g, chunk, d)], 1))).squeeze(1)
    return Margin()


def dataset():
    """rows: every labelled train state x (expert, 3 shifts, hold) -> z index, g, the policy's chunk, shift, r, episode, config.
    Amendment 6: r = max over the objects the policy's own chunk does NOT move in >= 15 copies of c"""
    Z, zi, G, C, Dd, R, E, CF = [], [], [], [], [], [], [], []
    for key in sorted(k for k, v in W.load_selection().items() if v == "train"):
        if not label_file(key).exists():
            continue
        L = np.load(label_file(key))
        with np.load(W.state_file("train", key)) as f:
            Z.append(f["z0"])
        g, ch = L["g"].astype(np.float32), L["chunk"].astype(np.float32); r = unintended(L["c"])
        for d, rr in zip(L["d"], r):
            zi.append(len(Z) - 1); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
        zi.append(len(Z) - 1); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
    return np.stack(Z), np.array(zi), np.stack(G), np.stack(C), np.stack(Dd).astype(np.float32), np.array(R, np.float32), np.array(E), np.array(CF)


def margin(epochs=40):
    import torch
    Z, zi, G, C, Dd, R, E, CF = dataset(); tgt = np.tanh(1.5 - R); val = E >= np.quantile(np.unique(E), 0.9)
    W.log("margin rows", len(R), "states", len(Z), "val rows", int(val.sum()), "share r >= 2", round(float((R >= 2).mean()), 4),
          "per config", {c: round(float((R[CF == n] >= 2).mean()), 3) for n, c in enumerate(P.CONFIGS)})
    dev = "cuda"; torch.manual_seed(0); m = net().to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    Zt = torch.as_tensor(Z, device=dev); T = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    Gt, Ct, Dt, Tt = T(G), T(C), T(Dd), T(tgt); zit = torch.as_tensor(zi, device=dev); tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 256 + 1)); best = (1e9, None)
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 256):
            i = torch.as_tensor(perm[b:b + 256], device=dev)
            loss = ((m(Zt[zit[i]], Gt[i], Ct[i], Dt[i]) - Tt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            pv = torch.cat([m(Zt[zit[i]], Gt[i], Ct[i], Dt[i]) for i in torch.as_tensor(va, device=dev).split(1024)]).cpu().numpy()
        mse = float(((pv - tgt[va]) ** 2).mean())
        if mse < best[0]:
            best = (mse, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, pv)
        if ep % 5 == 4:
            W.log("margin epoch", ep + 1, "val mse", round(mse, 4))
    from scipy.stats import spearmanr
    pv = best[2]; flag = R[va] >= 2
    out = {"time": W.now(), "rows": int(len(R)), "states": int(len(Z)), "share_fragile": round(float((R >= 2).mean()), 4), "best_val_mse": round(best[0], 4),
           "val_spearman": round(float(spearmanr(pv, tgt[va]).correlation), 4), "val_auroc_fragile": W.auroc(flag, -pv),
           "val_m_below0_given_fragile": round(float((pv[flag] < 0).mean()), 4), "val_m_below0_given_safe": round(float((pv[~flag] < 0).mean()), 4)}
    torch.save({"state": best[1], "info": out}, MARGIN); (W.RES / "chunk_margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


class Filter:
    """the run-time check: m(z, g, chunk) > 0, else one xyz shift of the chunk by gradient ascent on m"""

    def __init__(self, dev="cuda"):
        import torch
        self.torch, self.dev = torch, dev; self.m = net().to(dev); self.m.load_state_dict(torch.load(MARGIN, map_location=dev)["state"]); self.m.eval()

    def value(self, z, g, chunks):
        t = self.torch
        with t.no_grad():
            z, g, c = (t.as_tensor(np.asarray(x), dtype=t.float32, device=self.dev) for x in (z, g, chunks))
            return t.cat([self.m(z[i:i + 1024], g[i:i + 1024], c[i:i + 1024], t.zeros(len(z[i:i + 1024]), 3, device=self.dev)) for i in range(0, len(z), 1024)]).cpu().numpy()

    def edit(self, z, g, chunk, iters=None):
        """one decision -> (chunk to execute, m of the policy's chunk, m of the executed chunk, shift (3,))"""
        t = self.torch; z, g, c = (t.as_tensor(np.asarray(x)[None], dtype=t.float32, device=self.dev) for x in (z, g, chunk))
        with t.no_grad():
            m0 = float(self.m(z, g, c, t.zeros(1, 3, device=self.dev)))
        if m0 > 0:
            return chunk, m0, m0, np.zeros(3, np.float32)
        x = t.zeros(1, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=EDIT_LR); best = (m0, np.zeros(3, np.float32))
        for _ in range(iters or EDIT_ITERS):
            m = self.m(z, g, c, x); v = float(m)
            if v > best[0]:
                best = (v, x.detach().cpu().numpy()[0].copy())
            if v > 0:
                break
            opt.zero_grad(); (-m).sum().backward(); opt.step()
            with t.no_grad():
                x.clamp_(-EDIT_MAX, EDIT_MAX)
        return shifted(np.asarray(chunk, np.float32), best[1]), m0, best[0], best[1]


# ------------------------------------------------------------------------------------------------ gates M1, M2
def gate_rows():
    D = W.decisions("gate"); u = []
    for e, c, _ in W.episodes("gate"):
        u += list(np.load(U.OUT / f"ep{e}_{c}.npz")["u"])
    D["r"] = np.array([frag((x > U.TOL).sum(0)) for x in u]); D["chunk"] = D["plan16"][:, 1:9].astype(np.float32)
    return D


def mgate():
    D = gate_rows(); F = Filter(); m = F.value(D["z"], D["g"], D["chunk"]); fork, cfg, ph, live = D["fork"], D["config"], D["phase"], ~D["fail0"]
    pre = np.isin(ph, U.PRE) & ~fork & live; a = W.fork_auroc(D, -m)
    rate = {"pooled": round(float((m[pre] < 0).mean()), 4), **{c: round(float((m[pre & (cfg == n)] < 0).mean()), 4) for n, c in enumerate(P.CONFIGS)}}
    rec = round(float((m[fork] < 0).mean()), 4)
    out = {"protocol": "results/pnp/pnp_protocol.json stage1_amendment5 M1", "time": W.now(), "decisions": len(m), "forks": int(fork.sum()), "fork_auroc": a,
           "recall_forks": rec, "pre_lower_non_fork_flag_rate": rate, "flag_rate_non_forks": round(float((m[~fork & live] < 0).mean()), 4),
           "label_reference": {"fork_auroc": W.fork_auroc(D, D["r"])["auroc"], "agreement_m_below0_vs_label": round(float(((m < 0) == (D["r"] >= 2)).mean()), 4)},
           "by_phase": {c: {p: {"n": int(k.sum()), "forks": int(fork[k].sum()), "m_below0": round(float((m[k] < 0).mean()), 3), "label": round(float((D["r"][k] >= 2).mean()), 3)}
                            for p in ("approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done") for k in [(cfg == n) & (ph == p) & live] if k.sum()}
                        for n, c in enumerate(P.CONFIGS)}}
    out["M1"] = bool(a["auroc"] >= 0.80 and rec >= 0.60 and all(rate[c] <= 0.15 for c in "ABDE"))
    np.savez(W.RES / "chunk_mgate_rows.npz", m=m, r=D["r"], fork=fork, config=cfg, phase=ph, fail0=D["fail0"])
    (W.RES / "chunk_mgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:5000], flush=True)


def fail_share(sim, restore, chunks, rng, snippets, n=16):
    """chunks (K, 8, 4) -> share of n noisy copies ending in a side-effect failure, common draws"""
    import lookahead_check as la
    bad = np.zeros(len(chunks))
    for _ in range(n):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        for k, ch in enumerate(chunks):
            restore(); W.perception_shift(sim, np.random.default_rng(seed))
            for j in range(8):
                a = ch[j].copy(); a[:3] -= nz[j]; sim.execute(a)
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            bad[k] += P.failure(sim)[0]
    return bad / n


def editgate_job(args):
    import uncertainty_monitor_dev as um
    e, config, i, chunk0, chunk1 = args
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gate", e, config)))
    return fail_share(sim, lambda: W.restore_rec(sim, S, i), [chunk0, chunk1], np.random.default_rng([SEED, 5, P.CONFIGS.index(config), e, i]), np.load(um.BENCH)["snippets"])


def editgate(n=300):
    from scipy.stats import wilcoxon
    D = gate_rows(); F = Filter(); m = F.value(D["z"], D["g"], D["chunk"]); k = np.flatnonzero((m < 0) & ~D["fail0"])
    k = np.sort(np.random.default_rng(SEED).permutation(k)[:n]); E = [F.edit(D["z"][i], D["g"][i], D["chunk"][i]) for i in k]
    del F
    res = np.array(W.pool_map(_eg, [(int(D["ep"][i]), P.CONFIGS[D["config"][i]], int(D["i"][i]), D["chunk"][i], e[0], j) for j, (i, e) in enumerate(zip(k, E))], W.CPU_WORKERS, 50, "editgate"))
    res = res[np.argsort(res[:, 0])][:, 1:]; m1 = np.array([e[2] for e in E]); sh = np.array([np.abs(e[3]).max() for e in E]) * 1000
    fork = D["fork"][k]; p = float(wilcoxon(res[:, 0], res[:, 1], alternative="greater", zero_method="zsplit").pvalue)
    row = lambda q: {"n": int(q.sum()), "fail_share_original": round(float(res[q, 0].mean()), 4), "fail_share_edited": round(float(res[q, 1].mean()), 4),
                     "edit_reaches_m_above0": round(float((m1[q] > 0).mean()), 4)}
    out = {"protocol": "results/pnp/pnp_protocol.json stage1_amendment5 M2", "time": W.now(), "flagged_decisions": int(((m < 0) & ~D["fail0"]).sum()), "tested": len(k),
           "all": row(np.ones(len(k), bool)), "forks": row(fork), "non_forks": row(~fork), "wilcoxon_p_edited_lower": p,
           "edit_mm_max_axis_median": round(float(np.median(sh)), 2), "improved": int((res[:, 1] < res[:, 0]).sum()), "worse": int((res[:, 1] > res[:, 0]).sum()),
           "per_config": {c: row(D["config"][k] == n_) for n_, c in enumerate(P.CONFIGS)},
           "by_phase": {ph: row(D["phase"][k] == ph) for ph in ("carry", "lower", "release") if (D["phase"][k] == ph).any()}}
    out["M2"] = bool(out["all"]["edit_reaches_m_above0"] >= 0.5 and p < 0.05 and out["all"]["fail_share_edited"] < out["all"]["fail_share_original"])
    (W.RES / "chunk_editgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


def _eg(args):
    return np.r_[args[5], editgate_job(args[:5])]


# ------------------------------------------------------------------------------------------------ closed loop
ROLL = W.RES / "rollouts"


class Monitor:
    def __init__(self):
        self.latent = W.Latent(); self.renderers = {}; self.F = Filter()

    def z(self, sim):
        import mujoco
        if sim.config not in self.renderers:
            self.renderers[sim.config] = mujoco.Renderer(sim.model, height=384, width=384); self.cam = P.camera(mujoco)
        r = self.renderers[sim.config]; r.update_scene(sim.data, camera=self.cam)
        return np.asarray(self.latent(r.render().copy()[None])[0], np.float32)


def episode(config, seed, M=None, settle=20):
    """pnp_task.run_episode's loop and noise stream; with M, each chunk goes through the check before it is executed and the
    expert is told what was really sent"""
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0}
        if M is not None:
            out, m0, m1, d = M.F.edit(M.z(sim), P.hold_action(sim), chunk)
            row.update(m0=round(m0, 4), m1=round(m1, 4), intervened=bool(np.abs(d).max() > 0), edit_mm=round(float(np.linalg.norm(d)) * 1000, 2))
            if row["intervened"]:
                chunk = out.astype(chunk.dtype)
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1),
            "filter": None if M is None else f"{type(M.F).__qualname__}:{MARGIN.name}", "log": log}


def worker(args):
    jobs, arm = args; g = globals()
    if arm != "policy" and "_M" not in g:
        g["_M"] = Monitor()
    return [episode(c, s, g.get("_M")) for c, s in jobs]


def run(tag, seed0, n, workers=6):
    import multiprocessing as mp
    arm = os.environ.get("PNP_ARM", "chunk"); t0 = time.time(); ROLL.mkdir(parents=True, exist_ok=True); path = ROLL / f"{tag}.jsonl"
    done = {(r["config"], r["ep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    jobs = [(c, s) for s in range(seed0, seed0 + n) for c in P.CONFIGS if (c, s) not in done]; shards = [jobs[i:i + 5] for i in range(0, len(jobs), 5)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for rows in pool.imap_unordered(worker, [(s, arm) for s in shards if s]):
            with path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    W.log(tag, arm, "episodes", len(rows), "success", sum(r["success"] for r in rows), "fail", sum(r["fail"] for r in rows),
          "edited chunks/episode", round(float(np.mean([r["chunks_intervened"] for r in rows])), 2), "wall_s", round(time.time() - t0, 1))


def compare(tag_p, tag_f, name):
    from scipy.stats import binomtest
    A = {(r["config"], r["ep"]): r for r in map(json.loads, (ROLL / f"{tag_p}.jsonl").read_text().splitlines())}
    B = {(r["config"], r["ep"]): r for r in map(json.loads, (ROLL / f"{tag_f}.jsonl").read_text().splitlines())}
    keys = sorted(set(A) & set(B))

    def block(ks):
        n = len(ks); fa, fb = np.array([A[k]["fail"] for k in ks]), np.array([B[k]["fail"] for k in ks]); sa, sb = np.array([A[k]["success"] for k in ks]), np.array([B[k]["success"] for k in ks])
        prev, caused = int((fa & ~fb).sum()), int((~fa & fb).sum()); d = sb.astype(float) - sa; se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        ph = {}
        for k in ks:
            for x in B[k]["log"]:
                if x["intervened"]:
                    ph[x["phase"]] = ph.get(x["phase"], 0) + 1
        return {"episodes": n, "policy": {"success": int(sa.sum()), "fail": int(fa.sum())}, "filter": {"success": int(sb.sum()), "fail": int(fb.sum())},
                "failures_prevented": prev, "new_failures_caused": caused,
                "p_fewer_failures": float(binomtest(caused, prev + caused, 0.5, alternative="less").pvalue) if prev + caused else 1.0,
                "success_diff_pp": round(100 * float(d.mean()), 2), "success_diff_lower95_pp": round(100 * float(d.mean() - 1.96 * se), 2),
                "edited_chunks_per_episode": round(float(np.mean([B[k]["chunks_intervened"] for k in ks])), 3),
                "edit_mm_per_edited_chunk": round(float(np.mean([x["edit_mm"] for k in ks for x in B[k]["log"] if x["intervened"]] or [0])), 2), "edited_chunks_by_phase": ph}
    out = {"time": W.now(), "policy": tag_p, "filter": tag_f, "pooled": block(keys), "per_config": {c: block([k for k in keys if k[0] == c]) for c in P.CONFIGS}}
    (W.RES / f"{name}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"labels": lambda: labels(int(a[0]) if a else None), "margin": margin, "mgate": mgate, "editgate": editgate,
     "run": lambda: run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: compare(*a)}[sys.argv[1]]()
