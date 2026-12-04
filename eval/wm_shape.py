"""World-model step 3 (pnp_protocol state_filter_v2 wm_topple_diagnosis.shape_data, user 2026-11-27): leaning-object data with RANDOMISED
SHAPES. 50 synthetic layouts w000-w049, each a copy of training layout c00(i mod 10) with one neighbour resized (half-width U(0.006,
0.022) m, height / half-width U(1.5, 8), half-height <= 0.07 m), registered at the END of the layout list (existing indices unchanged).
IMPORT THIS MODULE BEFORE anything that imports pnp_sjf (its layout table is built at import).
  make                 -> results/program_b/wm_diag/layouts_shape.json
  record [per] [procs] -> results/program_b/wm_diag/shape.npz (wm_lean format), the resized neighbour leaning
  train | analyse | gate   wm_overfit.train (WMO_* env) / wm_diag.analyse (WMDIAG_TAG) / wm_imag.gate, with the layouts registered
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/wm_shape.py make|record|train|analyse|gate"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import pnp_task as P  # noqa: E402

OUT = ROOT / "results/program_b/wm_diag"
LAY = OUT / "layouts_shape.json"
N_LAY, SEED = 50, 20261127
SEEDS = list(range(110000, 110180))


def register():
    if not LAY.exists():
        return []
    lay = json.loads(LAY.read_text())
    for k in sorted(lay):
        g = lay[k]; P.CFG[k] = {**g, "half": tuple(g["half"]), "T": tuple(g["T"]), "nb": [(tuple(e[0]), e[1], e[2]) for e in g["nb"]]}
        if k not in P.ALL_CONFIGS:
            P.ALL_CONFIGS = P.ALL_CONFIGS + [k]
    return sorted(lay)


NAMES = register()


def _candidate(rng, i):
    base = P.CFG[f"c{i % 10:03d}"]; nb = [list(e) for e in base["nb"]]; j = int(rng.integers(len(nb)))
    (ox, oy, oz), shape, ext = nb[j][0], nb[j][1], dict(nb[j][2])
    w = rng.uniform(0.006, 0.022); hz = min(0.07, w * rng.uniform(1.5, 8.0))
    new = (w, w, hz) if ext["shape"] == "cylinder" else (w, w * rng.uniform(1.0, 2.5), hz)
    o = np.asarray(ext["off"], float); dist = np.linalg.norm(o); u = o / dist
    grow = max(new[0], new[1]) - max(ox, oy)
    ext["off"] = [round(float(v), 4) for v in u * (dist + max(0.0, grow))]
    nb[j] = [[round(v, 4) for v in new], shape, ext]
    c = {**{k: v for k, v in base.items() if k != "nb"}, "half": list(base["half"]), "T": list(base["T"]), "nb": nb, "lean_nb": j}
    return c


def make():
    import gen_clutter as GC
    rng = np.random.default_rng(SEED); out = {}
    i = 0
    while len(out) < N_LAY:
        name = f"w{len(out):03d}"; c = _candidate(rng, i); i += 1
        if not GC.scene_ok(name, c):
            continue
        sim = P.PnpSim(name); sim.reset(SEEDS[0]); m, d = sim.model, sim.data; objs = set(sim.bodies)
        touch = any(m.geom_bodyid[k.geom1] in objs and m.geom_bodyid[k.geom2] in objs for k in d.contact[:d.ncon]); sim.close()
        if touch:
            continue
        out[name] = c; hx, hy, hz = c["nb"][c["lean_nb"]][0]
        print(name, "from", f"c{(i - 1) % 10:03d}", "neighbour", c["lean_nb"], "half", c["nb"][c["lean_nb"]][0], "h / w", round(hz / hx, 2), flush=True)
    LAY.write_text(json.dumps(out, indent=1)); print("wrote", LAY, len(out), "tried", i, flush=True)


def job(args):
    import pnp_ibe as IB
    import wm_lean as WL
    J = IB.J; SD = J.SD
    config, n = args; ci = P.ALL_CONFIGS.index(config); tok = P.CFG[config]["lean_nb"] + 1
    sim = J.W.cpu_sim(config); rng = np.random.default_rng([20261127, 3, ci]); H = WL.HOLD
    X = np.zeros((n, H // 2 + 1, SD.DIM), np.float32); U = np.zeros((n, H, 4), np.float32)
    meta = {k: np.zeros(n) for k in ("tok", "tilt0", "w0", "toppled", "tries")}
    for i in range(n):
        seed = SEEDS[i % len(SEEDS)]; b = sim.bodies[tok]
        for t in range(50):
            sim.reset(seed); th, w = rng.uniform(0, WL.TILT_MAX), rng.uniform(-WL.W_MAX, WL.W_MAX)
            if WL.lean(sim, P, b, rng, th, w):
                break
        meta["tries"][i] = t + 1; X[i, 0] = SD.state(sim)
        for c in range(H):
            u = P.hold_action(sim); U[i, c] = np.asarray(u, np.float32)[:4]; sim.execute(u)
            if c % 2 == 1:
                X[i, c // 2 + 1] = SD.state(sim)
        meta["tok"][i], meta["tilt0"][i], meta["w0"][i] = tok, th, w
        meta["toppled"][i] = float(P.tilts(sim)[tok] >= P.TOPPLE_DEG or sim.data.xpos[b][2] < P.TABLE_Z - 0.02)
    return config, ci, X, U, meta


def record(per=80, procs=8):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        res = sorted(pool.imap_unordered(job, [(c, per) for c in NAMES]), key=lambda r: r[1])
    X = np.concatenate([r[2] for r in res]); U = np.concatenate([r[3] for r in res]); cfg = np.concatenate([np.full(len(r[2]), r[1]) for r in res])
    meta = {k: np.concatenate([r[4][k] for r in res]) for k in res[0][4]}
    np.savez(OUT / "shape.npz", X=X, U=U, cfg=cfg, **meta)
    print("recorded", X.shape, "toppled share", round(float(meta["toppled"].mean()), 3), "mean tries", round(float(meta["tries"].mean()), 2), flush=True)


def own_fit(path, data):
    """rollouts of the model on a generated data file: share of its topplers reproduced, non-topplers kept upright"""
    import torch
    import wm_imag as WI
    from wm_diag import tilt_of
    L = np.load(data); X, U, cfg, tok, top = L["X"], L["U"], L["cfg"].astype(int), L["tok"].astype(int), L["toppled"].astype(bool)
    wm = WI.load_wm(path, "cpu"); x = torch.as_tensor(X[:, 0]); cf = torch.as_tensor(cfg)
    with torch.no_grad():
        for s in range(10):
            x = wm.step(x, cf, torch.as_tensor(U[:, 2 * s:2 * s + 2]))
    xe = x.numpy(); tl = np.array([tilt_of(xe[i], tok[i]) for i in range(len(xe))]); pt = tl >= P.TOPPLE_DEG
    return {"topplers": int(top.sum()), "topplers_reproduced": round(float(pt[top].mean()), 3), "non_topplers_upright": round(float((~pt[~top]).mean()), 3)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "make":
        make()
    elif a[0] == "record":
        record(int(a[1]) if len(a) > 1 else 80, int(a[2]) if len(a) > 2 else 8)
    elif a[0] == "train":
        import wm_overfit as WO
        WO.train(int(a[1]) if len(a) > 1 else 20000)
    elif a[0] == "analyse":
        import wm_diag as WD
        WD.analyse()
        r = {"own_data_fit": own_fit(OUT / "wm_shape.pt", OUT / "shape.npz"), "step2_data_fit": own_fit(OUT / "wm_shape.pt", OUT / "lean.npz")}
        (OUT / "fit_shape.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r), flush=True)
    elif a[0] == "gate":
        import wm_imag as WI
        WI.gate(a[1])
