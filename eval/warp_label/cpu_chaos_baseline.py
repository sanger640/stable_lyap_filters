"""Chaos baseline for the mujoco_warp labeller (run in dp_venv, CPU): pnp_chunk.label_job's labels recomputed with the SAME
draws (shifts, perception seeds, snippets) but every executed target moved by an independent N(0, eps) per axis (default
1 micrometre; the controller's stored target is put back after each command, so holds do not drift). eps = 0 must reproduce
the existing labels_chunk files exactly (determinism check).

  cd <repo> && dp_venv/bin/python eval/warp_label/cpu_chaos_baseline.py <keys> [eps_m] [procs]
     keys: all | sub:<n per layout> | file      -> results/program_b/pnp_v1/labels_chunk_cpu_<eps tag>/ (same keys as label files
     plus moved (K, N, objects) bool)"""
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402

EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6


def out_dir():
    import pnp_wm as W
    return W.V1 / ("labels_chunk_cpu_%s" % ("exact" if EPS == 0 else "%gum" % (EPS * 1e6)))


def job(key):
    import lookahead_check as la
    import pnp_chunk as C
    import pnp_task as P
    import pnp_undo as U
    import pnp_wm as W
    import uncertainty_monitor_dev as um
    assert not C.WIDE
    e, config, k = key; out = out_dir() / C.label_file(key).name
    if out.exists():
        return "exists"
    sim = W.cpu_sim(config)
    if not hasattr(sim, "_orig_execute"):
        sim._orig_execute = sim.execute

        def ex(a, trace=None, sim=sim):
            a = np.asarray(a, np.float32); b = a.astype(np.float64)
            if EPS > 0:
                b[:3] += sim._prng.normal(0, EPS, 3)
            r = sim._orig_execute(b.astype(np.float32), trace)
            sim.target = a[:3].astype(float)
            return r
        sim.execute = ex
    sim._prng = np.random.default_rng([777, P.CONFIGS.index(config), e, k])
    S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([C.SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32)
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-C.SHIFT, C.SHIFT, (C.K_SHIFT, 3))]).astype(np.float32)
    chunks = [C.shifted(plan[1:9], x) for x in d]; snippets = np.load(um.BENCH)["snippets"]; start = plan[0]
    restore = lambda: W.restore_rec(sim, S, i)                      # noqa: E731
    moved = np.zeros((len(chunks), U.N, len(sim.bodies)), bool)     # pnp_chunk.undo_counts with the per-copy result kept
    for n in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        restore(); W.perception_shift(sim, np.random.default_rng(seed))
        for _ in range(2 * len(chunks[0]) + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph = P.poses(sim)
        for kk, ch in enumerate(chunks):
            restore(); W.perception_shift(sim, np.random.default_rng(seed))
            moved[kk, n] = U.obj_dist(C.do_undo(sim, start, ch, nz), ph) > U.TOL
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, d=d, c=moved.sum(1).astype(int), g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]), moved=moved)
    tmp.replace(out)
    return "ok"


if __name__ == "__main__":
    import multiprocessing as mp
    keys = KY.parse(sys.argv[1]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    out_dir().mkdir(parents=True, exist_ok=True); t0 = time.time(); done = 0
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap_unordered(job, keys, chunksize=1):
            done += 1
            if done % 5 == 0 or done == len(keys):
                print(f"{done}/{len(keys)} wall_s {time.time() - t0:.0f}", flush=True)
    print("DONE", len(keys), "states, eps", EPS, "procs", procs, "wall_s", round(time.time() - t0, 1), "->", out_dir(), flush=True)
