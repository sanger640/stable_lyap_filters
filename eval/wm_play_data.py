"""World-model training data for the WM-imagination test (pnp_protocol state_filter_v2 wm_imagination, user 2026-11-24).
Re-runs C10g's own generic play v2 episodes (eval/generic_play.py episode(): same layouts c000-c009, same seeds 110000-110199, same
noise draws, stop at the first failure, then 20 hold commands) and records the state (pnp_sdata.state, PNP_NOBJ=8) before the first
command and after every 0.1 s command, with the command actually sent (noise included). No task policy, no demonstrations, no labels.
  -> results/program_b/wm_play/<layout>.npz: s (n_steps_total + n_eps, DIM), a (n_steps_total, 4), ep_start (n_eps + 1) offsets into a,
     seed (n_eps,); episode e has commands a[ep_start[e]:ep_start[e+1]] and states s[ep_start[e] + e : ep_start[e+1] + e + 1]
usage: PNP_NOBJ=8 PNP_VARY=1 GP_STOP_AT_FAIL=1 PNP_LAYOUTS=@layouts_clutter:10 python eval/wm_play_data.py record <seed0> <n> [procs]"""
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results/program_b/wm_play"


def job(args):
    import generic_play as G
    import pnp_sdata as SD
    config, seed = args
    sim = P.PnpSim(config); S, A = [], []; ex0 = type(sim).execute

    def ex(a, _s=sim):
        if not S:
            S.append(SD.state(_s))
        r = ex0(_s, a); A.append(np.asarray(a, np.float32)[:4].copy()); S.append(SD.state(_s)); return r
    sim.execute = ex
    try:
        res = G.episode(sim, seed, float(os.environ.get("PNP_NOISE", 1.0)), [])
    finally:
        del sim.execute
    sim.renderer.close(); sim.segment_renderer.close()
    return config, seed, np.stack(S), np.stack(A), res


def record(seed0, n, procs):
    assert os.environ.get("GP_STOP_AT_FAIL") == "1" and os.environ.get("PNP_NOBJ") == "8"
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    jobs = [(c, s) for c in P.CONFIGS for s in range(seed0, seed0 + n)]; got = {}
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, (c, s, st, a, res) in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            got.setdefault(c, []).append((s, st, a, res))
            if i % 200 == 0:
                print("episodes", i, "of", len(jobs), "wall_s", round(time.time() - t0), flush=True)
    summ = {}
    for c, eps in got.items():
        eps.sort(key=lambda e: e[0]); lens = [len(e[2]) for e in eps]
        np.savez(OUT / f"{c}.npz", s=np.concatenate([e[1] for e in eps]), a=np.concatenate([e[2] for e in eps]),
                 ep_start=np.r_[0, np.cumsum(lens)], seed=np.array([e[0] for e in eps]))
        summ[c] = {"episodes": len(eps), "commands": int(sum(lens)), "failed": int(sum(bool(e[3]["fail"]) for e in eps))}
    summ["wall_s"] = round(time.time() - t0, 1); (OUT / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    record(int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else os.cpu_count())
