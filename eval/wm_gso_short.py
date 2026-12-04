"""Near-miss bundles in SHORT-object scenes, for the world-model learner (pnp_protocol state_filter_v2.wm_gso.wm_learner; user
2026-12-01 approved the design incl. "add scenes with short and thin objects"). Why: v3 misses falls of short objects even on its own
training windows (recall 0.08 below 4 cm tall, 0.38 at 4-5 cm vs 0.71 at 7-10 cm), and in its training bundles short objects rarely
fall (site_specialisation.k03_diagnosis). One change vs wm_gso.bundles: the per-object height cap H_MAX 0.12 -> 0.06 m (each object
is scaled to fit both the footprint draw and this height), so every object is at most 6 cm tall. Training GSO objects only, the
generator, agent, variants, keep rule and noise are wm_gso's, unchanged.
  bundles <windows> <procs> <seed> <out.npz>
batch 2 (2026-12-01 20:50, first batch landed mostly at 6 cm tall, the cap binding): H_RANGE=0.04,0.05 -> objects 4-5 cm tall
usage: PNP_NOBJ=8 python3 eval/wm_gso_short.py bundles 100000 10 5 results/program_b/wm_gso/learner/bundles_short100k.npz"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_gso as G  # noqa: E402

H_MAX_SHORT = 0.06


H_RANGE = tuple(float(v) for v in os.environ["H_RANGE"].split(",")) if os.environ.get("H_RANGE") else None   # batch 2: per-scene cap


def job(args):
    G.H_MAX = H_MAX_SHORT                                  # set inside each spawned worker (module constant read by sample_scene)
    if H_RANGE:                                            # batch 2 (k03 class): cap drawn per scene in H_RANGE (m), e.g. 0.04,0.05
        orig = G.sample_scene

        def sample(rng, split="train"):
            G.H_MAX = float(rng.uniform(*H_RANGE)); return orig(rng, split)
        G.sample_scene = sample
    return G.bundle_job(args)


def bundles(total, procs, seed, out):
    import multiprocessing as mp
    t0 = time.time(); per = -(-total // procs // G.K) * G.K; Path(out).parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(job, [(w, per, "train", seed) for w in range(procs)])
    D = {k: np.concatenate([r_[k] for r_ in res]) for k in ("X", "U", "S", "M")}; M = D["M"]
    np.savez(out, X=D["X"], U=D["U"], S=D["S"], scene=M[:, 0], bundle=M[:, 1], variant=M[:, 2], fail=M[:, 3], mixed=M[:, 4], worker=M[:, 5])
    st = {k: sum(r_["stats"][k] for r_ in res) for k in res[0]["stats"]}
    st.update(windows=int(len(M)), fail_share=round(float(M[:, 3].mean()), 4), mixed_window_share=round(float(M[:, 4].mean()), 4),
              mixed_bundle_share=round(st["mixed"] / max(st["bundles"], 1), 4), h_max=H_RANGE or H_MAX_SHORT,
              half_height_median=round(float(np.median(D["S"][..., 2][D["S"][..., 12] > 0.5])), 4), wall_s=round(time.time() - t0, 1))
    Path(str(out).replace(".npz", ".json")).write_text(json.dumps(st, indent=1)); print(json.dumps(st), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "bundles":
        bundles(int(a[1]), int(a[2]), int(a[3]), a[4])
