"""Demonstrations for a learned task policy (user 2026-11-20, RSS plan experiment 2: a learned BC policy the filter must protect zero-shot).
The scripted pick-and-place expert (pnp_task.Expert) runs exactly as in deployment (1x execution noise snippets, its own perception
noise, re-plan every 0.8 s chunk). Every chunk stores everything a policy input could be built from, so the input choice stays open:
  S      privileged state (sdata.state, PNP_NOBJ objects)
  perc   the expert's perceived xy of each body used for this plan (padded with nan)
  site   hand site position;  plan  the expert's 16 commands (xyz target + gripper), the first 8 executed
  phase  index into PHASES (the expert's phase after planning), ep / config / chunk, and the episode's outcome
Seeds 500000+ (never test or gate seeds).
usage: PNP_NOBJ=8 PNP_LAYOUTS=A,B,C,D,E,t0,t1,t2,t3,t4 python eval/bc_collect.py <out.npz> <seed0> <n per layout> [procs]"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
PHASES = ["approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done"]


def job(args):
    import pnp_sdata as SD
    import pnp_task as P
    import pnp_wm as W
    import uncertainty_monitor_dev as um
    config, seed = args
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed)
    seen = {}
    perceive = ex.perceive

    def spy(s):
        p = perceive(s); seen["p"] = p.copy(); return p
    ex.perceive = spy
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)])
    rows = {k: [] for k in ("S", "perc", "site", "plan", "phase", "chunk")}
    for c in range(P.MAX_CHUNKS):
        S = SD.state(sim); site = sim.data.site_xpos[sim.site].astype(np.float32).copy()
        plan = ex.plan(sim); chunk = plan[:8].copy()
        pc = np.full((SD.NOBJ, 2), np.nan, np.float32); pc[:len(seen["p"])] = seen["p"]
        for k, v in (("S", S), ("perc", pc), ("site", site), ("plan", plan), ("phase", PHASES.index(ex.phase)), ("chunk", c)):
            rows[k].append(v)
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if ex.phase == "done":
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim))
    out = P.outcome(sim)
    return config, int(seed), {k: np.array(v) for k, v in rows.items()}, bool(out["fail"]), bool(out["success"])


def main():
    import pnp_task as P
    import pnp_wm as W
    out, seed0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); procs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    jobs = [(c, seed0 + i) for c in P.CONFIGS for i in range(n)]
    res = W.pool_map(job, jobs, procs)
    cat = {k: np.concatenate([r[2][k] for r in res]) for k in res[0][2]}
    lens = [len(r[2]["chunk"]) for r in res]
    cat["ep"] = np.repeat([r[1] for r in res], lens); cat["config"] = np.repeat([P.ALL_CONFIGS.index(r[0]) for r in res], lens)
    cat["ep_fail"] = np.repeat([r[3] for r in res], lens); cat["ep_success"] = np.repeat([r[4] for r in res], lens)
    np.savez_compressed(out, configs=np.array(P.ALL_CONFIGS), phases=np.array(PHASES), **cat)
    print(f"{len(res)} episodes, {len(cat['chunk'])} chunks, fail {sum(r[3] for r in res)}, success {sum(r[4] for r in res)} -> {out}", flush=True)


if __name__ == "__main__":
    main()
