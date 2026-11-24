"""Adapter observability test (user 2026-11-23: "do 3"; offline, before building any adapter). Can the imagination's wrong physics be identified
from what the robot has just seen? If a small grid of candidate parameters, replayed over the last 0.5 s, cannot pick the true one, a learned
adapter cannot either.
  truth worlds   the real simulator with friction x {0.5, 2} or mass x {0.5, 2} (as eval/pnp_rss.py's imagination arms: friction of every geom,
                 mass + inertia of the picked object and the neighbours), plus nominal
  episodes       the scripted policy alone (pnp_task.run_episode's loop and execution noise) on A-E, 4 seeds each, in every truth world;
                 every executed 0.1 s command and the state before it are kept
  windows        every 5 commands (0.5 s): restore the true start state into a scratch simulator with each of 9 candidates
                 (friction x {0.5, 1, 2} x mass x {0.5, 1, 2}), replay the same 5 commands, compare the objects' positions with the observed
                 end positions plus perception noise (pnp_task.PERC_SIGMA per axis, one draw per window)
  score          error = mean over objects of the 3-D position error (mm); identified = the candidate with the smallest error is the truth
usage: python eval/adapter_obs.py run [procs]  -> results/pnp/adapter_obs.jsonl;  python eval/adapter_obs.py summary"""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path("results/pnp/adapter_obs.jsonl")
TRUTHS = [(1.0, 1.0), (0.5, 1.0), (2.0, 1.0), (1.0, 0.5), (1.0, 2.0)]
CANDS = list(itertools.product((0.5, 1.0, 2.0), (0.5, 1.0, 2.0)))
WIN, SEEDS, LAYOUTS = 5, range(150000, 150004), "ABCDE"


def perturb(sim, fric, mass):
    m = sim.model
    m.geom_friction[:, 0] *= fric
    for b in sim.bodies:
        m.body_mass[b] *= mass; m.body_inertia[b] *= mass


def positions(sim):
    import pnp_task as P
    return np.array([sim.data.qpos[P.adr(sim, b):P.adr(sim, b) + 3] for b in sim.bodies])


def job(args):
    import pnp_task as P
    import uncertainty_monitor_dev as um
    config, seed, (tf, tm) = args
    sim = P.PnpSim(config); sim.renderer.close(); sim.segment_renderer.close(); perturb(sim, tf, tm)
    scr = {}
    for c in CANDS:
        s = P.PnpSim(config); s.renderer.close(); s.segment_renderer.close(); perturb(s, *c); scr[c] = s
    sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); obs_rng = np.random.default_rng([7, int(seed), int(tf * 10), int(tm * 10)])
    steps = []
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); phase = ex.phase; nz = snippets[rng.integers(len(snippets))]
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; steps.append((P.snapshot(sim), a, phase, float(P.tilts(sim).max()))); sim.execute(a)
        if ex.phase == "done":
            break
    steps.append((P.snapshot(sim), None, "end", float(P.tilts(sim).max())))
    out = P.outcome(sim); rows = []
    for i in range(0, len(steps) - WIN, WIN):
        P.restore(sim, steps[i + WIN][0]); obs = positions(sim) + obs_rng.normal(0, P.PERC_SIGMA, (len(sim.bodies), 3))
        P.restore(sim, steps[i][0]); p0 = positions(sim); moved = float(np.abs(obs - p0).max())
        err = {}
        for cnd, s in scr.items():
            P.restore(s, steps[i][0])
            for k in range(WIN):
                s.execute(steps[i + k][1])
            err[cnd] = float(np.linalg.norm(positions(s) - obs, axis=1).mean() * 1000)
        best = min(err, key=err.get)
        rows.append({"config": config, "seed": seed, "truth": [tf, tm], "t": round(0.1 * i, 1), "phase": steps[i][2], "obj_moved_mm": round(moved * 1000, 1),
                     "err_mm": {f"{a}_{b}": round(v, 2) for (a, b), v in err.items()}, "best": list(best), "identified": best == (tf, tm),
                     "fric_ok": best[0] == tf, "mass_ok": best[1] == tm})
    for s in scr.values():
        s.close()
    sim.close()
    return rows, {"config": config, "seed": seed, "truth": [tf, tm], **{k: out[k] for k in ("success", "fail")}}


def run(procs=16):
    import multiprocessing as mp
    jobs = [(c, s, t) for t in TRUTHS for c in LAYOUTS for s in SEEDS]
    OUT.write_text("")
    with mp.get_context("spawn").Pool(procs) as pool:
        for rows, ep in pool.imap_unordered(job, jobs):
            with OUT.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(ep, len(rows), "windows", flush=True)


def summary():
    """running estimate (what an adapter would do): sum of squared window errors since the start; identified at the end of each phase; chance 1/9"""
    import collections
    R = [json.loads(l) for l in OUT.read_text().splitlines()]; order = ["approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done"]
    eps = collections.defaultdict(list); res = {}
    for r in R:
        eps[(r["config"], r["seed"], tuple(r["truth"]))].append(r)
    for t in TRUTHS:
        acc = collections.defaultdict(list)
        for k, rs in eps.items():
            if k[2] != t:
                continue
            S = collections.Counter(); last = {}
            for r in sorted(rs, key=lambda r: r["t"]):
                for c, v in r["err_mm"].items():
                    S[c] += v * v
                f, m = map(float, min(S, key=S.get).split("_")); last[r["phase"]] = (f == t[0] and m == t[1], f == t[0], m == t[1])
            for ph, v in last.items():
                acc[ph].append(v)
        res[f"fric{t[0]}_mass{t[1]}"] = {ph: {"identified": round(float(np.mean([a[0] for a in acc[ph]])), 2), "friction_ok": round(float(np.mean([a[1] for a in acc[ph]])), 2),
                                            "mass_ok": round(float(np.mean([a[2] for a in acc[ph]])), 2), "episodes": len(acc[ph])} for ph in order if ph in acc}
        print(f"truth friction x{t[0]} mass x{t[1]}:", {ph: v["identified"] for ph, v in res[f"fric{t[0]}_mass{t[1]}"].items()})
    Path("results/pnp/adapter_obs.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 16), "summary": summary}[sys.argv[1]]()
