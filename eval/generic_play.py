"""Generic play (user 2026-11-17): task-free "move things around" data for the critic's training start states, instead of the task
policy's play. No task goal: each episode is a sequence of random primitives on whatever is on the table, with the task's execution
noise and perception error:
  place  (60%): pick the object (from wherever it is) and put it down at a random goal: beside a random neighbour (random side,
                gap 0-30 mm; 50% of places), near the far table edge (20%), or a free random spot (30%)
  push   (25%): sweep the hand into a random neighbour from a random side, up to 20 mm past its face, at a random height
  hover  (15%): three random waypoints 3-12 cm above / around a random object
Uses the scripted expert's waypoint machine only as a motion primitive (approach / grasp / lift / carry / lower / release / retreat);
the goals are random. Episodes have the task's length (22 chunks of 0.8 s). Recorded like pnp_wm play episodes (tag playg).
usage: PNP_VARY=1 PNP_LAYOUTS=... python eval/generic_play.py record <tag> <seed0> <n>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

P_PLACE, P_PUSH = 0.60, 0.25
STOP_AT_FAIL = os.environ.get("GP_STOP_AT_FAIL") == "1"   # v2 (user 2026-11-18): end the episode at its first failure (definition v2), so
                                                          # start states come from intact scenes; the decision that led to it is kept
TABLE_X, TABLE_Y = (0.40, 0.66), (-0.14, 0.14)          # where random goals are drawn (reachable part of the table)


class PlayAgent(P.Expert):
    def __init__(self, sim, ep_seed):
        super().__init__(sim, ep_seed)
        self.prng = np.random.default_rng([20261118, P.CONFIGS.index(sim.config), int(ep_seed)])
        self.sim_ = sim; self.kind, self.fixed, self.goal, self.n_prim = None, None, None, 0
        self._new(self.perceive(sim))

    def _half(self, k):
        return np.array(self.c["half"][:2] if k == 0 else P.nbs(self.sim_.config)[k - 1]["half"][:2])

    def _new(self, p):
        """start a new primitive from the current perceived positions p (objects, xy)"""
        r = self.prng; self.i, self.wait, self.hold_at, self.n_prim = 0, 0, None, self.n_prim + 1
        nn = len(self.c["nb"]); obj_on = self.sim_.data.xpos[self.sim_.obj][2] > P.TABLE_Z - 0.02
        u = r.random(); self.kind = "place" if (u < P_PLACE and obj_on) else ("push" if u < P_PLACE + P_PUSH and nn else "hover")
        site = self.sim_.data.site_xpos[self.sim_.site].copy(); grip = -1.0 if self.sim_.gripper > 1.0 else 1.0
        if self.kind == "place":
            v = r.random(); ho = self._half(0)
            if v < 0.5 and nn:
                j = int(r.integers(1, nn + 1)); ax = int(r.integers(2)); sg = r.choice([-1.0, 1.0])
                dvec = np.zeros(2); dvec[ax] = sg; self.goal = ("nb", j, dvec, ho[ax] + self._half(j)[ax] + r.uniform(0.0, 0.03))
            elif v < 0.7:
                self.goal = ("abs", P.shift(self.sim_.config) + [P.EDGE_X - ho[0] - r.uniform(-0.005, 0.025), r.uniform(-0.1, 0.1)])
            else:
                self.goal = ("abs", P.shift(self.sim_.config) + [r.uniform(*TABLE_X), r.uniform(*TABLE_Y)])
            self.fixed = None
        elif self.kind == "push":
            j = int(r.integers(1, nn + 1)); ang = r.uniform(0, 2 * np.pi); dvec = np.array([np.cos(ang), np.sin(ang)])
            hj = np.abs(dvec) @ self._half(j); nz = P.nbs(self.sim_.config)[j - 1]["half"][2]; z = P.TABLE_Z + r.uniform(0.01, min(2 * nz, 0.06))
            start = np.r_[p[j] - dvec * (hj + 0.04), z]; end = np.r_[p[j] - dvec * (hj - r.uniform(0.0, 0.02)), z]
            self.fixed = [("push", start + [0, 0, 0.06], grip, P.STEP_M), ("push", start, grip, P.STEP_LOW), ("push", end, grip, P.STEP_LOW),
                          ("push", end + [0, 0, 0.08], grip, P.STEP_M)]
        else:
            j = int(r.integers(0, nn + 1)); self.fixed = []
            for _ in range(3):
                self.fixed.append(("hover", np.r_[p[j] + r.uniform(-0.05, 0.05, 2), P.TABLE_Z + r.uniform(0.03, 0.12)], grip, P.STEP_M))

    def waypoints(self, sim, p):
        if self.fixed is not None:
            return self.fixed
        g = self.goal
        Tp = p[g[1]] + g[2] * g[3] if g[0] == "nb" else g[1]
        site = sim.data.site_xpos[sim.site]; gp = np.r_[p[0], self.zg]
        pl = np.r_[site[:2] + Tp - p[0], self.zg + P.DROP]
        if self.hold_at is None and self.i >= 6:
            self.hold_at = np.r_[sim.target[:2], self.zg + P.DROP]
        rel = self.hold_at if self.hold_at is not None else pl
        return [("approach", gp - P.BACK * P.AXIS, -1, P.STEP_M), ("approach", gp, -1, P.STEP_M), ("grasp", None, 1, 0),
                ("lift", gp + [0, 0, P.LIFT], 1, P.STEP_M), ("carry", pl + [-P.LOW_BACK, 0, P.LOW_UP], 1, P.STEP_M),
                ("lower", pl, 1, P.STEP_LOW), ("release", None, -1, 0), ("retreat", rel - 0.07 * P.AXIS, -1, P.STEP_M)]

    def plan(self, sim):
        p = self.perceive(sim)
        if self.i >= len(self.waypoints(sim, p)):          # primitive finished: the next one
            self._new(p)
        return super().plan(sim)


def episode(sim, seed, noise, record):
    import uncertainty_monitor_dev as um
    sim.reset(seed); ag = PlayAgent(sim, seed)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261118, 17, P.CONFIGS.index(sim.config), int(seed)])
    for c in range(P.MAX_CHUNKS):
        st = ag.state(); plan = ag.plan(sim); chunk = plan[:8].copy()
        record.append({"k": c, "snap": sim.snapshot(), "plan": plan.copy(), "phase": f"{ag.kind}:{ag.phase}", "fail0": P.failure(sim)[0], "ex": st, "expert": ag})
        nz = snippets[rng.integers(len(snippets))] * noise
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if STOP_AT_FAIL and (P.failure(sim)[0] or P.tilts(sim)[0] >= P.TOPPLE_DEG):
            break
    for _ in range(20):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": sim.config, "primitives": ag.n_prim, "decisions": len(record), **P.outcome(sim)}


def record_job(args):
    config, seed, tag = args
    import pnp_wm as W
    out = W.run_file(tag, seed, config)
    if out.exists():
        return seed, "exists"
    sim = P.PnpSim(config); rec = []
    try:
        res = episode(sim, seed, W.NOISE, rec); nan3 = np.full(3, np.nan)
        S = {"state": [r["snap"][0] for r in rec], "target": [r["snap"][1] for r in rec], "gripper": [r["snap"][2] for r in rec],
             "orientation": [r["snap"][3] for r in rec], "T": [r["snap"][4] for r in rec],
             "plan16": [np.vstack([np.r_[r["snap"][1], -1.0 if r["snap"][2] > 1.0 else 1.0][None], r["plan"][:15]]).astype(np.float32) for r in rec],
             "chunk_index": [r["k"] for r in rec], "phase": [r["phase"] for r in rec], "fail0": [r["fail0"] for r in rec],
             "ex_i": [r["ex"][0] for r in rec], "ex_wait": [r["ex"][1] for r in rec], "ex_hold": [nan3 if r["ex"][2] is None else r["ex"][2] for r in rec]}
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.array(v) for k, v in S.items()}, offset=np.zeros(2), outcome=json.dumps(res)); tmp.replace(out)
        return seed, res
    finally:
        sim.close()


def record(tag, seed0, n):
    import multiprocessing as mp
    t0 = time.time(); jobs = [(c, s, tag) for s in range(seed0, seed0 + n) for c in P.CONFIGS]
    with mp.get_context("spawn").Pool(24) as pool:
        rows = [r for _, r in pool.imap_unordered(record_job, jobs, chunksize=1) if isinstance(r, dict)]
    for c in P.CONFIGS:
        rc = [r for r in rows if r["config"] == c]
        if rc:
            print("recorded", tag, c, "episodes", len(rc), "failure share", round(float(np.mean([r["fail"] or r["obj_tilt"] >= P.TOPPLE_DEG for r in rc])), 3),
                  "primitives mean", round(float(np.mean([r["primitives"] for r in rc])), 2), "decisions", int(sum(r["decisions"] for r in rc)), flush=True)
    print("record", tag, n, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"record": lambda: record(a[1], int(a[2]), int(a[3]))}[a[0]]()
