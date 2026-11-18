"""More tasks in the same scenes, for the filter's task-transfer test (user 2026-11-18, RSS plan experiment 2). PNP_TASK selects the
scripted task policy (same interface as pnp_task.Expert: plan / state / clone / executed / phase, so imagination can run it):
  place  the default pick-and-place among the neighbours (pnp_task.Expert)
  stack  pick the object and put it on top of the neighbour with the largest top (centred), release, retreat
  push   no grasp: fingers closed, push the object along the straight line to a spot in front of the slot opening (the task's target
         spot moved toward the robot by the object's half length + 3 cm; re-planned every chunk from perception), until it is within
         15 mm, then lift away (user 2026-11-18: not into the slot, which knocks the neighbours over even when done carefully)
Failures are scored exactly as for place (definition v2). Success: stack = released, upright, centre within 15 mm of the neighbour's
centre in xy and resting on it; push = within PLACE_TOL of the push spot, upright, not held.
Fair-test rule (user 2026-11-18, pre-registered): a (task, layout) pair is tested only if the policy ALONE succeeds >= 70% on 50 gate
episodes (seeds 900000+, never test seeds); all pairs are also reported.
usage: PNP_TASK=stack|push <the usual pnp_ibe env> python eval/pnp_tasks.py run|compare ...   (patches pnp_ibe, then runs as it)"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_ibe as I  # noqa: E402

P = I.P
TASK = os.environ.get("PNP_TASK", "place")
_ORIG_OUTCOME = P.outcome


def stack_target(config):
    """index (1-based body slot) of the neighbour with the largest top"""
    return 1 + int(np.argmax([n["half"][0] * n["half"][1] for n in P.nbs(config)]))


def push_shift(config):
    return np.array([P.CFG[config]["half"][0] + 0.03, 0.0])


class StackExpert(P.Expert):
    def waypoints(self, sim, p):
        site = sim.data.site_xpos[sim.site]; k = stack_target(sim.config); nz = P.nbs(sim.config)[k - 1]["half"][2]
        g = np.r_[p[0], self.zg]
        pl = np.r_[site[:2] + p[k] - p[0], self.zg + 2 * nz + P.DROP]              # the object's bottom on the neighbour's top
        if self.hold_at is None and self.i >= 6:
            self.hold_at = np.r_[sim.target[:2], self.zg + 2 * nz + P.DROP]
        rel = self.hold_at if self.hold_at is not None else pl
        return [("approach", g - P.BACK * P.AXIS, -1, P.STEP_M), ("approach", g, -1, P.STEP_M), ("grasp", None, 1, 0),
                ("lift", g + [0, 0, P.LIFT + 2 * nz], 1, P.STEP_M), ("carry", pl + [-P.LOW_BACK, 0, P.LOW_UP], 1, P.STEP_M),
                ("lower", pl, 1, P.STEP_LOW), ("release", None, -1, 0), ("retreat", rel - 0.07 * P.AXIS, -1, P.STEP_M)]


class PushExpert(P.Expert):
    def waypoints(self, sim, p):
        Tp = (p[1:] - self.off).mean(0) + self.offset - push_shift(sim.config); d = Tp - p[0]; dist = np.linalg.norm(d); d = d / max(dist, 1e-6)
        hx, hy, hz = self.c["half"]; ext = abs(d[0]) * hx + abs(d[1]) * hy; z = P.TABLE_Z + min(hz, 0.02)
        site = sim.data.site_xpos[sim.site]
        if self.hold_at is None and self.i >= 3 and dist < 0.015:
            self.hold_at = site.copy()                                                   # pushed far enough: stop here
        if self.hold_at is not None:
            return [("push", self.hold_at, 1, P.STEP_LOW)] * 3 + [("retreat", self.hold_at + [0, 0, 0.08], 1, P.STEP_M)]
        pre = np.r_[p[0] - d * (ext + 0.03), z]; end = np.r_[Tp - d * (ext + 0.008), z]
        return [("approach", pre + [0, 0, 0.06], 1, P.STEP_M), ("approach", pre, 1, P.STEP_M), ("push", end, 1, P.STEP_LOW),
                ("push", end, 1, P.STEP_LOW), ("retreat", end + [0, 0, 0.08], 1, P.STEP_M)]


    def plan(self, sim):
        """push again (up to 3 attempts) when a push sequence ended but the object is still more than 15 mm from the target"""
        if self.i >= 5 and self.hold_at is None and getattr(self, "attempts", 0) < 2:
            p = self.perceive(sim); Tp = (p[1:] - self.off).mean(0) + self.offset - push_shift(sim.config)
            if np.linalg.norm(Tp - p[0]) >= 0.015:
                self.i, self.wait = 0, 0; self.attempts = getattr(self, "attempts", 0) + 1
        return super().plan(sim)


def outcome(sim):
    out = _ORIG_OUTCOME(sim)
    if TASK == "stack":
        nb = sim.bodies[stack_target(sim.config)]; po, pn = sim.data.xpos[sim.obj], sim.data.xpos[nb]; t = P.tilts(sim)
        on = float(np.linalg.norm(po[:2] - pn[:2])) < 0.015 and po[2] > pn[2]
        out["success"] = bool(out["released"] and t[0] < P.UPRIGHT_DEG and on); out["obj_dist_mm"] = round(1000 * float(np.linalg.norm(po[:2] - pn[:2])), 1)
    elif TASK == "push":
        t = P.tilts(sim); dist = float(np.linalg.norm(sim.data.xpos[sim.obj][:2] - (sim.T[:2] - push_shift(sim.config))))
        out["success"] = bool(t[0] < P.UPRIGHT_DEG and dist < P.PLACE_TOL and not P.held(sim)); out["obj_dist_mm"] = round(1000 * dist, 1)
    return out


if TASK != "place":
    P.Expert = {"stack": StackExpert, "push": PushExpert}[TASK]; P.outcome = outcome
    I.V2.TAG = I.V2.TAG + "_" + TASK; I.J.TAG = I.V2.TAG

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: I.J.C1.compare(*a)}[sys.argv[1]]()
