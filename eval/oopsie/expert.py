"""Scripted expert for OopsieVerse shelve_item (privileged object poses).

Top-down grasp of the cereal box 3 cm off-centre (towards the robot), lift, carry, and nose the box (thin axis along y, as it starts)
into the widest free gap of the neighbour row from the robot side, so the fingers stay in front of the row. No rotation is commanded.

Run (cwd = the oopsieverse repo):
  PYTHONNOUSERSITE=1 MUJOCO_GL=egl ../venv/bin/python /home/corey/wksp/stable_lyap_filters/eval/oopsie/expert.py --seeds 30 --workers 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NEIGH, eef, make_env, obj_pos  # noqa: E402

OUT = "/home/corey/wksp/oopsieverse/shelve"
MAX_STEPS = 400
MAT_HALF = (0.10, 0.25)      # success region half-extents around the mat centre (task file)
GRASP_DX = 0.04              # grasp point offset from the box centre along world +x (towards the robot)
GRASP_DEPTH = 0.035          # eef site below the box top
X_MARGIN = 0.004             # box's robot-side end this far inside the mat's +x edge (off the mat it tips over the 9 mm step)
POS_SCALE = 0.05             # metres per unit action (OSC output_max)
OBJECTS = ("cereal",) + NEIGH
KP = 25.0                    # action per metre of position error
KR = 2.0                     # action per radian of orientation error
R_DES = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])   # eef site axes in the world: fingers along y, pointing down


def seed_reset(env, seed):
    """Deterministic reset: RoboCasa samples placements from env.rng; robosuite init noise uses np.random."""
    env.rng = np.random.default_rng(seed)
    np.random.seed(seed)
    return env.reset()


def obj_verts(env, name):
    """World-frame collision vertices of an object (mesh vertices or box corners)."""
    import mujoco
    m, d = env.sim.model, env.sim.data
    b, out = env.obj_body_id[name], []
    for g in range(m.ngeom):
        bb = m.geom_bodyid[g]
        while bb != 0 and bb != b:
            bb = m.body_parentid[bb]
        if bb != b or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        else:
            v = np.array([[a, c, e] for a in (-1, 1) for c in (-1, 1) for e in (-1, 1)]) * m.geom_size[g]
        out.append(v @ R.T + p)
    return np.concatenate(out)


def health_by_object(env, health):
    out = {}
    for name, h in zip(env.health_list_link_names, np.asarray(health, dtype=float)):
        o = name.split("@", 1)[0]
        out[o] = min(out.get(o, 100.0), float(h))
    return out


def free_gaps(env):
    """Free y-intervals on the mat between neighbours (and the mat's success-region ends), widest first."""
    mat = env._get_mat_pos()
    lo, hi = mat[1] - MAT_HALF[1], mat[1] + MAT_HALF[1]
    spans = sorted((v[:, 1].min(), v[:, 1].max(), n) for n, v in ((n, obj_verts(env, n)) for n in NEIGH))
    gaps, cur = [], lo
    for a, b, _ in spans:
        if a > cur:
            gaps.append((cur, min(a, hi)))
        cur = max(cur, b)
    if cur < hi:
        gaps.append((cur, hi))
    # end gaps are bounded by the success region, where the box centre (not its face) must stay inside: only count interior ones
    inner = [g for g in gaps if g[0] > lo + 1e-6 and g[1] < hi - 1e-6]
    return sorted(inner or gaps, key=lambda g: g[0] - g[1])


class Expert:
    """Call act(env) once per control step after a reset; returns the clean 7-dim action."""

    def __init__(self, env):
        self.mat = np.array(env._get_mat_pos())
        v = obj_verts(env, "cereal")
        c = obj_pos(env, "cereal")
        self.box_top = v[:, 2].max()
        self.rest_dz = c[2] - v[:, 2].min()                       # centre height above the support when upright
        g = free_gaps(env)[0]
        self.gap = g
        self.place = np.array([self.mat[0] + MAT_HALF[0] - X_MARGIN - 0.5 * (v[:, 0].max() - v[:, 0].min()), 0.5 * (g[0] + g[1]), self.mat[2] + 0.004 + self.rest_dz])
        self.grasp = np.array([c[0] + GRASP_DX, c[1], self.box_top - GRASP_DEPTH])
        self.retreat = np.array([self.mat[0] + 0.36, self.mat[1] + 0.10, self.mat[2] + 0.36])
        self.phase, self.t_phase = 0, 0
        self.names = ["above", "descend", "close", "lift", "carry", "advance", "lower", "open", "rise", "retreat"]

    def _go(self, err, amax, tol):
        """P-step towards a world-frame position error (m); returns (action xyz in the base frame, reached).
        The OSC tracks a delta target with lag (about 1 cm per step at |a| = 1), so the action is a velocity-like command."""
        d = np.linalg.norm(err)
        a = KP * err
        n = np.linalg.norm(a)
        if n > amax:
            a = a * amax / n
        return np.array([-a[0], -a[1], a[2]]), d < tol               # base frame = world rotated 180 deg about z

    def _rot(self, env):
        """Small rotation action holding the gripper vertical with the fingers along world y (base frame axis-angle)."""
        R = np.array(env.sim.data.site_xmat[env.robots[0].eef_site_id["right"]]).reshape(3, 3)
        E = R_DES @ R.T
        w = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])    # ~ axis * sin(angle), world frame
        a = np.clip(KR * w, -0.3, 0.3)
        return np.array([-a[0], -a[1], a[2]])

    def act(self, env):
        e, c = eef(env), obj_pos(env, "cereal")
        a, grip, done = np.zeros(3), -1.0, False
        p = self.names[self.phase]
        if p == "above":
            err = self.grasp + [0, 0, 0.06] - e
            a, done = self._go(err * [1, 1, 4.0], 1.0, 0.0)                 # gain height first: the straight line clips the box top
            done = np.linalg.norm(err) < 0.006
        elif p == "descend":
            a, done = self._go(self.grasp - e, 0.6, 0.004)
        elif p == "close":
            grip, done = 1.0, self.t_phase >= 12
        elif p == "lift":
            grip = 1.0
            a, done = self._go(np.array([0, 0, self.place[2] + 0.05 - c[2]]), 0.6, 0.008)
        elif p == "carry":
            grip = 1.0
            a, done = self._go(self.place + [0.11, 0, 0.012] - c, 1.0, 0.005)
        elif p == "advance":
            grip = 1.0
            a, done = self._go(self.place + [0.0, 0, 0.012] - c, 0.5, 0.004)
        elif p == "lower":
            grip = 1.0
            a, done = self._go(self.place + [0, 0, 0.001] - c, 0.3, 0.003)
            done = done or self.t_phase >= 30
        elif p == "open":
            done = self.t_phase >= 10
        elif p == "rise":
            a, done = self._go(np.array([0, 0, self.grasp[2] + 0.10 - e[2]]), 0.8, 0.015)
        elif p == "retreat":
            a, _ = self._go(self.retreat - e, 1.0, 0.01)
        self.t_phase += 1
        if done or (self.t_phase > 150 and p != "retreat"):
            self.phase, self.t_phase = min(self.phase + 1, len(self.names) - 1), 0
        return np.concatenate([np.clip(a, -1, 1), self._rot(env), [grip]])


def run_episode(env, seed, noise=0.0, rng=None, on_step=None, verbose=False):
    """One expert episode. noise: std of Gaussian noise added to the executed translation action (DART); the clean action is reported."""
    obs, info = seed_reset(env, seed)
    ex = Expert(env)
    rng = rng or np.random.default_rng(seed + 100003)
    h0 = health_by_object(env, obs["health"])
    ok_run, succ, t = 0, False, 0
    for t in range(MAX_STEPS):
        a = ex.act(env)
        a_exec = a.copy()
        if noise > 0:
            a_exec[:3] = np.clip(a[:3] + rng.normal(0, noise, 3), -1, 1)
        if on_step is not None:
            on_step(obs, a)
        obs, _, _, info = env.step(a_exec)
        if verbose and t % 5 == 0:
            print("  box up-axis", np.array(env.sim.data.body_xmat[env.obj_body_id["cereal"]]).reshape(3, 3)[:, 2].round(3), end=" ")
            print(t, ex.names[ex.phase], "eef", eef(env).round(3), "cer", obj_pos(env, "cereal").round(3), "grip", obs["robot0_gripper_qpos"].round(3),
                  "tilt", np.round(np.degrees(np.arccos(np.clip((np.trace(R_DES @ np.array(env.sim.data.site_xmat[env.robots[0].eef_site_id["right"]]).reshape(3, 3).T) - 1) / 2, -1, 1))), 1),
                  "a", a.round(2), flush=True)
        succ = bool(info["task_success"])
        ok_run = ok_run + 1 if succ else 0
        if ok_run >= 5:
            break
    h = health_by_object(env, obs["health"])
    return dict(seed=int(seed), success=succ, steps=t + 1, health=h, health0=h0, min_neighbour_health=min(h[n] for n in NEIGH),
                gap_width=float(ex.gap[1] - ex.gap[0]), place=ex.place.round(4).tolist(), cereal_final=obj_pos(env, "cereal").round(4).tolist(),
                phase=ex.names[ex.phase])


def _worker(args):
    seeds, noise = args
    env = make_env(cameras=("shelve_item_left",), size=64)
    out = []
    for s in seeds:
        r = run_episode(env, s, noise=noise)
        print(json.dumps(r), flush=True)
        out.append(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUT, "expert_eval.json"))
    a = ap.parse_args()
    t0 = time.time()
    seeds = list(range(a.start, a.start + a.seeds))
    if a.verbose:
        env = make_env(cameras=("shelve_item_left",), size=64)
        rows = [run_episode(env, s, noise=a.noise, verbose=True) for s in seeds]
        print(rows)
    else:
        import multiprocessing as mp
        w = min(a.workers, 4)
        with mp.get_context("spawn").Pool(w) as pool:
            rows = sum(pool.map(_worker, [(seeds[i::w], a.noise) for i in range(w)]), [])
    rows.sort(key=lambda r: r["seed"])
    n = len(rows)
    clean = [r["success"] and all(r["health"][o] >= 100.0 for o in NEIGH) for r in rows]
    tot = dict(n=n, noise=a.noise, success=sum(r["success"] for r in rows) / n, clean_success=sum(clean) / n,
               neighbour_below_100=sum(r["min_neighbour_health"] < 100 for r in rows) / n, neighbour_below_95=sum(r["min_neighbour_health"] < 95 for r in rows) / n,
               cereal_below_100=sum(r["health"]["cereal"] < 100 for r in rows) / n, mean_steps=float(np.mean([r["steps"] for r in rows])),
               max_steps=int(max(r["steps"] for r in rows)), wall_s=time.time() - t0)
    print(json.dumps(tot, indent=1))
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(totals=tot, episodes=rows), open(a.out, "w"), indent=1)
