"""Tilt-while-carrying stress test (pnp_protocol state_filter_v2.tilt_carry_stress; user 2026-11-29: "go with +-30, mid-carry,
tilt first then combined"). Built on the wrist-rotation test (eval/pnp_yaw.py, imported unchanged): the picked object still starts
turned by psi0 ~ U(+-45 deg) and the hand still turns about the vertical to grasp it and back. NEW: while the gripper is commanded
closed, the hand also tilts about a random horizontal world axis n = (cos phi, sin phi, 0), phi ~ U(0, 180 deg), by
    theta(u) = theta0 * sin(pi * s)^2,   s = d_P / (d_P + d_T),   theta0 ~ U(-30, 30 deg)
(d_P / d_T = distance of the commanded xy to the object's spawn / to the target spot): 0 at the pick and at the slot, theta0 halfway.
Like yaw, the tilt is a fixed function of the COMMAND (xy + gripper), so the real episode, every imagined copy and every edited move
tilt the same way. Commanded orientation = R_n(theta) * Rz(yaw) * home. The tilt pivots about the controlled site (between the
fingers), so the held object's lower end swings sideways. Filter, critic and failure rule untouched (the picked object is judged at
rest after release; while carried it tilts <= 30 deg, under the 45 deg bar).
Profiles (TILT_PROFILE=mid|lift|descent; pnp_protocol tilt_carry_stress.harder): see tilt_at.
usage: [TILT_PROFILE=descent] <the usual pnp_rss env> [PNP_LAYOUTS=t0,t1,t2,t3,t4] python eval/pnp_tilt.py run <tag> <seed0> <n> [procs]
       PNP_VARY=1 MUJOCO_GL=egl python eval/pnp_tilt.py look <config> <seed> <out.png>
       PNP_VARY=1 python eval/pnp_tilt.py demo <n> <seed0>"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
if len(sys.argv) > 1 and sys.argv[1] == "run":
    os.environ["YAW_RUN"] = "1"                           # pnp_yaw imports pnp_rss; spawn workers inherit the variable
import pnp_yaw as Y  # noqa: E402
P = Y.P

TILT_MAX = 30.0
PROFILE = os.environ.get("TILT_PROFILE", "mid")          # mid (registered first) | lift ("start it during lift too") | descent ("straighten during descent"), user 2026-11-29
RAMP_Z, FADE_S = 0.03, 0.3


def tilt_at(action, T, config=None):
    """mid:  theta0 * sin(pi s)^2 (0 at pick and slot, peak halfway).
    lift: theta0 * clip((z - z_grasp) / 3 cm, 0, 1) * clip((1 - s) / 0.3, 0, 1): ramps in over the first 3 cm of the lift (the held
          object still among the neighbours), full through the carry, fades over the last 30% of the path, level at the slot.
    descent: theta0 * clip((z - z_rest) / 5 cm, 0, 1): ramps in over the first 5 cm of the lift, full through the carry (which
          ends 5 cm above the slot), straightens during the final 5 cm descent into the slot (corners sweep among the neighbours).
    z_grasp = the layout's grasp height (pnp_task Expert.zg), so both stay functions of the command."""
    E = Y.EP
    if not E or "theta0" not in E or float(action[3]) <= 0:
        return 0.0
    dT = float(np.linalg.norm(np.asarray(action[:2]) - np.asarray(T[:2]))); dP = float(np.linalg.norm(np.asarray(action[:2]) - E["pick"]))
    s = dP / max(dP + dT, 1e-9)
    if PROFILE == "descent":                                # user 2026-11-29: "straighten during descent"
        zp = P.TABLE_Z + P.CFG[config]["grasp"] + P.DROP     # site height with the object at rest (pick and place alike)
        return E["theta0"] * float(np.clip((float(action[2]) - zp) / P.LOW_UP, 0, 1))
    if PROFILE == "lift":
        zg = P.TABLE_Z + P.CFG[config]["grasp"]
        return E["theta0"] * float(np.clip((float(action[2]) - zg) / RAMP_Z, 0, 1)) * float(np.clip((1 - s) / FADE_S, 0, 1))
    return E["theta0"] * np.sin(np.pi * s) ** 2


def _exec(sim, action, trace=None):
    if Y.EP and sim.T is not None:
        q = Y._qmul(P.quat_z(Y.yaw_at(action, sim.T)), Y.EP["home"])
        th = tilt_at(action, sim.T, sim.config)
        if th:
            n = Y.EP["axis"]; qt = np.r_[np.cos(th / 2), np.sin(th / 2) * n]; q = Y._qmul(qt, q)
        sim.orientation = q / np.linalg.norm(q)
    return type(sim).execute(sim, action, trace)


Y._exec = _exec                                            # pnp_yaw.PnpSim binds the module's _exec at sim creation


def reset(sim, seed):
    """pnp_yaw.reset (object turned by psi0, wrist turned toward it), then the tilt parameters from their own stream"""
    Y.reset(sim, seed)
    rng = np.random.default_rng([20261129, 92, P.CONFIGS.index(sim.config), int(seed)])
    phi = rng.uniform(0, np.pi); th0 = np.radians(rng.uniform(-TILT_MAX, TILT_MAX))
    Y.EP.update(axis=np.array([np.cos(phi), np.sin(phi), 0.0]), theta0=th0)


P.reset = reset


def look(config, seed, out):
    Y.look(config, seed, out); print("theta0", round(float(np.degrees(Y.EP["theta0"])), 1), flush=True)


def demo(n, seed0):
    """policy alone, n seeds per active layout, in process; prints the carried object's peak tilt too"""
    rows = []
    for c in P.CONFIGS:
        sim = P.PnpSim(c); peak = []
        ex = sim.execute

        def ex2(a, trace=None, _s=sim, _e=ex):
            r = _e(a, trace); peak.append(float(P.tilts(_s)[0]) if P.held(_s) else 0.0); return r
        sim.execute = ex2
        for e in range(seed0, seed0 + n):
            peak.clear(); o = P.run_episode(sim, e)
            o.update(psi0=round(float(np.degrees(Y.EP["psi0"])), 1), theta0=round(float(np.degrees(Y.EP["theta0"])), 1), peak_held_tilt=round(max(peak or [0]), 1))
            rows.append(o)
        sub = [x for x in rows if x["config"] == c]
        print(c, "success", sum(x["success"] for x in sub), "fail", sum(x["fail"] for x in sub), "of", len(sub),
              "| |theta0| / peak held tilt:", [(abs(x["theta0"]), x["peak_held_tilt"]) for x in sub][:6], flush=True)
    print("all: success", sum(x["success"] for x in rows), "fail", sum(x["fail"] for x in rows), "of", len(rows), flush=True)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    elif a[0] == "look":
        look(a[1], a[2], a[3])
    elif a[0] == "demo":
        demo(int(a[1]), int(a[2]))
