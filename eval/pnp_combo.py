"""Combined turn + tilt on the policy's own clock (pnp_protocol state_filter_v2.combo_clock_stress; user 2026-11-29: "go ahead with
1 and 2", design: both driven by the policy's grasp-to-release clock, sizes as in the tilt test, the imagined copies told the clock).
Built on eval/pnp_tilt.py / eval/pnp_yaw.py (imported unchanged; same psi0, tilt axis and theta0 streams, so the same angles per seed).
Before the grasp nothing changes: the hand turns toward the object by position, as in the wrist test. From the first command that
closes the gripper (time t_g of THIS trajectory) the angles follow the clock k = (time - t_g) / 0.1 s, in commands:
    yaw(k)  = psi0 * (1 - clip((k - WAIT) / (K - WAIT), 0, 1))                     turns back while carrying, level at K
    tilt(k) = theta0 * clip((k - WAIT) / N_UP, 0, 1) * clip((K - k) / N_LOW, 0, 1)  (gripper commanded closed only)
WAIT = 6 (gripper closing), N_UP = 5 cm / STEP_M (as the 5 cm lift ramp), N_LOW = the planned descent's commands, K = the planned
command count from the first closed command to the release, from the layout's geometry at reset (lift, carry, descent at the expert's
step sizes). Edits move the hand but cannot slow, undo or delay the turning and tilting.
The clock lives in the simulator state: MuJoCo time is part of every snapshot (mjSTATE_INTEGRATION) and t_g rides on the snapshot
tuple (Snap.tg), so each imagined copy restored from the real state runs the same clock; a copy restored before the grasp gets its own
t_g when it closes the gripper. Filter, critic and failure rule untouched.
usage: <the usual pnp_rss env> [PNP_LAYOUTS=t0,t1,t2,t3,t4] python eval/pnp_combo.py run <tag> <seed0> <n> [procs]
       PNP_VARY=1 python eval/pnp_combo.py demo <n> <seed0>"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
if len(sys.argv) > 1 and sys.argv[1] == "run":
    os.environ["YAW_RUN"] = "1"
import pnp_tilt as TL  # noqa: E402
Y, P = TL.Y, TL.P

DT = 0.1                                                  # seconds per command
WAIT = P.WAIT
N_UP = 0.05 / P.STEP_M


class Snap(tuple):
    """pnp_task snapshot (5-tuple, unpacks as before) + this trajectory's grasp time"""
    tg = None


_snap0, _rest0 = P.snapshot, P.restore


def snapshot(sim):
    s = Snap(_snap0(sim)); s.tg = getattr(sim, "_tg", None)
    return s


def restore(sim, snap):
    _rest0(sim, snap); sim._tg = getattr(snap, "tg", None)


P.snapshot, P.restore = snapshot, restore


def plan_counts(sim):
    """planned commands from the first closed command to the release: WAIT + lift + carry + descent (each segment rounded up)"""
    pick, T = Y.EP["pick"], np.asarray(sim.T[:2], float)
    n_lift = int(np.ceil(P.LIFT / P.STEP_M - 1e-9))
    carry = np.r_[T - pick - [P.LOW_BACK, 0], P.DROP + P.LOW_UP - P.LIFT]
    n_carry = int(np.ceil(np.linalg.norm(carry) / P.STEP_M - 1e-9))
    n_low = int(np.ceil(np.hypot(P.LOW_BACK, P.LOW_UP) / P.STEP_LOW - 1e-9))
    return WAIT + n_lift + n_carry + n_low, n_low


def clock(sim):
    return None if getattr(sim, "_tg", None) is None else (float(sim.data.time) - sim._tg) / DT


def yaw_clock(k):
    K = Y.EP["K"]
    return Y.EP["psi0"] * (1 - float(np.clip((k - WAIT) / (K - WAIT), 0, 1)))


def tilt_clock(k):
    K, nl = Y.EP["K"], Y.EP["n_low"]
    return Y.EP["theta0"] * float(np.clip((k - WAIT) / N_UP, 0, 1)) * float(np.clip((K - k) / nl, 0, 1))


def _exec(sim, action, trace=None):
    if Y.EP and sim.T is not None and "K" in Y.EP:
        if getattr(sim, "_tg", None) is None and float(action[3]) > 0:
            sim._tg = float(sim.data.time)
        k = clock(sim)
        if k is None:
            q = Y._qmul(P.quat_z(Y.yaw_at(action, sim.T)), Y.EP["home"])
        else:
            q = Y._qmul(P.quat_z(yaw_clock(k)), Y.EP["home"])
            th = tilt_clock(k) if float(action[3]) > 0 else 0.0
            if th:
                n = Y.EP["axis"]; q = Y._qmul(np.r_[np.cos(th / 2), np.sin(th / 2) * n], q)
        sim.orientation = q / np.linalg.norm(q)
    return type(sim).execute(sim, action, trace)


Y._exec = _exec                                            # pnp_yaw.PnpSim binds the module's _exec at sim creation


def waypoints(self, sim, p):
    """pnp_yaw.waypoints, except the retreat runs along the hand axis turned to the CLOCK's yaw once the gripper has closed"""
    if not Y.EP or getattr(sim, "_tg", None) is None:
        return Y.waypoints(self, sim, p)
    ax0 = P.AXIS; g = np.r_[p[0]]
    P.AXIS = Y._rz(Y.yaw_at(g, sim.T)) @ ax0
    try:
        wps = Y._wp0(self, sim, p)
    finally:
        ax_g = P.AXIS; P.AXIS = ax0
    ph, w, gr, st = wps[-1]; rel = w + 0.07 * ax_g
    wps[-1] = (ph, rel - 0.07 * (Y._rz(yaw_clock(clock(sim))) @ ax0), gr, st)
    return wps


P.Expert.waypoints = waypoints


def reset(sim, seed):
    sim._tg = None
    TL.reset(sim, seed)                                    # wrist test reset (gripper open: no clock yet) + tilt axis / theta0
    sim._tg = None
    K, nl = plan_counts(sim); Y.EP.update(K=K, n_low=nl)


P.reset = reset


def demo(n, seed0):
    """policy alone, n seeds per active layout, in process: outcomes, planned K vs the real first open command after the grasp,
    peak held tilt, yaw left at release"""
    rows = []
    for c in P.CONFIGS:
        sim = P.PnpSim(c); log = []
        ex = sim.execute

        def ex2(a, trace=None, _s=sim, _e=ex):
            k = clock(_s); r = _e(a, trace); log.append((k, float(a[3]), float(P.tilts(_s)[0]) if P.held(_s) else 0.0)); return r
        sim.execute = ex2
        for e in range(seed0, seed0 + n):
            log.clear(); o = P.run_episode(sim, e)
            rel = next((k for k, g, _ in log if k is not None and k > WAIT and g <= 0), None)
            o.update(psi0=round(float(np.degrees(Y.EP["psi0"])), 1), theta0=round(float(np.degrees(Y.EP["theta0"])), 1), K=Y.EP["K"],
                     release_k=None if rel is None else round(rel, 1), peak_held_tilt=round(max([t for _, _, t in log] or [0]), 1))
            rows.append(o)
        sub = [x for x in rows if x["config"] == c]
        print(c, "success", sum(x["success"] for x in sub), "fail", sum(x["fail"] for x in sub), "of", len(sub),
              "| K vs release k, |theta0|, peak tilt:", [(x["K"], x["release_k"], abs(x["theta0"]), x["peak_held_tilt"]) for x in sub][:6], flush=True)
    print("all: success", sum(x["success"] for x in rows), "fail", sum(x["fail"] for x in rows), "of", len(rows), flush=True)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    elif a[0] == "demo":
        demo(int(a[1]), int(a[2]))
