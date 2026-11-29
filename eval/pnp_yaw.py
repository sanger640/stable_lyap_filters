"""Wrist-rotation stress test (pnp_protocol state_filter_v2 wrist_yaw_stress; user 2026-11-28: "go with wrist rotation test").
The picked object starts at a random yaw psi0 (uniform +-45 deg, on top of the usual +-5 deg). The scripted expert turns the hand
about the vertical to grasp it along its faces and turns it back while carrying, so the object arrives aligned with its slot.
Hand yaw is a fixed function of the COMMANDED hand position (xy), so the real episode, every imagined copy and every edited move
turn the wrist the same way:  yaw(u) = psi0 * d_T / (d_T + d_P),  d_T / d_P = distance of the command's xy to the target spot /
to the object's spawn. At the pick yaw = psi0, at the slot 0; on the final descent the last ~10 deg are still turning.
Commanded orientation = Rz(yaw) * home orientation. The approach (and the final retreat) come in along the turned hand axis.
Filter and critic are untouched: the filter edits xyz only (yaw follows the edited position), the critic never sees the hand's
orientation; the 8 imagined copies run the true rotation. pnp_task / pnp_rss / pnp_ibe are not edited (patched from here, as the
tote / shelf tests do).
usage: <the usual pnp_rss env> [PNP_LAYOUTS=t0,t1,t2,t3,t4] python eval/pnp_yaw.py run <tag> <seed0> <n> [procs]
       PNP_VARY=1 MUJOCO_GL=egl python eval/pnp_yaw.py look <config> <seed> <out.png>      (policy alone, frames of one episode)
       PNP_VARY=1 python eval/pnp_yaw.py demo <n> <seed0>                                  (policy alone, n seeds per layout)"""
import os
from pathlib import Path
import sys
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

PSI_MAX = 45.0
EP = {}                     # per process: the current episode's psi0 (rad), spawn xy, home orientation (one episode at a time)


def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def yaw_at(xy, T):
    if not EP:
        return 0.0
    dT = float(np.linalg.norm(np.asarray(xy[:2]) - np.asarray(T[:2]))); dP = float(np.linalg.norm(np.asarray(xy[:2]) - EP["pick"]))
    return EP["psi0"] * dT / max(dT + dP, 1e-9)


def _exec(sim, action, trace=None):
    if EP and sim.T is not None:
        q = _qmul(P.quat_z(yaw_at(action, sim.T)), EP["home"]); sim.orientation = q / np.linalg.norm(q)
    return type(sim).execute(sim, action, trace)


_PnpSim0 = P.PnpSim


def PnpSim(config="A", clear=None):
    s = _PnpSim0(config, clear); s.execute = types.MethodType(_exec, s)
    return s


_reset0 = P.reset


def reset(sim, seed):
    """pnp_task.reset (same streams and jitters, settled with the home orientation), then the object turned by psi0 about its own
    vertical and 10 more hold commands with the wrist turning toward it"""
    EP.clear(); _reset0(sim, seed)
    rng = np.random.default_rng([20261128, 91, P.CONFIGS.index(sim.config), int(seed)])
    psi0 = np.radians(rng.uniform(-PSI_MAX, PSI_MAX))
    m, d, mj = sim.model, sim.data, sim.mj; a = P.adr(sim, sim.obj)
    q = _qmul(P.quat_z(psi0), d.qpos[a + 3:a + 7]); d.qpos[a + 3:a + 7] = q / np.linalg.norm(q); d.qvel[:] = 0; mj.mj_forward(m, d)
    EP.update(psi0=psi0, pick=d.qpos[a:a + 2].copy(), home=sim.orientation.copy())
    for _ in range(10):
        sim.execute(np.r_[sim.target, -1.0].astype(np.float32))


_wp0 = P.Expert.waypoints


def waypoints(self, sim, p):
    """pnp_task.Expert.waypoints with the approach along the hand axis turned to the grasp yaw and the retreat along the axis turned
    to the yaw at the release point"""
    if not EP:
        return _wp0(self, sim, p)
    ax0 = P.AXIS; g = np.r_[p[0]]
    P.AXIS = _rz(yaw_at(g, sim.T)) @ ax0
    try:
        wps = _wp0(self, sim, p)
    finally:
        ax_g = P.AXIS; P.AXIS = ax0
    ph, w, gr, st = wps[-1]; rel = w + 0.07 * ax_g
    wps[-1] = (ph, rel - 0.07 * (_rz(yaw_at(rel, sim.T)) @ ax0), gr, st)
    return wps


P.PnpSim = PnpSim
P.reset = reset
P.Expert.waypoints = waypoints
if len(sys.argv) > 1 and sys.argv[1] == "run" or os.environ.get("YAW_RUN"):
    os.environ["YAW_RUN"] = "1"                           # spawn workers re-import this file as __mp_main__ without argv
    import pnp_rss  # noqa: E402,F401


def look(config, seed, out):
    """policy alone, one episode (pnp_task.run_episode): frames every 2 chunks + the end state, with psi0 and the outcome"""
    import mujoco
    from PIL import Image, ImageDraw
    sim = P.PnpSim(config); rec = []; o = P.run_episode(sim, int(seed), record=rec); end = sim.snapshot(); psi = np.degrees(EP["psi0"])
    r = mujoco.Renderer(sim.model, 240, 320); frames = []
    for k in list(range(0, len(rec), 2)) + [None]:
        sim.restore(rec[k]["snap"] if k is not None else end); r.update_scene(sim.data, camera=P.camera(mujoco)); frames.append(Image.fromarray(r.render()))
    W = Image.new("RGB", (320 * min(len(frames), 7), 240 * ((len(frames) + 6) // 7) + 20), (255, 255, 255))
    for i, f in enumerate(frames):
        W.paste(f, (320 * (i % 7), 20 + 240 * (i // 7)))
    ImageDraw.Draw(W).text((4, 4), f"{config} seed {seed} psi0 {psi:.0f} deg; success {o['success']} fail {o['fail']} obj tilt {o['obj_tilt']} dist {o['obj_dist_mm']} mm", fill=(0, 0, 0))
    W.save(out); print(config, seed, "psi0", round(float(psi), 1), o, flush=True)


def demo(n, seed0):
    """policy alone, n seeds per active layout, in process: success / failure rates with the wrist rotation"""
    rows = []
    for c in P.CONFIGS:
        sim = P.PnpSim(c)
        for e in range(seed0, seed0 + n):
            o = P.run_episode(sim, e); o["psi0"] = round(float(np.degrees(EP["psi0"])), 1); rows.append(o)
        sub = [x for x in rows if x["config"] == c]
        print(c, "success", sum(x["success"] for x in sub), "fail", sum(x["fail"] for x in sub), "of", len(sub), flush=True)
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
