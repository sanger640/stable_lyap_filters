"""Probe episodes for the in-context world model v3 (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v3 'probe context'; user 2026-12-03
"yes go ahead with all three"). Task episodes rarely show contact (a neighbour moves in ~7% of transitions), and physics cannot be identified
before contact (adapter_observability). A probe is what a robot could do on arrival at a new site: the hand (fingers closed) nudges each
object once at 60% of its height in 2 mm steps until it has moved 5 mm or tilted 3 deg, along the hand's approach axis (+-30 deg; pushed sideways the closed fingers hook the object), from the clearer end, then lifts away.
Same hidden world as the task episodes of the scene (icwm_scenes_rand.apply: COM offset, mass, friction per object). Recorded in play
format (state before / command / state after, 0.1 s commands), one probe episode per scene (start = the scene's first task-episode reset).
-> results/program_b/wm_gso/icwm3/probes/<layout>.npz  (s, a, static (true), static_nom, draw, moved = an object moved > 1 mm per command)
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/icwm_probe.py record <procs>   (ICWM3_ONLY: comma list; ICWM3_OUT as icwm_scenes_rand)"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import icwm_scenes_rand as R  # noqa: E402  (registers the layouts, apply(), the 200-scene subset)

IS, P = R.IS, R.P
OUT = R.OUTB / "probes"
H_FRAC, CLEAR, MOVE_STOP, TILT_STOP, MIN_CLEAR = 0.6, 0.05, 0.005, 3.0, 0.03


def probe_plan(sim, j):
    """waypoints (target, step) for one nudge of object j at its current pose"""
    import wm_gso as G
    pos = sim.data.xpos[sim.bodies].copy(); he = G.static2(sim)[:len(pos), 0:3]; rad = np.hypot(he[:, 0], he[:, 1])   # footprint radius
    rr, h = rad[j], 2 * he[j, 2]; z = P.TABLE_Z + H_FRAC * h
    best, bd = None, -1.0
    for ang in np.r_[np.linspace(-np.pi / 6, np.pi / 6, 5), np.pi + np.linspace(-np.pi / 6, np.pi / 6, 5)]:   # within 30 deg of the
        dv = np.array([np.cos(ang), np.sin(ang)]); st = pos[j, :2] - dv * (rr + CLEAR)                     # approach axis (sideways the fingers hook)
        others = [k for k in range(len(pos)) if k != j]
        clr = min([np.linalg.norm(pos[k, :2] - st) - rad[k] for k in others], default=1.0)
        if 0.36 < st[0] < 0.74 and abs(st[1]) < 0.27 and clr > bd:                         # reachable, keep inside the work area
            best, bd = dv, clr
    if best is None or bd < MIN_CLEAR:                                                    # no clear approach: skip (clutter)
        return []
    st = np.r_[pos[j, :2] - best * (rr + CLEAR), z]; zs = P.TABLE_Z + 2 * he[:, 2].max() + 0.06          # transit above the tallest object
    cur = np.array(sim.target, float)
    return [(np.r_[cur[:2], max(cur[2], zs)], 0.012), (np.r_[st[:2], zs], 0.012), (st, 0.006), ("push", np.r_[best, 0.0]), ("back", np.r_[best, 0.0]), ("up", None)]


def job(config):
    import wm_gso as G
    seed = IS.SEED0
    try:
        sim = R.PnpSimRand(config); sim.reset(seed)
        for _ in range(10):
            sim.execute(P.hold_action(sim))
        S, A = [G.state2(sim)], []; grip = 1.0                                              # fingers closed: a blunt pusher
        def go(u):
            sim.execute(u); A.append(u); S.append(G.state2(sim))
        for j in range(len(sim.bodies)):
            for w, step in probe_plan(sim, j):
                if isinstance(w, str):
                    cur = np.array(sim.target, float)
                    if w == "push":                                    # closed loop: 2 mm steps until the object moved 5 mm or tilted 3 deg
                        b = sim.bodies[j]; p0 = sim.data.xpos[b].copy(); t0 = P.tilts(sim)[j]
                        for _ in range(int((CLEAR + 0.05) / 0.002)):
                            cur = cur + step * 0.002; go(np.r_[cur, grip].astype(np.float32))
                            if np.linalg.norm(sim.data.xpos[b] - p0) > MOVE_STOP or abs(P.tilts(sim)[j] - t0) > TILT_STOP:
                                break
                    elif w == "back":
                        for _ in range(8):
                            cur = cur - step * 0.004; go(np.r_[cur, grip].astype(np.float32))
                    else:
                        for _ in range(9):
                            cur = cur + [0, 0, 0.012]; go(np.r_[cur, grip].astype(np.float32))
                    continue
                for _ in range(60):
                    cur = np.array(sim.target, float); dd = w - cur; nd = float(np.linalg.norm(dd))
                    if nd < 1e-4:
                        break
                    go(np.r_[cur + dd * min(1.0, step / nd), grip].astype(np.float32))
        for _ in range(10):
            u = P.hold_action(sim); sim.execute(u); A.append(u); S.append(G.state2(sim))
        S, A = np.stack(S).astype(np.float32), np.stack(A).astype(np.float32)
        o = S[:, :R.NOBJ * 13].reshape(len(S), R.NOBJ, 13)[:, :, :3]; moved = (np.linalg.norm(o[1:] - o[:-1], axis=-1) > 0.001).any(1)
        st = G.static2(sim); sim.renderer.close(); sim.segment_renderer.close()
        return {"config": config, "s": S, "a": A, "static": st, "moved": moved}
    except Exception as e:  # noqa: BLE001
        return {"config": config, "error": repr(e)[:300]}


def record(procs):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); todo = [c for c in IS.NAMES if not (OUT / f"{c}.npz").exists()]; nerr = 0
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=20) as pool:
        for i, g in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            c = g["config"]
            if "error" in g:
                nerr += 1; print("ERROR", c, g["error"], flush=True); continue
            sc = np.load(IS.SC / f"{c}.npz") if (IS.SC / f"{c}.npz").exists() else None
            np.savez(OUT / f"{c}.npz", s=g["s"], a=g["a"], static=g["static"], moved=g["moved"],
                     static_nom=sc["static_nom"] if sc is not None else g["static"], draw=sc["draw"] if sc is not None else np.zeros((R.NOBJ, 5)))
            if i % 20 == 0:
                print("probes", i + 1, "of", len(todo), "commands", len(g["a"]), "moved share", round(float(g["moved"].mean()), 3), "wall_s", round(time.time() - t0), flush=True)
    print("PROBES_DONE", len(todo), "errors", nerr, "wall_s", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(int(a[1]))
