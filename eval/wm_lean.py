"""World-model step 2 data (pnp_protocol state_filter_v2 wm_topple_diagnosis.lean_data, user 2026-11-27): unsupported leaning objects on
the TRAINING layouts c000-c009. Per scene: reset (training seed, PNP_VARY), pick one random object, stand it on a bottom edge (box: the
edge of one of its 4 side faces; cylinder: a random rim direction) at tilt U(0, 30) deg and tilt rate U(-3.5, 3.5) rad/s about that
edge (+ = falling outward), redraw if it touches anything but static bodies (table) at the start; hand holds still 2 s; state every
0.2 s (the model's step). -> results/program_b/wm_diag/lean.npz: X (N, 11, DIM), U (N, 20, 4), cfg (N,) config index, tok, tilt0,
w0, toppled (end tilt >= P.TOPPLE_DEG or below the table)
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 PNP_LAYOUTS=@layouts_clutter:10 JF_SUFFIX=_C10g PNP_ARM=chunk
       python3 eval/wm_lean.py record [per_layout] [procs]"""
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
OUT = ROOT / "results/program_b/wm_diag"
LAYOUTS = [f"c{i:03d}" for i in range(10)]
SEEDS = list(range(110000, 110180))
TILT_MAX, W_MAX, HOLD = 30.0, 3.5, 20


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qrot(q, v):
    return qmul(qmul(q, np.r_[0.0, v]), q * np.array([1, -1, -1, -1]))[1:]


def lean(sim, P, b, rng, theta_deg, omega):
    """stand body b on a bottom edge, tilted theta about it, rotating at omega; True if it touches only static bodies"""
    m, d = sim.model, sim.data; a = P.adr(sim, b); dof = m.jnt_dofadr[m.body_jntadr[b]]
    gid = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b][0]; gs = m.geom_size[gid]
    q0 = d.qpos[a + 3:a + 7].copy(); yaw = 2 * np.arctan2(q0[3], q0[0]); qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    if m.geom_type[gid] == 6:                                    # box: one of the 4 side faces
        k = rng.integers(4); loc = [np.array([1.0, 0, 0]), np.array([-1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, -1.0, 0])][k]
        hd, hz = (gs[0] if k < 2 else gs[1]), gs[2]; dirw = qrot(qy, loc)
    else:                                                        # cylinder: any rim direction
        ang = rng.uniform(0, 2 * np.pi); dirw = np.array([np.cos(ang), np.sin(ang), 0.0]); hd, hz = gs[0], gs[1]
    ax = np.cross([0, 0, 1.0], dirw); th = np.radians(theta_deg)
    qt = np.r_[np.cos(th / 2), np.sin(th / 2) * ax]
    piv = np.r_[d.qpos[a:a + 2] + hd * dirw[:2], P.TABLE_Z]
    r = qrot(qt, -hd * dirw + np.array([0, 0, hz]))
    d.qpos[a:a + 3] = piv + r; d.qpos[a + 3:a + 7] = qmul(qt, qy)
    wv = omega * ax; d.qvel[dof:dof + 3] = np.cross(wv, r)
    d.qvel[dof + 3:dof + 6] = qrot(qy * np.array([1, -1, -1, -1]), wv)   # free-joint angular velocity is in the body frame: R^T w = R_yaw^T w
    sim.mj.mj_forward(m, d)
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b in (b1, b2):
            o = b2 if b1 == b else b1
            if m.body_weldid[o] != 0:                           # anything not welded to the world (objects, fingers, arm)
                return False
    return True


def job(args):
    import pnp_ibe as IB
    J = IB.J; P, SD = J.P, J.SD
    config, n, base = args; ci = P.ALL_CONFIGS.index(config)
    sim = J.W.cpu_sim(config); rng = np.random.default_rng([20261127, ci])
    X = np.zeros((n, HOLD // 2 + 1, SD.DIM), np.float32); U = np.zeros((n, HOLD, 4), np.float32)
    meta = {k: np.zeros(n) for k in ("tok", "tilt0", "w0", "toppled", "tries")}
    for i in range(n):
        seed = SEEDS[(base + i) % len(SEEDS)]
        for t in range(50):
            sim.reset(seed); toks = list(range(len(sim.bodies))); tok = int(rng.choice(toks)); b = sim.bodies[tok]
            th, w = rng.uniform(0, TILT_MAX), rng.uniform(-W_MAX, W_MAX)
            if lean(sim, P, b, rng, th, w):
                break
        meta["tries"][i] = t + 1; X[i, 0] = SD.state(sim)
        for c in range(HOLD):
            u = P.hold_action(sim); U[i, c] = np.asarray(u, np.float32)[:4]; sim.execute(u)
            if c % 2 == 1:
                X[i, c // 2 + 1] = SD.state(sim)
        meta["tok"][i], meta["tilt0"][i], meta["w0"][i] = tok, th, w
        meta["toppled"][i] = float(P.tilts(sim)[tok] >= P.TOPPLE_DEG or sim.data.xpos[b][2] < P.TABLE_Z - 0.02)
    return config, ci, X, U, meta


def record(per_layout=400, procs=8):
    import multiprocessing as mp
    jobs = [(c, per_layout, 0) for c in LAYOUTS]
    with mp.get_context("spawn").Pool(procs) as pool:
        res = list(pool.imap_unordered(job, jobs))
    res.sort(key=lambda r: r[1])
    X = np.concatenate([r[2] for r in res]); U = np.concatenate([r[3] for r in res]); cfg = np.concatenate([np.full(len(r[2]), r[1]) for r in res])
    meta = {k: np.concatenate([r[4][k] for r in res]) for k in res[0][4]}
    np.savez(OUT / "lean.npz", X=X, U=U, cfg=cfg, **meta)
    print("recorded", X.shape, "toppled share", round(float(meta["toppled"].mean()), 3), "mean tries", round(float(meta["tries"].mean()), 2),
          "max tries", int(meta["tries"].max()), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(int(a[1]) if len(a) > 1 else 400, int(a[2]) if len(a) > 2 else 8)
