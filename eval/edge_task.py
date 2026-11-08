"""Task 3b, EDGE (results/edge/edge_protocol.json): push a box to the table edge so it overhangs for a grasp, without
pushing it off.

Same robot, controller (0.1 s per action, absolute site target), execution-noise model and pusher as the knock-down task
(eval/knock_task.py: gripper closed, fingertips ~1 cm ahead of the site along +x). Scene: Jenga's table with one box
(12 x 8 x 5 cm, 150 g) instead of the three blocks. The expert pushes the box along +x until its centre is MARGIN short
of the far edge (x = 0.70 m), then backs off. Success = the box rests on the table overhanging >= 2 cm; failure = it tips
off the edge (irreversible). The knob MARGIN sets the difficulty; perception error (sd 1.8 mm) and 2x execution noise
decide each push.

usage: python3 eval/edge_task.py demo <n> <seed0> [noise]        (exploratory)
       python3 eval/edge_task.py select                           (registered margin rule)
       python3 eval/edge_task.py fork <n> <seed0> [control]       (registered fork check)"""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]

TABLE_Z = 0.425
EDGE_X = 0.70                                      # far table edge (table centre 0.5, half-depth 0.2)
HX, HY, HZ = 0.06, 0.04, 0.025                     # box half sizes
MARGIN = float(os.environ.get("EDGE_MARGIN_MM", 15)) / 1000          # target: box centre this far short of the edge
OVERHANG_MIN = 0.02
TIP_M = 0.010                                      # fingertips ahead of the attachment site along +x (knock_task)
PUSH_BELOW_TOP = 0.010
STEP_M = 0.012
PERC_SIGMA = 0.0018
MAX_CHUNKS = 15
ARM_HOME = np.array([0, -0.93, 0, -2.77, 0, 2.72, 0.7853, 0.04, 0.04])
CAMERA = dict(lookat=(0.65, 0.0, 0.36), distance=0.72, azimuth=135.0, elevation=-32.0)   # sees the edge and the floor below

SCENE = """<mujoco model="panda_edge_setup">
  <include file="panda.xml"/>
  <statistic center="0.3 0 0.4" extent="0.8"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0 0 0"/><rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
    <body name="table" pos="0.5 0 0">
      <geom size="0.2 0.4 0.025" type="box" rgba="0.9 0.9 0.9 1" pos="0 0 0.4" mass="1000" contype="1" conaffinity="1"/>
    </body>
    <body name="obj" pos="0.55 0 {oz}">
      <joint type="free"/>
      <geom size="{hx} {hy} {hz}" type="box" rgba="0.85 0.2 0.15 1" mass="0.15" friction="0.5 0.005 0.0001"/>
    </body>
    <camera name="cam_fixed" pos="0.9 0 1.2" mode="targetbody" target="table"/>
  </worldbody>
  <keyframe>
    <key name="home" qpos="0 -0.93 0 -2.77 0 2.72 0.7853 0.04 0.04 0.55 0 {oz} 1 0 0 0" ctrl="0 -0.92 0 -2.77 0 2.72 0.7853 110"/>
  </keyframe>
</mujoco>
"""


def scene_xml():
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="edge_"))).parent
    out = base / "panda_edge_setup.xml"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(SCENE.format(oz=TABLE_Z + HZ + 0.0005, hx=HX, hy=HY, hz=HZ)); tmp.replace(out)
    return out


def quat_z(ang):
    return np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])


class EdgeSim:
    """DirectJengaSim with the edge scene; tracked body = the box. Snapshots use the full integration state (bit-identical
    replays, as pour_task)."""

    def __new__(cls):
        import jenga_short_held_tails as J
        names = J.BLOCK_NAMES; J.BLOCK_NAMES = ("obj", "obj")
        try:
            sim = J.DirectJengaSim(str(scene_xml()))
        finally:
            J.BLOCK_NAMES = names
        sim.obj = sim.model.body("obj").id
        sim.reset = lambda seed, s=sim: reset(s, seed)
        sim.snapshot = lambda s=sim: snapshot(s)
        sim.restore = lambda snap, s=sim: restore(s, snap)
        return sim


def snapshot(sim):
    spec = sim.mj.mjtState.mjSTATE_INTEGRATION
    st = np.empty(sim.mj.mj_stateSize(sim.model, spec)); sim.mj.mj_getState(sim.model, sim.data, st, spec)
    return st, sim.target.copy(), float(sim.gripper)


def restore(sim, snap):
    st, target, gripper = snap
    sim.mj.mj_setState(sim.model, sim.data, st, sim.mj.mjtState.mjSTATE_INTEGRATION)
    sim.target = target.copy(); sim.gripper = gripper; sim.mj.mj_forward(sim.model, sim.data)


def obj_adr(sim):
    return sim.model.jnt_qposadr[sim.model.body_jntadr[sim.obj]]


def reset(sim, seed):
    """keyframe arm pose; box at x 0.55 +- 0.02, y +- 0.03, yaw +- 5 deg; gripper closes; 1 s settle"""
    m, d, mj = sim.model, sim.data, sim.mj
    rng = np.random.default_rng([20261108, 11, int(seed)])
    mj.mj_resetDataKeyframe(m, d, 0)
    a = obj_adr(sim)
    d.qpos[a:a + 3] = [0.55 + rng.uniform(-0.02, 0.02), rng.uniform(-0.03, 0.03), TABLE_Z + HZ + 0.0005]
    d.qpos[a + 3:a + 7] = quat_z(np.radians(rng.uniform(-5, 5)))
    mj.mj_forward(m, d)
    sim.target = d.site_xpos[sim.site].copy(); mj.mju_mat2Quat(sim.orientation, d.site_xmat[sim.site]); sim.gripper = 110.0
    for _ in range(10):
        sim.execute(np.r_[sim.target, 1.0].astype(np.float32))


def box(sim):
    """centre xyz, tilt (deg)"""
    R = sim.data.xmat[sim.obj].reshape(3, 3)
    return sim.data.xpos[sim.obj].copy(), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def fallen(sim):
    p, tilt = box(sim)
    return bool(p[2] < TABLE_Z - 0.02 or tilt > 45)


def outcome(sim):
    p, tilt = box(sim)
    fell = fallen(sim)
    over = float(p[0] + HX - EDGE_X)
    return {"x": round(float(p[0]), 4), "overhang_mm": round(1000 * over, 1), "tilt": round(tilt, 1), "fell": fell,
            "success": (not fell) and over >= OVERHANG_MIN}


class Expert:
    """Re-plans every chunk (16 targets [x, y, z, 1], gripper closed, the first 8 executed), as knock_task.Expert:
    approach (line up behind the box's near face at push height) -> push along +x until the perceived centre would sit
    MARGIN short of the edge -> back off 5 cm and up -> hold. Perceived box pose: per-episode offset + per-decision jitter."""

    def __init__(self, ep_seed, margin=None, sigma=PERC_SIGMA):
        self.rng = np.random.default_rng([20261108, 13, int(ep_seed)])
        self.bias = self.rng.normal(0, sigma, 2); self.sigma = sigma
        self.margin = MARGIN if margin is None else margin
        self.phase = "approach"

    def perceive(self, sim):
        return box(sim)[0][:2] + self.bias + self.rng.normal(0, self.sigma / 3, 2)

    def plan(self, sim):
        site = sim.data.site_xpos[sim.site].copy()
        px, py = self.perceive(sim)
        zp = TABLE_Z + 2 * HZ - PUSH_BELOW_TOP
        face = px - HX - TIP_M                                       # site x with the tips on the near face
        goal = EDGE_X - self.margin - HX - TIP_M                     # site x when the centre is MARGIN short of the edge
        if self.phase == "push" and site[0] >= goal - 0.002:
            self.phase = "retreat"
        if self.phase == "retreat" or fallen(sim):
            self.phase = "retreat"; wps = [np.array([site[0] - 0.05, site[1], zp + 0.04])] if site[0] > goal - 0.04 else [site + [0, 0, 0]]
        elif self.phase == "approach" and (site[0] > face - 0.004 or abs(site[1] - py) > 0.003 or abs(site[2] - zp) > 0.003):
            above = np.array([face - 0.02, py, zp + 0.03])
            wps = [above, np.array([face - 0.02, py, zp])] if (abs(site[1] - py) > 0.003 or site[2] > zp + 0.01) else [np.array([face - 0.02, py, zp])]
        else:
            self.phase = "push"; wps = [np.array([goal, py, zp])]
        tg, cur = [], sim.target.copy() if self.phase != "push" else site.copy()
        for w in wps:
            while len(tg) < 16:
                d = w - cur; n = np.linalg.norm(d)
                if n < 1e-4:
                    break
                cur = cur + d * min(1.0, STEP_M / n); tg.append(cur.copy())
        while len(tg) < 16:
            tg.append(cur.copy())
        return np.c_[np.array(tg[:16]), np.ones(16)].astype(np.float32)


def run_episode(sim, seed, noise=2.0, margin=None, record=None, settle=20):
    import uncertainty_monitor_dev as um
    sim.reset(seed); ex = Expert(seed, margin)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
    retreat_chunks = 0
    for c in range(MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy()
        if record is not None:
            record.append({"k": c, "snap": sim.snapshot(), "chunk": chunk.copy(), "plan": plan.copy(), "phase": ex.phase})
        nz = snippets[rng.integers(len(snippets))] * noise
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        retreat_chunks += ex.phase == "retreat"
        if retreat_chunks >= 2:
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
    return {"ep": int(seed), "chunks": c + 1, **outcome(sim)}


# ---------------------------------------------------------------- stage 0 (results/edge/edge_protocol.json)
OUT = ROOT / "results/edge"
HOLD = 20


def recorded_episode(args):
    seed, margin_mm, noise, rec = args
    sim = EdgeSim(); recs = [] if rec else None
    try:
        return run_episode(sim, seed, noise, margin_mm / 1000, recs), recs
    finally:
        sim.close()


def fork_job(args):
    """32 copies of every executed chunk from its start state with fresh 2x snippets (none in the control) + HOLD; label
    per copy = the box has fallen by the end"""
    seed, margin_mm, control = args
    import uncertainty_monitor_dev as um
    res, recs = recorded_episode((seed, margin_mm, 2.0, True))
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261108, 15, seed])
    sim = EdgeSim(); pts = []
    try:
        for r in recs:
            sim.restore(r["snap"]); f0 = fallen(sim); bad = []
            for c in range(32):
                sim.restore(r["snap"])
                noise = np.zeros((8, 3)) if control else snippets[rng.integers(len(snippets))] * 2.0
                for j in range(8):
                    a = r["chunk"][j].copy(); a[:3] -= noise[j]; sim.execute(a)
                for _ in range(HOLD):
                    sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
                bad.append(int(fallen(sim)))
            pts.append({"ep": int(seed), "k": r["k"], "phase": r["phase"], "fallen0": f0, "bad": int(sum(bad))})
    finally:
        sim.close()
    return res, pts


def pool_map(fn, jobs, procs=30):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        return pool.map(fn, jobs, chunksize=1)


GRID = (25, 20, 15, 10, 5)


def select():
    res = {}
    for mm in GRID:
        rows = [r for r, _ in pool_map(recorded_episode, [(s, mm, 2.0, False) for s in range(60000, 60040)])]
        k = sum(r["success"] for r in rows)
        res[mm] = {"n": 40, "success": k, "rate": k / 40, "fell": sum(r["fell"] for r in rows), "rows": rows}
        print(mm, {x: res[mm][x] for x in ("success", "fell")}, flush=True)
    band = [mm for mm in res if 0.6 <= res[mm]["rate"] <= 0.9]
    dist = lambda mm: min(abs(res[mm]["rate"] - 0.6), abs(res[mm]["rate"] - 0.9))
    pick = min(band) if band else sorted(res, key=lambda mm: (dist(mm), -mm))[0]
    out = {"protocol": "results/edge/edge_protocol.json", "grid": res, "chosen_margin_mm": pick, "in_band": bool(band)}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "select.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"chosen_margin_mm": pick, "in_band": bool(band)}), flush=True)


def fork(n, seed0, control=False):
    sel = json.loads((OUT / "select.json").read_text()); mm = sel["chosen_margin_mm"]
    rows = pool_map(fork_job, [(s, mm, control) for s in range(seed0, seed0 + n)])
    eps = [r for r, _ in rows]; pts = [p for _, ps in rows for p in ps if not p["fallen0"]]
    anyb = [p for p in pts if p["bad"] > 0]; fk = [p for p in pts if 0 < p["bad"] < 32]
    out = {"protocol": "results/edge/edge_protocol.json", "control": control, "margin_mm": mm, "episodes": n,
           "episode_success": sum(r["success"] for r in eps), "episode_fell": sum(r["fell"] for r in eps),
           "points": len(pts), "points_any_bad": len(anyb), "forks": len(fk), "all_bad": sum(p["bad"] == 32 for p in pts),
           "fork_share": round(len(fk) / max(len(pts), 1), 4), "fork_share_of_any": round(len(fk) / max(len(anyb), 1), 4),
           "forks_by_phase": {ph: sum(p["phase"] == ph for p in fk) for ph in ("approach", "push", "retreat")}}
    if not control:
        out["bars"] = {"B1_success_in_band": sel["in_band"], "B2_fell_ge5pct": out["episode_fell"] / n >= 0.05,
                       "B3_forks_ge50pct_of_any": out["fork_share_of_any"] >= 0.5, "B4_forks_ge3pct": out["fork_share"] >= 0.03}
    (OUT / f"fork{'_control' if control else ''}.json").write_text(json.dumps({**out, "points_rows": pts, "episodes_rows": eps}, indent=1))
    print(json.dumps(out, indent=1), flush=True)


def main():
    cmd = sys.argv[1]
    if cmd == "demo":
        n, s0 = int(sys.argv[2]), int(sys.argv[3]); noise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        sim = EdgeSim(); res = []
        for s in range(s0, s0 + n):
            r = run_episode(sim, s, noise); res.append(r); print(r, flush=True)
        print("success", np.mean([r["success"] for r in res]), "fell", np.mean([r["fell"] for r in res]))
    elif cmd == "select":
        select()
    elif cmd == "fork":
        fork(int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == "control")


if __name__ == "__main__":
    main()
