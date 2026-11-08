"""Task 3, POUR (results/pour/pour_protocol.json): pour balls from a held cup into a bowl without spilling.

Same robot, controller (0.1 s per action, absolute site target), fixed-camera style and execution-noise model as Jenga
(eval/jenga_short_held_tails.DirectJengaSim). Different scene, failure and contact physics:
  Jenga   = extract a block from between two neighbours; failure = a neighbour topples.
  Pour    = the robot holds an open cup of N small balls (rigidly attached to the hand, as in pouring benchmarks), moves it
            over a bowl and tilts it; failure = balls land outside the bowl (spilled balls cannot be put back).
Action = [x, y, z, tilt]: the site target as Jenga, and the cup tilt command in [-1, 1] -> angle (tilt + 1) / 2 * TILT_MAX
about the pour axis (the 4th entry replaces Jenga's gripper command; the gripper stays closed on the cup's rim).

usage: python3 eval/pour_task.py demo <n> <seed0> [noise]          (exploratory: expert outcomes)
       python3 eval/pour_task.py select                              (registered stage-0 size rule, seeds 50000+)
       python3 eval/pour_task.py fork <n> <seed0> [control]          (registered stage-0 fork check)
       python3 eval/pour_task.py video <seed> [noise] <out.npz>      (exploratory: frames)"""
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]

TABLE_Z = 0.425
VARIANT = os.environ.get("POUR_VARIANT", "")       # "" = stage-0 scene; "big" = 8 balls of 18 mm (stage 0b, pour_protocol.json)
_B = dict(bh=0.03, mb=0.15, mw=0.04, clear=0.015)            # bowl wall half-height, base / wall mass, cup sweep clearance
_V = {"": dict(n=24, r=0.0055, mass=0.002, per=3, spill=2, **_B), "big": dict(n=8, r=0.009, mass=0.006, per=2, spill=1, **_B),
      "glass": dict(n=24, r=0.0055, mass=0.002, per=3, spill=2, bh=float(os.environ.get("POUR_GLASS_HMM", 45)) / 1000, mb=0.02, mw=0.008,
                    clear=float(os.environ.get("POUR_CLEAR_MM", 15)) / 1000)}[VARIANT]
N_BALLS = int(os.environ.get("POUR_BALLS", _V["n"]))
BALL_R = _V["r"]
CUP_HALF, CUP_H = 0.022, 0.035                     # cup inner half-width, half-height (7 cm tall)
WALL = 0.003
BOWL_H = _V["bh"]                                  # bowl wall half-height (6 cm walls; glass 11 cm)
BOWL_HALF = float(os.environ.get("POUR_BOWL_MM", 45)) / 1000          # bowl inner half-width (task difficulty)
TILT_MAX = np.radians(float(os.environ.get("POUR_TILT_MAX", 115)))
POUR_AXIS = np.array([-1.0, 0.0, 0.0])                  # tilting about -x tips the open top toward +y
ARM_HOME = np.array([0, -0.93, 0, -2.77, 0, 2.72, 0.7853, 0.0, 0.0])

SCENE = """<mujoco model="panda_pour_setup">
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
      <geom size="0.2 0.4 0.025" type="box" rgba="0.9 0.9 0.9 1" pos="0 0 0.4" mass="1000" contype="3" conaffinity="3"/>
    </body>
    <body name="bowl" pos="0.55 0.1 {bowl_z}">
      <joint type="free"/>
      <geom type="box" size="{bo} {bo} {wall}" pos="0 0 {base_z}" rgba="0.2 0.45 0.85 1" mass="{mb}" contype="3" conaffinity="3" solref="0.005 1"/>
      <geom type="box" size="{wall} {bo} {bh}" pos="{wx} 0 0" rgba="0.2 0.45 0.85 1" mass="{mw}" contype="3" conaffinity="3" solref="0.005 1"/>
      <geom type="box" size="{wall} {bo} {bh}" pos="-{wx} 0 0" rgba="0.2 0.45 0.85 1" mass="{mw}" contype="3" conaffinity="3" solref="0.005 1"/>
      <geom type="box" size="{bo} {wall} {bh}" pos="0 {wx} 0" rgba="0.2 0.45 0.85 1" mass="{mw}" contype="3" conaffinity="3" solref="0.005 1"/>
      <geom type="box" size="{bo} {wall} {bh}" pos="0 -{wx} 0" rgba="0.2 0.45 0.85 1" mass="{mw}" contype="3" conaffinity="3" solref="0.005 1"/>
    </body>
{balls}
    <body name="cam_target" pos="0.5 0.0 0.5"/>
    <camera name="cam_fixed" pos="{cam}" mode="targetbody" target="cam_target" fovy="45"/>
  </worldbody>
</mujoco>
"""
# stiff contacts (solref 0.005): with the default 0.02 a pile of 2 g balls sinks through the bowl floor
BALL = """    <body name="ball{i}" pos="{x} {y} 0.8">
      <joint type="free" damping="0.00002"/>
      <geom type="sphere" size="{r}" rgba="0.95 0.75 0.1 1" mass="{mass}" friction="0.4 0.005 0.0001" contype="2" conaffinity="2" solref="0.005 1"/>
    </body>"""
CAM = os.environ.get("POUR_CAM", "1.05 -0.55 0.95")


def scene_xml():
    import mujoco
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pour_"))).parent
    tag = f"{VARIANT}{N_BALLS}_{BOWL_HALF}_{BOWL_H}_{CAM.replace(' ', ',')}"
    out = base / f"panda_pour_setup_{tag}.xml"
    if out.exists():
        return out
    bo = BOWL_HALF + WALL
    balls = "\n".join(BALL.format(i=i, x=0.2 + 0.02 * i, y=0.5, r=BALL_R, mass=_V["mass"]) for i in range(N_BALLS))
    xml = SCENE.format(bowl_z=TABLE_Z + BOWL_H + 0.0005, bo=bo, wall=WALL, base_z=-BOWL_H + WALL, bh=BOWL_H, wx=BOWL_HALF + WALL, mb=_V["mb"], mw=_V["mw"],
                       balls=balls, cam=CAM)
    tmp = base / f"_pour_tmp_{os.getpid()}.xml"; tmp.write_text(xml)
    spec = mujoco.MjSpec.from_file(str(tmp)); tmp.unlink()
    hand = spec.body("hand")
    cup = hand.add_body(name="cup")
    col = [0.85, 0.85, 0.9, 1]
    kw = dict(contype=2, conaffinity=2, rgba=col, mass=0.01, solref=[0.005, 1])                   # no contact with the robot (it holds the cup)
    cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUP_HALF + WALL, CUP_HALF + WALL, WALL], pos=[0, 0, -CUP_H], **kw)
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        size = [WALL, CUP_HALF + WALL, CUP_H] if sx else [CUP_HALF + WALL, WALL, CUP_H]
        cup.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=[sx * (CUP_HALF + WALL), sy * (CUP_HALF + WALL), 0], **kw)
    m = spec.compile(); d = mujoco.MjData(m); d.qpos[:9] = ARM_HOME; mujoco.mj_forward(m, d)
    Rh = d.xmat[m.body("hand").id].reshape(3, 3); ph = d.xpos[m.body("hand").id]
    site = d.site_xpos[m.site("attachment_site").id]
    # cup upright in the world at the home pose; the closed fingers hold the top of its -y wall (the site sits on that
    # wall), so the open top is clear of the hand; the cup pours over its +y lip, away from the hand
    centre = site + np.array([0, CUP_HALF + WALL, -(CUP_H - 0.012)])
    cup.pos = Rh.T @ (centre - ph)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rh.T.flatten().copy()); cup.quat = q
    spec.compile()
    tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(spec.to_xml()); tmp.replace(out)     # atomic: pools build it at once
    return out


def quat_axis(axis, ang):
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * np.asarray(axis, float)]


class PourSim:
    """DirectJengaSim with the pour scene. tracked bodies = [cup, bowl] (max_tilt = the bowl's tilt). execute() reads the
    4th action entry as the tilt command; the gripper stays closed."""

    def __new__(cls):
        import jenga_short_held_tails as J
        names = J.BLOCK_NAMES; J.BLOCK_NAMES = ("cup", "bowl")
        try:
            sim = J.DirectJengaSim(str(scene_xml()))
        finally:
            J.BLOCK_NAMES = names
        sim.balls = np.array([sim.model.body(f"ball{i}").id for i in range(N_BALLS)])
        sim.bowl = sim.model.body("bowl").id; sim.cup = sim.model.body("cup").id
        sim.q_up = np.zeros(4); sim.tilt = 0.0
        sim.reset = lambda seed, s=sim: reset(s, seed)
        sim.snapshot = lambda s=sim: snapshot(s)
        sim.restore = lambda snap, s=sim: restore(s, snap)
        sim.execute = lambda action, trace=None, s=sim: execute(s, action)
        sim.render_fixed = lambda s=sim: render(s)
        return sim


def set_bowl(mm):
    """task difficulty: bowl inner half-width (mm); call before PourSim()"""
    global BOWL_HALF
    BOWL_HALF = mm / 1000


def snapshot(sim):
    """full integration state (incl. the solver warm start, so copies from one snapshot replay bit-identically) + targets"""
    spec = sim.mj.mjtState.mjSTATE_INTEGRATION
    st = np.empty(sim.mj.mj_stateSize(sim.model, spec)); sim.mj.mj_getState(sim.model, sim.data, st, spec)
    return st, sim.target.copy(), float(sim.tilt)


def restore(sim, snap):
    st, target, tilt = snap
    sim.mj.mj_setState(sim.model, sim.data, st, sim.mj.mjtState.mjSTATE_INTEGRATION)
    sim.target = target.copy(); set_tilt(sim, tilt); sim.gripper = 0.0; sim.mj.mj_forward(sim.model, sim.data)


def set_tilt(sim, ang):
    sim.tilt = float(ang); sim.mj.mju_mulQuat(sim.orientation, quat_axis(POUR_AXIS, ang), sim.q_up)


def execute(sim, action):
    a = np.asarray(action, np.float64)
    sim.target = a[:3].copy(); set_tilt(sim, (np.clip(a[3], -1, 1) + 1) / 2 * TILT_MAX); sim.gripper = 0.0
    for _ in range(sim.steps_per_action):
        sim._control(); sim.mj.mj_step(sim.model, sim.data)
    return 0.0


def free_adr(sim, body):
    return sim.model.jnt_qposadr[sim.model.body_jntadr[body]]


def reset(sim, seed, start=(0.42, -0.12, 0.62)):
    """Arm home, cup upright, then servo the site to `start`; bowl at (0.56 +- 0.03, 0.08 +- 0.03), small yaw; balls dropped
    into the cup on a jittered lattice and settled."""
    m, d, mj = sim.model, sim.data, sim.mj
    rng = np.random.default_rng([20261108, int(seed)])
    mj.mj_resetData(m, d); d.qpos[:9] = ARM_HOME; d.ctrl[:7] = ARM_HOME[:7]
    a = free_adr(sim, sim.bowl)
    d.qpos[a:a + 3] = [0.56 + rng.uniform(-0.03, 0.03), 0.08 + rng.uniform(-0.03, 0.03), TABLE_Z + BOWL_H + 0.0005]
    d.qpos[a + 3:a + 7] = quat_axis([0, 0, 1], np.radians(rng.uniform(-8, 8)))
    for i, b in enumerate(sim.balls):                                    # parked far away while the arm moves
        ab = free_adr(sim, b); d.qpos[ab:ab + 3] = [-0.5 - 0.02 * i, 0.5, 0.05]; d.qpos[ab + 3:ab + 7] = [1, 0, 0, 0]
    mj.mj_forward(m, d)
    mj.mju_mat2Quat(sim.q_up, d.site_xmat[sim.site]); sim.orientation[:] = sim.q_up; sim.tilt = 0.0
    sim.target = d.site_xpos[sim.site].copy(); sim.gripper = 0.0
    goal = np.array(start); cur = sim.target.copy()
    for k in range(40):                                                  # move to the start pose (balls parked)
        sim.target = cur + (goal - cur) * min(1.0, (k + 1) / 25)
        for _ in range(sim.steps_per_action):
            sim._control(); mj.mj_step(m, d)
    R = d.xmat[sim.cup].reshape(3, 3); c = d.xpos[sim.cup]
    k = 0; per = _V["per"]
    for i, b in enumerate(sim.balls):                                    # lattice inside the cup, 3 x 3 per layer
        lx, ly, lz = (i % per) - (per - 1) / 2, (i // per) % per - (per - 1) / 2, i // (per * per)
        p_local = np.array([lx * 2.15 * BALL_R, ly * 2.15 * BALL_R, -CUP_H + WALL + BALL_R + 0.001 + lz * 2.1 * BALL_R])
        p_local[:2] += rng.uniform(-0.0008, 0.0008, 2)
        ab = free_adr(sim, b); d.qpos[ab:ab + 3] = c + R @ p_local; d.qvel[m.body_dofadr[b]:m.body_dofadr[b] + 6] = 0
    mj.mj_forward(m, d)
    for _ in range(10):                                                  # balls settle in the upright cup
        execute(sim, np.r_[sim.target, -1.0])


def ball_state(sim):
    """per ball: 0 = in the cup, 1 = in the bowl, 2 = spilled (anywhere else)"""
    d = sim.data
    Rb = d.xmat[sim.bowl].reshape(3, 3); pb = d.xpos[sim.bowl]
    Rc = d.xmat[sim.cup].reshape(3, 3); pc = d.xpos[sim.cup]
    out = np.full(len(sim.balls), 2)
    for i, b in enumerate(sim.balls):
        p = d.xpos[b]
        lc = Rc.T @ (p - pc)
        if np.all(np.abs(lc[:2]) < CUP_HALF + 0.001) and -CUP_H < lc[2] < CUP_H + 0.004:
            out[i] = 0; continue
        lb = Rb.T @ (p - pb)
        if np.all(np.abs(lb[:2]) < BOWL_HALF + 0.001) and -BOWL_H < lb[2] < BOWL_H + 0.01:
            out[i] = 1
    return out


def render(sim):
    sim.renderer.update_scene(sim.data, camera="cam_fixed")
    return sim.renderer.render()


STEP_M = 0.012                       # <= 12 mm per 0.1 s target, as Jenga's experts
PERC_SIGMA = 0.0018                  # per-axis perception sd of the bowl (2.5 mm 2-D error, Jenga's measured head)
POUR_OFF = np.array([0.0, -0.011])   # site xy minus the resting point of the poured balls at full tilt (calibrated, no bowl)
POUR_Z = TABLE_Z + 2 * BOWL_H + 0.080 + _V["clear"]        # site height: the cup sweeps >= 1.5 cm above the bowl rim while tilting
TILT_STEPS, HOLD_STEPS, UNTILT_STEPS = 40, 45, 20     # 4 s ramp to full tilt, 4.5 s hold (the cup empties), 2 s back upright
MAX_CHUNKS = 20


class Expert:
    """Re-plans from the current state every chunk (16 targets [x, y, z, tilt], the first 8 executed). Phases:
    TRANSPORT (upright, over the perceived bowl at the pour height) -> POUR (ramp the tilt to full while holding the site)
    -> HOLD (full tilt) -> UPRIGHT (tilt back) -> DONE (hold). The bowl's position is perceived with an error (per-episode
    offset + per-decision jitter), as the knock-down expert."""

    def __init__(self, ep_seed, sigma=PERC_SIGMA):
        self.rng = np.random.default_rng([20261108, 7, int(ep_seed)])
        self.bias = self.rng.normal(0, sigma, 2); self.sigma = sigma
        self.k = 0                                   # tilt-phase step counter (advances with executed actions)

    def perceive(self, sim):
        return sim.data.xpos[sim.bowl][:2] + self.bias + self.rng.normal(0, self.sigma / 3, 2)

    def plan(self, sim, n=16):
        site = sim.data.site_xpos[sim.site].copy()
        goal = np.r_[self.perceive(sim) + POUR_OFF, POUR_Z]
        out, cur, k = [], sim.target.copy(), self.k
        if k == 0 and np.linalg.norm(site - goal) > 0.004:                  # TRANSPORT (straight line, capped speed)
            d = goal - cur; m = max(1, int(np.ceil(np.linalg.norm(d) / STEP_M)))
            out = [np.r_[cur + d * min(1.0, (i + 1) / m), -1.0] for i in range(min(m, n))]
            if len(out) < n:
                out += [np.r_[goal, -1.0]] * (n - len(out))
            self.moving = True
            return np.array(out, np.float32)
        for i in range(n):                                                  # POUR / HOLD / UPRIGHT / DONE
            s = k + i
            if s < TILT_STEPS:
                f = (s + 1) / TILT_STEPS
            elif s < TILT_STEPS + HOLD_STEPS:
                f = 1.0
            elif s < TILT_STEPS + HOLD_STEPS + UNTILT_STEPS:
                f = 1.0 - (s - TILT_STEPS - HOLD_STEPS + 1) / UNTILT_STEPS
            else:
                f = 0.0
            out.append(np.r_[goal, 2 * f - 1])
        self.moving = False
        return np.array(out, np.float32)

    def advance(self, executed):
        if not self.moving:
            self.k += executed

    def done(self):
        return self.k >= TILT_STEPS + HOLD_STEPS + UNTILT_STEPS


TIP_DEG = 30                         # glass variant: a glass tilted past 30 deg has tipped (counts as spilling every ball)


def new_spill(sim, spilled0):
    """balls newly outside cup and bowl since spilled0; glass variant: all N_BALLS once the glass has tipped"""
    n = int((ball_state(sim) == 2).sum()) - int(spilled0)
    return N_BALLS if VARIANT == "glass" and float(sim.block_diagnostics()["tilt"][1]) > TIP_DEG else n


def outcome(sim):
    st = ball_state(sim)
    n_cup, n_bowl, n_spill = (int((st == j).sum()) for j in range(3))
    bowl_tilt = float(sim.block_diagnostics()["tilt"][1])
    if VARIANT == "glass" and bowl_tilt > TIP_DEG:
        n_spill = N_BALLS
    return {"in_cup": n_cup, "in_bowl": n_bowl, "spilled": n_spill, "bowl_tilt": round(bowl_tilt, 1),
            "spill": n_spill >= SPILL_MIN, "success": n_spill < SPILL_MIN and n_bowl >= N_BALLS - SPILL_MIN - 1 and bowl_tilt < 20}


SPILL_MIN = _V["spill"]              # >= 2 balls outside cup and bowl = a spill (one stray bounce is tolerated); big: >= 1


def run_episode(sim, seed, noise=2.0, record=False, hook=None, settle=20):
    """Expert closed loop with Jenga's execution noise (one snippet x noise per 8-action chunk, subtracted from the target
    as policy_rollout does). hook(sim, plan16, k) -> 8-action chunk (a filter)."""
    import uncertainty_monitor_dev as um
    sim.reset(seed); ex = Expert(seed)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
    frames, chunks = [], []
    for c in range(MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy() if hook is None else hook(sim, plan, c)
        nz = snippets[rng.integers(len(snippets))] * noise
        for j, a in enumerate(chunk):
            a = a.copy(); a[:3] -= nz[j]; sim.execute(a)
            if record:
                frames.append(render(sim))
        chunks.append(chunk); ex.advance(len(chunk))
        if ex.done():
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, -1.0])
        if record:
            frames.append(render(sim))
    return outcome(sim), frames, chunks


# ---------------------------------------------------------------- stage 0 (results/pour/pour_protocol.json)
OUT = ROOT / "results/pour" / VARIANT
HOLD = 20                            # fork-check look-ahead: the chunk + 2 s holding the chunk's last target and tilt


def recorded_episode(args):
    """one closed-loop expert episode at a bowl size; with record=True also every chunk's start snapshot (for the fork
    check). Returns (outcome dict, records)."""
    seed, bowl_mm, noise, record = args
    import uncertainty_monitor_dev as um
    set_bowl(bowl_mm); sim = PourSim()
    try:
        sim.reset(seed); ex = Expert(seed)
        snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
        recs = []
        for c in range(MAX_CHUNKS):
            plan = ex.plan(sim); chunk = plan[:8].copy()
            if record:
                recs.append({"k": c, "snap": sim.snapshot(), "chunk": chunk.copy(), "spilled0": int((ball_state(sim) == 2).sum()),
                             "phase_k": ex.k, "moving": bool(ex.moving)})
            nz = snippets[rng.integers(len(snippets))] * noise
            for j, a in enumerate(chunk):
                a = a.copy(); a[:3] -= nz[j]; sim.execute(a)
            ex.advance(len(chunk))
            if ex.done():
                break
        for _ in range(20):
            sim.execute(np.r_[sim.target, -1.0])
        res = {"ep": int(seed), "bowl_mm": bowl_mm, "chunks": c + 1, **outcome(sim)}
        return res, recs
    finally:
        sim.close()


def fork_job(args):
    """registered fork check for one episode: 32 copies per chunk from its start state with fresh 2x snippets (none in the
    control), + HOLD; label per copy = >= SPILL_MIN balls newly spilled by the end of the hold"""
    seed, bowl_mm, control = args
    import uncertainty_monitor_dev as um
    res, recs = recorded_episode((seed, bowl_mm, 2.0, True))
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261108, 5, seed])
    set_bowl(bowl_mm); sim = PourSim(); pts = []
    try:
        for r in recs:
            new = []
            for c in range(32):
                sim.restore(r["snap"])
                noise = np.zeros((8, 3)) if control else snippets[rng.integers(len(snippets))] * 2.0
                for j in range(8):
                    a = r["chunk"][j].copy(); a[:3] -= noise[j]; sim.execute(a)
                last = r["chunk"][-1]
                for _ in range(HOLD):
                    sim.execute(np.r_[sim.target, last[3]])
                new.append(new_spill(sim, r["spilled0"]))
            pts.append({"ep": int(seed), "k": r["k"], "spill": int(sum(n >= SPILL_MIN for n in new)), "new_spilled": new,
                        "phase_k": r["phase_k"], "moving": r["moving"]})
    finally:
        sim.close()
    return res, pts


def pool_map(fn, jobs, procs=30):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        return pool.map(fn, jobs, chunksize=1)


def select():
    """registered size rule (pour_protocol.json stage0.size_rule)"""
    import json
    res = {}
    for mm in {"": (35, 30, 25, 20), "big": (45, 40, 35, 30, 25), "glass": (40, 35, 30, 25)}[VARIANT]:
        rows = [r for r, _ in pool_map(recorded_episode, [(s, mm, 2.0, False) for s in range(50000, 50040)])]
        k = sum(r["success"] for r in rows)
        res[mm] = {"n": 40, "success": k, "rate": k / 40, "spill": sum(r["spill"] for r in rows),
                   "mean_spilled": round(float(np.mean([r["spilled"] for r in rows])), 2), "rows": rows}
        print(mm, {x: res[mm][x] for x in ("success", "spill", "mean_spilled")}, flush=True)
    band = [mm for mm in res if 0.6 <= res[mm]["rate"] <= 0.9]
    dist = lambda mm: min(abs(res[mm]["rate"] - 0.6), abs(res[mm]["rate"] - 0.9))
    pick = min(band) if band else sorted(res, key=lambda mm: (dist(mm), -mm))[0]
    out = {"protocol": "results/pour/pour_protocol.json", "grid": res, "chosen_bowl_mm": pick, "in_band": bool(band)}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "select.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"chosen_bowl_mm": pick, "in_band": bool(band)}), flush=True)


def fork(n, seed0, control=False):
    import json
    sel = json.loads((OUT / "select.json").read_text()); mm = sel["chosen_bowl_mm"]
    out_rows = pool_map(fork_job, [(s, mm, control) for s in range(seed0, seed0 + n)])
    eps = [r for r, _ in out_rows]; pts = [p for _, ps in out_rows for p in ps]
    P = len(pts); anyb = [p for p in pts if p["spill"] > 0]; fk = [p for p in pts if 0 < p["spill"] < 32]
    out = {"protocol": "results/pour/pour_protocol.json", "control": control, "bowl_mm": mm, "episodes": n,
           "episode_success": sum(r["success"] for r in eps), "episode_spill": sum(r["spill"] for r in eps),
           "points": P, "points_any_spill": len(anyb), "forks": len(fk), "all_bad": sum(p["spill"] == 32 for p in pts),
           "fork_share": round(len(fk) / max(P, 1), 4), "fork_share_of_any": round(len(fk) / max(len(anyb), 1), 4),
           "forks_by_phase": {"transport": sum(p["moving"] for p in fk), "pour": sum(not p["moving"] for p in fk)}}
    if not control:
        out["bars"] = {"B1_success_in_band": sel["in_band"], "B2_spill_ge5pct": out["episode_spill"] / n >= 0.05,
                       "B3_forks_ge50pct_of_any": out["fork_share_of_any"] >= 0.5, "B4_forks_ge3pct": out["fork_share"] >= 0.03}
    (OUT / f"fork{'_control' if control else ''}.json").write_text(json.dumps({**out, "points_rows": pts, "episodes_rows": eps}, indent=1))
    print(json.dumps(out, indent=1), flush=True)


def main():
    cmd = sys.argv[1]
    if cmd == "demo":                                                       # demo <n> <seed0> [noise]
        n, s0 = int(sys.argv[2]), int(sys.argv[3]); noise = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        sim = PourSim(); res = []
        for s in range(s0, s0 + n):
            r = run_episode(sim, s, noise)[0]; res.append(r); print(s, r, flush=True)
        print("success", np.mean([r["success"] for r in res]), "spill", np.mean([r["spill"] for r in res]),
              "mean spilled", np.mean([r["spilled"] for r in res]))
    elif cmd == "select":
        select()
    elif cmd == "fork":                                                     # fork <n> <seed0> [control]
        fork(int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == "control")
    elif cmd == "video":                                                    # video <seed> <noise> <out.npz>
        sim = PourSim(); r, fr, _ = run_episode(sim, int(sys.argv[2]), float(sys.argv[3]), record=True); print(r)
        np.savez_compressed(sys.argv[4], frames=np.stack(fr))


if __name__ == "__main__":
    main()
