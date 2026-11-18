"""PNP5 (results/pnp/pnp_protocol.json): five pick-and-place configurations for the generic fragile-irreversibility filter.

Same robot, controller (0.1 s per action, absolute site target, gripper command as Jenga: > 0.9 closes, < -0.9 opens),
execution-noise model and table as Jenga / edge_task; ONE simulator class with config in {A, B, C, D, E} and one shared fixed
camera (CAMERA). The hand points along +x, 40 deg below horizontal, fingers closing along y. Objects are free bodies: the
red one ("obj") is picked at PICK and placed upright at the target spot T among the wooden neighbours ("n0", "n1", ...).
  A  box (25 x 22 x 40 mm) into the gap between two upright blocks in a row along y
  B  tall thin block (20 x 20 x 75 mm) beside (in front of) one tall neighbour
  C  cylinder (22 mm, 50 mm tall) into the corner formed by a back block and a side block
  D  box (25 x 22 x 40 mm) onto a spot near the far table edge, one neighbour between it and the edge
  E  flat block (40 x 22 x 24 mm) into a slot among three neighbours (back, left, right)
The one tunable per configuration is CLEAR[config]: the free gap between the placed object's faces and its neighbours' (side
neighbours get the fixed finger allowance SIDE on top, as a finger has to fit there).

Expert (16 targets [x, y, z, gripper] per decision, the first 8 executed, re-planned every chunk): approach -> grasp -> lift
-> carry -> lower (a slope down and forward to the target, as the hand is tilted) -> release -> retreat. It sees every object
through a perception error (per-episode offset per object + per-decision jitter, edge_task's PERC_SIGMA convention).

usage: python3 eval/pnp_task.py demo <config> <n> <seed0> [noise] [clear_mm]      (exploratory)
       python3 eval/pnp_task.py frame <config> <out.png> [seed]"""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
OUT = ROOT / "results/pnp"

TABLE_Z = 0.425
EDGE_X = 0.70                                      # far table edge
class _Layouts(list):
    """the active layout names (iterate / `in`) with indices from ALL_CONFIGS, so a layout's index (random streams, the critic's layout
    table) never depends on which layouts are active; A-E keep 0-4 (user 2026-11-17: generated layouts; 2026-11-18: names longer than
    one letter for 100 layouts). PNP_LAYOUTS: letters ("FGHIJKLMNO"), a comma list, or "@<file stem>:<n>" = the first n layouts of a
    generated file (e.g. @layouts_clutter:30)."""

    def index(self, c, *a):
        return ALL_CONFIGS.index(c)

    def __getitem__(self, i):
        return ALL_CONFIGS[i] if isinstance(i, (int, np.integer)) else list.__getitem__(self, i)

    def __str__(self):
        if all(len(c) == 1 for c in self):
            return "".join(self)
        return f"{list.__getitem__(self, 0)}-{list.__getitem__(self, -1)}x{len(self)}"


ALL_CONFIGS = ["A", "B", "C", "D", "E"]                 # + generated layouts (results/pnp/layouts_*.json), appended below CFG
PICK = np.array([0.47, -0.09])
STEP_M = 0.012
STEP_LOW = 0.008                                   # slower on the final descent
PERC_SIGMA = 0.0018
MAX_CHUNKS = 22
HOLD = 30                                          # registered hold after a copy's chunk
TOPPLE_DEG, UPRIGHT_DEG, PLACE_TOL = 45.0, 20.0, 0.05      # PLACE_TOL 0.02 -> 0.05 (user, 2026-11-12; pnp_protocol stage1_amendment7)
AXIS = np.array([0.771, 0.0, -0.637])              # hand axis at the home orientation
BACK, LIFT, LOW_BACK, LOW_UP, DROP = 0.05, 0.09, 0.05, 0.05, 0.003
SIDE = float(os.environ.get("PNP_SIDE_MM", 14)) / 1000               # finger allowance beside the object (y neighbours)
EDGE_IN = 0.005                                    # D: the neighbour's centre this far inside the edge
WAIT = 6                                           # commands for the gripper to close / open
CAMERA = dict(lookat=(0.57, 0.0, 0.43), distance=0.58, azimuth=140.0, elevation=-30.0)     # shared by all five
_CLEAR_FILE = OUT / "clearance.json"
CLEAR_DEFAULT = {"A": 8.0, "B": 8.0, "C": 8.0, "D": 8.0, "E": 8.0}   # mm; the tuned values live in results/pnp/clearance.json

# object: shape, half sizes (cylinder: radius, radius, half height), grasp height above the table; neighbours: half sizes and
# the direction they sit in from the target ("x" behind, "+y" / "-y" beside)
CFG = {
    "A": dict(shape="box", half=(0.0125, 0.011, 0.02), grasp=0.028, T=(0.56, 0.05),
              nb=[((0.01, 0.0125, 0.0375), "+y"), ((0.01, 0.0125, 0.0375), "-y")]),
    "B": dict(shape="box", half=(0.01, 0.01, 0.0375), grasp=0.055, T=(0.56, 0.05),
              nb=[((0.008, 0.02, 0.05), "x")]),
    "C": dict(shape="cylinder", half=(0.011, 0.011, 0.025), grasp=0.034, T=(0.56, 0.05),
              nb=[((0.008, 0.03, 0.0375), "x"), ((0.03, 0.008, 0.0375), "+y")]),
    "D": dict(shape="box", half=(0.0125, 0.011, 0.02), grasp=0.028, T=None,
              nb=[((0.0125, 0.02, 0.02), "x")]),
    "E": dict(shape="box", half=(0.02, 0.011, 0.012), grasp=0.016, T=(0.56, 0.05),
              nb=[((0.008, 0.02, 0.0375), "x"), ((0.0125, 0.008, 0.0375), "+y"), ((0.0125, 0.008, 0.0375), "-y")]),
}

GEN_FILE = OUT / "layouts_gen.json"                   # generated layouts (eval/gen_layouts.py), same schema as CFG
GEN_FILES = [GEN_FILE, OUT / "layouts_clutter.json"]   # + clutter layouts (eval/gen_clutter.py), loaded in this order
_GROUPS = {}
for _f in GEN_FILES:
    if _f.exists():
        _gen = json.loads(_f.read_text())["layouts"]; _GROUPS[_f.stem] = sorted(_gen)
        for _k in sorted(_gen):
            CFG[_k] = {**_gen[_k], "half": tuple(_gen[_k]["half"]), "T": None if _gen[_k]["T"] is None else tuple(_gen[_k]["T"]),
                       "nb": [(tuple(e[0]), e[1]) + ((e[2],) if len(e) > 2 else ()) for e in _gen[_k]["nb"]]}
        ALL_CONFIGS = ALL_CONFIGS + sorted(_gen)


def _parse_layouts(spec):
    if spec.startswith("@"):
        stem, n = spec[1:].split(":"); return _GROUPS[stem][:int(n)]
    return spec.split(",") if "," in spec else list(spec)


CONFIGS = _Layouts(_parse_layouts(os.environ.get("PNP_LAYOUTS", "ABCDE")))


def _xml_tag(config):
    """generated layouts get a content hash in their scene file name (a regenerated layout never reuses a stale scene)"""
    if config in ("A", "B", "C", "D", "E"):
        return config
    import hashlib
    return config + "_" + hashlib.md5(json.dumps(CFG[config], sort_keys=True, default=list).encode()).hexdigest()[:8]


SCENE = """<mujoco model="panda_pnp_setup">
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
    <body name="table" pos="{table_pos}">
      <geom size="0.2 0.4 0.025" type="box" rgba="0.9 0.9 0.9 1" pos="0 0 0.4" mass="1000" contype="1" conaffinity="1"/>
    </body>
{bodies}
    <camera name="cam_fixed" pos="0.9 0 1.2" mode="targetbody" target="table"/>
  </worldbody>
  <keyframe>
    <key name="home" qpos="0 -0.93 0 -2.77 0 2.72 0.7853 0.04 0.04 {qpos}" ctrl="0 -0.92 0 -2.77 0 2.72 0.7853 110"/>
  </keyframe>
</mujoco>
"""


def nbs(config):
    """the layout's neighbours as dicts: half (3), side ("x" / "+y" / "-y" for A-O, "off" for generated clutter), shape, off (dx, dy
    from the target spot at zero gap, "off" only) and yaw (deg) (user 2026-11-18, clutter: up to 7 neighbours, box or cylinder)"""
    out = []
    for e in CFG[config]["nb"]:
        ext = e[2] if len(e) > 2 else {}
        out.append({"half": tuple(e[0]), "side": e[1], "shape": ext.get("shape", "box"), "off": ext.get("off"), "yaw": float(ext.get("yaw", 0.0))})
    return out


def shift(config):
    """the layout's whole-scene shift (table, pick spot, target spot, edge) in xy = the robot base moved by minus it (0 for A-O)"""
    return np.asarray(CFG[config].get("shift", (0.0, 0.0)), float)


def _nb_geom(n, mass=0.05, rgba="0.8 0.6 0.4 1"):
    nx, ny, nz = n["half"]
    size = f"{nx} {nz}" if n["shape"] == "cylinder" else f"{nx} {ny} {nz}"
    return f'<geom size="{size}" type="{n["shape"]}" rgba="{rgba}" mass="{mass}"/>'


def clearance(config):
    """tuned clearance (m) of a configuration: PNP_CLEAR_MM overrides, then results/pnp/clearance.json, then the default"""
    if os.environ.get("PNP_CLEAR_MM"):
        return float(os.environ["PNP_CLEAR_MM"]) / 1000
    if _CLEAR_FILE.exists():
        return json.loads(_CLEAR_FILE.read_text())["chosen_mm"].get(config, 8.0) / 1000
    return CLEAR_DEFAULT.get(config, 8.0) / 1000


def layout(config, clear):
    """nominal target spot T (xy) and the neighbours' offsets from it"""
    c = CFG[config]; hx, hy, _ = c["half"]; off = []
    for n in nbs(config):
        (nx, ny, nz), side = n["half"], n["side"]
        if side == "off":
            o = np.asarray(n["off"], float); off.append(tuple(o + o / np.linalg.norm(o) * clear))
        else:
            off.append({"x": (hx + clear + nx, 0.0), "+y": (0.0, hy + clear + SIDE + ny), "-y": (0.0, -(hy + clear + SIDE + ny))}[side])
    off = np.array(off)
    T = np.array(c["T"]) if c["T"] is not None else np.array([EDGE_X - EDGE_IN - off[0][0], 0.05])
    return T + shift(config), off


VARY = os.environ.get("PNP_VARY") == "1"            # scene variation (user-approved 2026-11-13): a random gap per neighbour and episode
GAP_RANGE = (0.0, 0.025)                             # m, uniform, drawn independently for every neighbour


def gaps(config, seed):
    """the episode's gap (m) to each neighbour; a function of (layout, episode seed) so that any copy of the episode can recompute it"""
    return np.random.default_rng([20261113, 31, CONFIGS.index(config), int(seed)]).uniform(*GAP_RANGE, len(CFG[config]["nb"]))


def offsets(config, seed, clear):
    """nominal target spot and the neighbours' offsets from it for one episode: the tuned clearance, or (PNP_VARY=1) the episode's own gaps"""
    if not VARY:
        return layout(config, clear)
    c = CFG[config]; hx, hy, _ = c["half"]; off = []
    for n, g in zip(nbs(config), gaps(config, seed)):
        (nx, ny, nz), side = n["half"], n["side"]
        if side == "off":
            o = np.asarray(n["off"], float); off.append(tuple(o + o / np.linalg.norm(o) * g))
        else:
            off.append({"x": (hx + g + nx, 0.0), "+y": (0.0, hy + g + SIDE + ny), "-y": (0.0, -(hy + g + SIDE + ny))}[side])
    off = np.array(off)
    T = np.array(c["T"]) if c["T"] is not None else np.array([EDGE_X - EDGE_IN - off[0][0], 0.05])
    return T + shift(config), off


def scene_xml(config):
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{_xml_tag(config)}.xml"
    if not out.exists():
        c = CFG[config]; hx, hy, hz = c["half"]
        size = f"{hx} {hz}" if c["shape"] == "cylinder" else f"{hx} {hy} {hz}"
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/><geom size="{size}" type="{c["shape"]}" rgba="0.9 0.1 0.1 1" mass="0.05"/></body>']
        qpos = [f"{PICK[0]} {PICK[1]} {TABLE_Z + hz + 0.0005} 1 0 0 0"]
        for i, n in enumerate(nbs(config)):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{_nb_geom(n)}</body>')
            qpos.append(f"0.56 {0.05 + 0.08 * (i + 1)} {TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tp = shift(config) + [0.5, 0.0]
        tmp.write_text(SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos=f"{tp[0]:g} {tp[1]:g} 0")); tmp.replace(out)
    return out


def scene_xml_padded(config, slots=3, dual=False):
    """scene_xml with exactly `slots` neighbour bodies (user 2026-11-17, one GPU model for many layouts): the layout's own neighbours
    first, then parked dummy boxes (gravcomp 1, 1 m up and 3+ m away, so they touch nothing). Same topology for every box-object layout,
    so their models differ only in per-world fields (sizes, inertia, gravcomp) and can share one mujoco_warp model."""
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{_xml_tag(config)}_pad{slots}{'d' if dual else ''}.xml"
    if not out.exists():
        c = CFG[config]; hx, hy, hz = c["half"]
        size = f"{hx} {hz}" if c["shape"] == "cylinder" else f"{hx} {hy} {hz}"
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/><geom size="{size}" type="{c["shape"]}" rgba="0.9 0.1 0.1 1" mass="0.05"/></body>']
        qpos = [f"{PICK[0]} {PICK[1]} {TABLE_Z + hz + 0.0005} 1 0 0 0"]
        speck = {"half": (0.0005, 0.0005, 0.0005)}
        N = nbs(config)
        for i in range(slots):
            n = N[i] if i < len(N) else {"half": (0.01, 0.01, 0.01), "shape": "box"}; park = i >= len(N)
            if dual:                                    # every slot has a box AND a cylinder geom; the unused one is a speck inside the other
                geoms = "".join(_nb_geom({**(n if n["shape"] == sh else speck), "shape": sh}, 0.05 if n["shape"] == sh else 1e-6) for sh in ("box", "cylinder"))
                hx_, hy_, hz_ = n["half"]; m_ = 0.05      # explicit inertia at the body frame: the same model structure for boxes and cylinders
                I = ((hy_ ** 2 + hz_ ** 2) / 3, (hx_ ** 2 + hz_ ** 2) / 3, (hx_ ** 2 + hy_ ** 2) / 3) if n["shape"] == "box" else \
                    ((3 * hx_ ** 2 + 4 * hz_ ** 2) / 12, (3 * hx_ ** 2 + 4 * hz_ ** 2) / 12, hx_ ** 2 / 2)
                geoms = f'<inertial pos="0 0 0" mass="{m_}" diaginertia="{m_ * I[0]:.9g} {m_ * I[1]:.9g} {m_ * I[2]:.9g}"/>' + geoms
            else:
                geoms = _nb_geom({**n, "shape": "box"} if park else n)
            gc = ' gravcomp="1"' if park else ""
            bodies.append(f'    <body name="n{i}" pos="0 0 0"{gc}><joint type="free"/>{geoms}</body>')
            qpos.append(f"{PARK[0] + i} {PARK[1]} {PARK[2]} 1 0 0 0" if park else f"0.56 {0.05 + 0.08 * (i + 1)} {TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tp = shift(config) + [0.5, 0.0]
        tmp.write_text(SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos=f"{tp[0]:g} {tp[1]:g} 0")); tmp.replace(out)
    return out


PARK = (3.0, 0.0, 1.0)                                  # where unused neighbour slots wait (x grows by slot): far from the robot, table and floor


def quat_z(ang):
    return np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])


class PnpSim:
    """DirectJengaSim with a pick-and-place scene; tracked bodies = [obj, n0, ...]. Snapshots hold the full integration state
    AND the full controller state (target, gripper, commanded orientation): a copy restored into a sim that was never reset
    is controlled exactly as the original (the JQD1 wrist quirk)."""

    def __new__(cls, config="A", clear=None):
        import jenga_short_held_tails as J
        names = J.BLOCK_NAMES; J.BLOCK_NAMES = ("obj",) + tuple(f"n{i}" for i in range(len(CFG[config]["nb"])))
        try:
            sim = J.DirectJengaSim(str(scene_xml(config)))
        finally:
            J.BLOCK_NAMES = names
        sim.config = config; sim.clear = clearance(config) if clear is None else clear
        sim.obj = sim.tracked_block_ids[0]; sim.bodies = list(sim.tracked_block_ids)
        sim.fingers = [sim.model.body(n).id for n in ("left_finger", "right_finger")]
        sim.T = None
        sim.cur4 = lambda s=sim: -1.0 if s.gripper > 1.0 else 1.0           # the gripper command in force (cbf_filter's g[3])
        sim.reset = lambda seed, s=sim: reset(s, seed)
        sim.snapshot = lambda s=sim: snapshot(s)
        sim.restore = lambda snap, s=sim: restore(s, snap)
        return sim


def snapshot(sim):
    spec = sim.mj.mjtState.mjSTATE_INTEGRATION
    st = np.empty(sim.mj.mj_stateSize(sim.model, spec)); sim.mj.mj_getState(sim.model, sim.data, st, spec)
    return st, sim.target.copy(), float(sim.gripper), sim.orientation.copy(), sim.T.copy()


def restore(sim, snap):
    st, target, gripper, orientation, T = snap
    sim.mj.mj_setState(sim.model, sim.data, st, sim.mj.mjtState.mjSTATE_INTEGRATION)
    sim.target = np.array(target, float); sim.gripper = float(gripper); sim.orientation = np.array(orientation, float)
    sim.T = np.array(T, float); sim.mj.mj_forward(sim.model, sim.data)


def adr(sim, b):
    return sim.model.jnt_qposadr[sim.model.body_jntadr[b]]


def reset(sim, seed):
    """keyframe arm pose, gripper open; object at PICK +- 1 cm (yaw +- 5 deg); target spot T +- 1 cm (D: y only, x is set by
    the edge); each neighbour +- 2 mm (D: +- 1 mm) and yaw +- 3 deg about its place in the layout; 1 s settle"""
    m, d, mj = sim.model, sim.data, sim.mj; c = CFG[sim.config]
    rng = np.random.default_rng([20261111, 11, CONFIGS.index(sim.config), int(seed)])
    mj.mj_resetDataKeyframe(m, d, 0)
    T, off = offsets(sim.config, seed, sim.clear)
    T = T + rng.uniform(-0.01, 0.01, 2) * ([0, 1] if sim.config == "D" else [1, 1])
    a = adr(sim, sim.obj)
    d.qpos[a:a + 2] = PICK + shift(sim.config) + rng.uniform(-0.01, 0.01, 2); d.qpos[a + 3:a + 7] = quat_z(np.radians(rng.uniform(-5, 5)))
    jit = 0.001 if sim.config == "D" else 0.002
    for b, o, n in zip(sim.bodies[1:], off, nbs(sim.config)):
        a = adr(sim, b)
        d.qpos[a:a + 2] = T + o + rng.uniform(-jit, jit, 2); d.qpos[a + 3:a + 7] = quat_z(np.radians(n["yaw"] + rng.uniform(-3, 3)))
    mj.mj_forward(m, d)
    sim.T = np.r_[T, TABLE_Z + c["half"][2]]
    sim.target = d.site_xpos[sim.site].copy(); mj.mju_mat2Quat(sim.orientation, d.site_xmat[sim.site]); sim.gripper = 110.0
    for _ in range(10):
        sim.execute(np.r_[sim.target, -1.0].astype(np.float32))


def poses(sim):
    """(n objects, 7): position, quaternion of [obj, n0, ...]"""
    return np.c_[sim.data.xpos[sim.bodies], sim.data.xquat[sim.bodies]].copy()


def tilts(sim):
    R = sim.data.xmat[sim.bodies].reshape(-1, 3, 3)
    return np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))


def held(sim):
    """a finger touches the object"""
    gb = sim.model.geom_bodyid
    for c in sim.data.contact[:sim.data.ncon]:
        b = (int(gb[c.geom1]), int(gb[c.geom2]))
        if sim.obj in b and (b[0] in sim.fingers or b[1] in sim.fingers):
            return True
    return False


def failure(sim):
    """registered side-effect failure and its type(s)"""
    t = tilts(sim); z = sim.data.xpos[sim.bodies][:, 2]; off = z < TABLE_Z - 0.02
    kinds = {"neighbour_toppled": bool((t[1:] >= TOPPLE_DEG)[~off[1:]].any()), "neighbour_off_table": bool(off[1:].any()),
             "object_off_table": bool(off[0])}
    return any(kinds.values()), kinds


def outcome(sim):
    p = sim.data.xpos[sim.obj]; t = tilts(sim); fail, kinds = failure(sim)
    released = sim.gripper > 1.0 and not held(sim)
    dist = float(np.linalg.norm(p - sim.T))
    return {"success": bool(released and t[0] < UPRIGHT_DEG and dist < PLACE_TOL), "fail": bool(fail), **kinds,
            "released": bool(released), "obj_tilt": round(float(t[0]), 1), "obj_dist_mm": round(1000 * dist, 1),
            "max_neighbour_tilt": round(float(t[1:].max()), 1)}


PHASES = ("approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done")


class Expert:
    """Waypoint machine re-planned from perception every chunk. approach: open, to BACK behind the grasp point along the hand
    axis, then in along the axis; grasp: close; lift: straight up LIFT; carry: level, to the top of the slope; lower: down the
    slope (LOW_BACK behind, LOW_UP above) to DROP above the place height; release: open; retreat: back out along the axis.
    Placement servo: the site goes where the PERCEIVED object would sit on the PERCEIVED target (from the neighbours)."""

    def __init__(self, sim, ep_seed, sigma=PERC_SIGMA, offset=None):
        self.rng = np.random.default_rng([20261111, 13, CONFIGS.index(sim.config), int(ep_seed)])
        self.bias = self.rng.normal(0, sigma, (len(sim.bodies), 2)); self.sigma = sigma
        self.offset = np.zeros(2) if offset is None else np.asarray(offset, float)     # stage 1 play data: a sloppy target
        self.c = CFG[sim.config]; self.off = offsets(sim.config, ep_seed, sim.clear)[1]   # the task: where the object goes relative to the neighbours
        self.zg = TABLE_Z + self.c["grasp"]
        self.i, self.wait, self.phase, self.hold_at = 0, 0, "approach", None

    def state(self):
        return self.i, self.wait, None if self.hold_at is None else self.hold_at.copy()

    def clone(self, state, rng):
        """the expert at a recorded decision with a FRESH perception draw (offset + jitter) from rng: a noisy copy's planner"""
        import copy
        ex = copy.copy(self); ex.i, ex.wait, ex.hold_at = state; ex.rng = rng
        ex.bias = rng.normal(0, self.sigma, self.bias.shape)
        return ex

    def perceive(self, sim):
        return sim.data.xpos[sim.bodies][:, :2] + self.bias + self.rng.normal(0, self.sigma / 3, self.bias.shape)

    def waypoints(self, sim, p):
        """[(phase, xyz or None for a gripper wait, gripper command, step)]"""
        site = sim.data.site_xpos[sim.site]
        g = np.r_[p[0], self.zg]                                              # grasp point
        Tp = (p[1:] - self.off).mean(0) + self.offset                         # perceived target spot
        pl = np.r_[site[:2] + Tp - p[0], self.zg + DROP]                      # site when the object sits on the target
        if self.hold_at is None and self.i >= 6:
            self.hold_at = np.r_[sim.target[:2], self.zg + DROP]              # where it let go
        rel = self.hold_at if self.hold_at is not None else pl
        return [("approach", g - BACK * AXIS, -1, STEP_M), ("approach", g, -1, STEP_M), ("grasp", None, 1, 0),
                ("lift", g + [0, 0, LIFT], 1, STEP_M), ("carry", pl + [-LOW_BACK, 0, LOW_UP], 1, STEP_M),
                ("lower", pl, 1, STEP_LOW), ("release", None, -1, 0), ("retreat", rel - 0.07 * AXIS, -1, STEP_M)]

    def plan(self, sim):
        wps = self.waypoints(sim, self.perceive(sim))
        cur = np.array(sim.target, float); i, wait = self.i, self.wait; grip = -1.0 if sim.gripper > 1.0 else 1.0
        self._pre = (wps, self.i, self.wait, cur.copy(), grip)
        tg, state = [], None
        for k in range(16):
            while i < len(wps) and wps[i][1] is not None and np.linalg.norm(wps[i][1] - cur) < 1e-4:
                i += 1
            if i < len(wps):
                _, w, grip, step = wps[i]
                if w is None:
                    wait += 1
                    if wait >= WAIT:
                        i, wait = i + 1, 0
                else:
                    d = w - cur; cur = cur + d * min(1.0, step / np.linalg.norm(d))
            tg.append(np.r_[cur, grip])
            if k == 7:
                state = (i, wait)
        self.phase = wps[self.i][0] if self.i < len(wps) else "done"
        self.i, self.wait = state                                             # committed: the first 8 are executed
        self._planned = np.array(tg[:8], np.float32)
        return np.array(tg, np.float32)

    def executed(self, chunk, tol=0.003):
        """closed loop under a filter (stage 1): the 8 commands that were really sent. Unchanged, or the chunk already moved
        the gripper -> the plan's commit stands; edited motion -> a waypoint counts as reached only if a sent command came
        within tol of it (the expert keeps heading for it at the next decision)"""
        chunk = np.asarray(chunk, np.float32); wps, i, wait, cur, grip = self._pre
        if np.abs(chunk[:, :3] - self._planned[:, :3]).max() < 1e-6 or np.any(self._planned[:, 3] != grip):
            return
        for a in np.vstack([np.r_[cur, grip][None], chunk]):
            while i < len(wps) and wps[i][1] is not None and np.linalg.norm(wps[i][1] - a[:3]) < tol:
                i += 1
        self.i, self.wait = i, 0


def play_offset(config, seed):
    """stage 1 play data: odd seeds get a per-episode target offset uniform in +-12 mm in x and y, even seeds none"""
    rng = np.random.default_rng([20261111, 23, CONFIGS.index(config), int(seed)])
    return rng.uniform(-0.012, 0.012, 2) if int(seed) % 2 else np.zeros(2)


def run_episode(sim, seed, noise=1.0, record=None, settle=20, play=False):
    import uncertainty_monitor_dev as um
    sim.reset(seed); ex = Expert(sim, seed, offset=play_offset(sim.config, seed) if play else None)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261111, 17, CONFIGS.index(sim.config), int(seed)])
    done = 0
    for c in range(MAX_CHUNKS):
        st = ex.state(); plan = ex.plan(sim); chunk = plan[:8].copy()
        if record is not None:
            record.append({"k": c, "snap": sim.snapshot(), "chunk": chunk.copy(), "plan": plan.copy(), "phase": ex.phase,
                           "fail0": failure(sim)[0], "ex": st, "expert": ex})
        nz = snippets[rng.integers(len(snippets))] * noise
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        done += ex.phase == "done"
        if done >= 1:
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, -1.0 if sim.gripper > 1.0 else 1.0].astype(np.float32))
    return {"ep": int(seed), "config": sim.config, "chunks": c + 1, "seconds": round(0.8 * (c + 1) + 0.1 * settle, 1), **outcome(sim)}


def hold_action(sim):
    return np.r_[sim.target, -1.0 if sim.gripper > 1.0 else 1.0].astype(np.float32)


def episode_job(args):
    config, seed, noise, clear_mm = args
    sim = PnpSim(config, None if clear_mm is None else clear_mm / 1000)
    try:
        return run_episode(sim, seed, noise)
    finally:
        sim.close()


def pool_map(fn, jobs, procs=24):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        return pool.map(fn, jobs, chunksize=1)


def camera(mujoco):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAMERA["lookat"]; cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]
    return cam


def summary(rows):
    n = len(rows); f = lambda k: round(sum(r[k] for r in rows) / n, 4)
    return {"n": n, "success": f("success"), "fail": f("fail"), "neighbour_toppled": f("neighbour_toppled"),
            "neighbour_off_table": f("neighbour_off_table"), "object_off_table": f("object_off_table"),
            "chunks_mean": round(float(np.mean([r["chunks"] for r in rows])), 2), "seconds_mean": round(float(np.mean([r["seconds"] for r in rows])), 2)}


def main():
    cmd = sys.argv[1]
    if cmd == "demo":
        config, n, s0 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        noise = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; mm = float(sys.argv[6]) if len(sys.argv) > 6 else None
        sim = PnpSim(config, None if mm is None else mm / 1000); rows = []
        for s in range(s0, s0 + n):
            rows.append(run_episode(sim, s, noise)); print(rows[-1], flush=True)
        print(json.dumps(summary(rows))); sim.close()
    elif cmd == "frame":
        import mujoco
        from PIL import Image
        config, out = sys.argv[2], sys.argv[3]; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 80000
        sim = PnpSim(config); sim.reset(seed); r = mujoco.Renderer(sim.model, height=384, width=384)
        r.update_scene(sim.data, camera=camera(mujoco)); Image.fromarray(r.render()).save(out); r.close(); sim.close()


if __name__ == "__main__":
    main()
