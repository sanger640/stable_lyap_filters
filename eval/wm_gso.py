"""World model v2: hand pose in the state + synthetic near-miss bundles with GSO meshes (pnp_protocol state_filter_v2 wm_gso;
user 2026-11-28: "add hand pose, and start with gso meshes, 50k to start"). Why: the replay check found that near failures the
world model's "0 of 8 copies fail" is wrong about half the time, and the side-by-side videos show a held object pushing neighbours
that the model lets pass through. Task-agnostic: random scenes, random hand moves, no task, no demonstrations, no failure labels
(the simulator's failure flag only chooses which bundles to keep, it is never a training target).
  probe            the 44 local GSO objects: extent, collision pieces, resting pose -> results/program_b/wm_gso/gso_objects.json
  speed [n]        build n random scenes, settle, time 100 commands each
  bundles <windows> <procs> <split> <seed> <out.npz>   near-miss bundles (split train / held_out)
  play [procs]     re-record C10g's generic play (wm_play_data: c000-c009, seeds 110000-110199) with state v2 + descriptors
usage (play): PNP_NOBJ=8 PNP_VARY=1 GP_STOP_AT_FAIL=1 PNP_LAYOUTS=@layouts_clutter:10 python3 eval/wm_gso.py play 8
usage: PNP_NOBJ=8 python3 eval/wm_gso.py probe|speed"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
GSO = ROOT / "external/gso"
OUT = ROOT / "results/program_b/wm_gso"
N_HELD = 10                                             # GSO objects never used in training (generalisation test)


def pieces(name):
    d = GSO / name
    return [str(d / f"model_collision_{i}.obj") for i in range(64) if (d / f"model_collision_{i}.obj").exists()]


def _obj_xml(name, scale=1.0, quat=(1, 0, 0, 0), density=500.0, body_pos=(0, 0, 0.3)):
    q = " ".join(f"{v:.6g}" for v in quat); s = f"{scale:.6g} {scale:.6g} {scale:.6g}"
    assets = "".join(f'<mesh name="{name}_c{i}" file="{p}" scale="{s}"/>' for i, p in enumerate(pieces(name)))
    geoms = "".join(f'<geom type="mesh" mesh="{name}_c{i}" quat="{q}" density="{density:.6g}"/>' for i in range(len(pieces(name))))
    return assets, geoms


# ------------------------------------------------------------------------------------------------ scenes
FOOT = (0.025, 0.07)                                    # per-scene scale: the object's larger footprint side, m (gripper opens 8 cm)
H_MAX = 0.12                                            # and its height at most this
MASS = (0.03, 0.30)                                     # kg, log-uniform
FRIC = (0.5, 1.2)                                       # sliding friction
N_OBJ = (2, 8)
REGION = ((0.40, 0.69), (-0.22, 0.22))                  # object centres (x up to the far table edge 0.70 minus the footprint)
GAP = (0.0, 0.03)                                       # free gap between footprints when placed; a third of scenes use (0, 5 mm)


def objects():
    return json.loads((OUT / "gso_objects.json").read_text())


def sample_scene(rng, split="train"):
    """-> spec: list of objects {name, scale, mass, fric, xy, yaw, r (footprint radius), h}"""
    G = objects(); names = G[split]; n = int(rng.integers(N_OBJ[0], N_OBJ[1] + 1)); tight = rng.random() < 1 / 3; spec = []
    for _ in range(200):
        if len(spec) == n:
            break
        nm = names[int(rng.integers(len(names)))]; ex = np.asarray(G["objects"][nm]["extent_rest_m"])
        sc = min(rng.uniform(*FOOT) / max(ex[0], ex[1]), H_MAX / ex[2]); r = 0.5 * float(np.hypot(ex[0], ex[1])) * sc
        gap = rng.uniform(0, 0.005) if tight else rng.uniform(*GAP)
        if spec and rng.random() < 0.8:                  # next to an object already placed (clusters)
            o = spec[int(rng.integers(len(spec)))]; ang = rng.uniform(0, 2 * np.pi); xy = np.asarray(o["xy"]) + (o["r"] + r + gap) * np.array([np.cos(ang), np.sin(ang)])
        else:
            xy = np.array([rng.uniform(*REGION[0]), rng.uniform(*REGION[1])])
        if not (REGION[0][0] - 0.05 <= xy[0] <= 0.70 - 0.3 * r and REGION[1][0] <= xy[1] <= REGION[1][1]):
            continue
        if any(np.linalg.norm(xy - np.asarray(o["xy"])) < o["r"] + r + 0.5 * gap for o in spec):
            continue
        spec.append({"name": nm, "scale": float(sc), "mass": float(np.exp(rng.uniform(*np.log(MASS)))), "fric": float(rng.uniform(*FRIC)),
                     "xy": [float(xy[0]), float(xy[1])], "yaw": float(rng.uniform(0, 2 * np.pi)), "r": r, "h": float(ex[2] * sc)})
    return spec


def scene_xml(spec, tag):
    """write the scene next to panda.xml (the include); -> path"""
    import tempfile
    import pnp_task as P
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent; G = objects()["objects"]
    assets, bodies, qpos = [], [], []
    for i, o in enumerate(spec):
        vol = G[o["name"]]["mass_kg_at_500"] / 500.0 * o["scale"] ** 3; dens = o["mass"] / vol
        a, g = _obj_xml(o["name"], o["scale"], density=dens); a = a.replace('name="', f'name="o{i}_'); g = g.replace('mesh="', f'mesh="o{i}_')
        g = g.replace('<geom ', f'<geom friction="{o["fric"]:.4g} 0.005 0.0001" rgba="{0.3 + 0.6 * ((i * 0.37) % 1):.2f} {0.5 + 0.4 * ((i * 0.61) % 1):.2f} 0.4 1" ')
        assets.append(a); bodies.append(f'    <body name="g{i}" pos="0 0 0"><joint type="free"/>{g}</body>')
        q = (np.cos(o["yaw"] / 2), 0, 0, np.sin(o["yaw"] / 2)); qpos.append(f'{o["xy"][0]:.5f} {o["xy"][1]:.5f} {P.TABLE_Z + 0.002:.5f} ' + " ".join(f"{v:.6f}" for v in q))
    xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos="0.5 0 0").replace("  <worldbody>", f"  <asset>{''.join(assets)}</asset>\n  <worldbody>", 1)
    out = base / f"gso_{tag}_{os.getpid()}.xml"; out.write_text(xml)
    return out


class _Sim:
    pass


def gso_sim(spec, tag="s"):
    """a pick-and-place-style simulator (robot, controller, table as PnpSim) with the spec's GSO objects; no renderers"""
    import jenga_short_held_tails as J
    import mujoco
    path = scene_xml(spec, tag)
    try:
        m = mujoco.MjModel.from_xml_path(str(path))
    finally:
        path.unlink()
    sim = J.DirectJengaSim.__new__(J.DirectJengaSim); sim.mj = mujoco; sim.model = m; sim.data = mujoco.MjData(m)
    sim.site = m.site("attachment_site").id; sim.bodies = [m.body(f"g{i}").id for i in range(len(spec))]; sim.tracked_block_ids = list(sim.bodies)
    sim.block_ids = sim.bodies[1:]; sim.table_id = m.body("table").id; sim.steps_per_action = int(round(0.1 / m.opt.timestep))
    sim.orientation = np.zeros(4); sim.target = np.zeros(3); sim.gripper = 110.0; sim.obj = sim.bodies[0]; sim.T = np.zeros(3); sim.config = "gso"
    sim.fingers = [m.body(n).id for n in ("left_finger", "right_finger")]; sim.spec = spec
    return sim


def settle(sim):
    """keyframe arm, objects as placed, 1 s settle with the hand still -> True if every object is at rest and upright"""
    import pnp_task as P
    m, d, mj = sim.model, sim.data, sim.mj
    mj.mj_resetDataKeyframe(m, d, 0); mj.mj_forward(m, d)
    sim.target = d.site_xpos[sim.site].copy(); mj.mju_mat2Quat(sim.orientation, d.site_xmat[sim.site]); sim.gripper = 110.0
    for _ in range(10):
        sim.execute(np.r_[sim.target, -1.0].astype(np.float32))
    v = max(float(np.linalg.norm(d.qvel[m.jnt_dofadr[m.body_jntadr[b]]:m.jnt_dofadr[m.body_jntadr[b]] + 3])) for b in sim.bodies)
    return bool(v < 0.01 and (P.tilts(sim) < 5).all() and (d.xpos[sim.bodies][:, 2] > P.TABLE_Z - 0.01).all())


def speed(n=5):
    import time
    rng = np.random.default_rng(1); ok = 0
    for i in range(n):
        spec = sample_scene(rng); t0 = time.time(); sim = gso_sim(spec); t1 = time.time(); good = settle(sim); t2 = time.time()
        for _ in range(100):
            sim.execute(np.r_[sim.target + rng.normal(0, 0.005, 3), -1.0].astype(np.float32))
        t3 = time.time(); ok += good
        print(f"scene {i}: {len(spec)} objects, build {t1 - t0:.2f} s, settle ok {good} ({t2 - t1:.2f} s), 100 commands {t3 - t2:.2f} s, ncon {sim.data.ncon}", flush=True)
    print("settled", ok, "of", n)


# ------------------------------------------------------------------------------------------------ state v2, physical descriptors
NH = 11                                                 # hand part added to state v1: position 3, quaternion 4, linear velocity 3, finger opening 1


def state2(sim):
    """state v1 (pnp_sdata.state) + actual hand position, orientation (w >= 0), linear velocity (world), finger opening"""
    import pnp_sdata as SD
    m, d, mj = sim.model, sim.data, sim.mj
    q = np.zeros(4); mj.mju_mat2Quat(q, d.site_xmat[sim.site]); q = q if q[0] >= 0 else -q
    v = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, sim.site, v, 0)
    return np.r_[SD.state(sim), d.site_xpos[sim.site], q, v[3:], d.qpos[7] + d.qpos[8]].astype(np.float32)


NS = 13                                                 # per object: half-extents 3, box centre 3, COM 3 (body frame), mass 1, radius of gyration 1, friction 1, exists 1


def static2(sim):
    """(NOBJ, NS) per-object physical descriptors from the MuJoCo model (meshes and primitives alike), zero rows = padding"""
    import pnp_sdata as SD
    m = sim.model; out = np.zeros((SD.NOBJ, NS), np.float32)
    for n, b in enumerate(sim.bodies[:SD.NOBJ]):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]; R = np.zeros(9); sim.mj.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
            corners = c + h * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            pts = m.geom_pos[g] + corners @ R.T; lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        mass = float(m.body_mass[b]); gyr = float(np.sqrt(m.body_inertia[b].sum() / (2 * mass)))
        fr = float(m.geom_friction[m.body_geomadr[b]:m.body_geomadr[b] + m.body_geomnum[b], 0].max())
        out[n] = np.r_[(hi - lo) / 2, (hi + lo) / 2, m.body_ipos[b], mass, gyr, fr, 1.0]
    return out


def new_failures(sim, t0, z0):
    """objects that newly toppled (tilt crossed TOPPLE_DEG) or left the table since (t0 tilts, z0 heights)"""
    import pnp_task as P
    t = P.tilts(sim); z = sim.data.xpos[sim.bodies][:, 2]
    return ((t >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((z < P.TABLE_Z - 0.02) & (z0 >= P.TABLE_Z - 0.02))


# ------------------------------------------------------------------------------------------------ the hand-move agent (no task)
P_PLACE, P_PUSH = 0.45, 0.30                            # else sweep


class Agent:
    """waypoint follower, one command per call; primitives drawn at random from the current object positions"""

    def __init__(self, sim, rng):
        self.sim, self.r = sim, rng; self.wps, self.i, self.wait, self.shift = [], 0, 0, np.zeros(3); self.kind = None

    def _new(self):
        import pnp_task as P
        sim, r = self.sim, self.r; d = sim.data; pos = d.xpos[sim.bodies].copy(); n = len(sim.bodies); sp = sim.spec
        step, low = r.uniform(0.006, 0.020), r.uniform(0.004, 0.012); grip = -1.0 if sim.gripper > 1.0 else 1.0; self.i, self.wait = 0, 0
        u = r.random(); j = int(r.integers(n))
        if u < P_PLACE:
            self.kind = "place"; zg = P.TABLE_Z + float(np.clip(0.4 * sp[j]["h"], 0.012, 0.045)); g = np.r_[pos[j, :2], zg]
            v = r.random(); k = int(r.integers(n))
            if v < 0.6 and n > 1 and k != j:            # next to another object (near misses)
                ang = r.uniform(0, 2 * np.pi); tp = pos[k, :2] + (sp[k]["r"] + sp[j]["r"] + r.uniform(-0.6 * sp[k]["r"], 0.02)) * np.array([np.cos(ang), np.sin(ang)])   # may overlap: the held object presses into it
            elif v < 0.8:
                tp = np.array([0.70 - sp[j]["r"] * r.uniform(0.3, 1.2), r.uniform(-0.15, 0.15)])
            else:
                tp = np.array([r.uniform(*REGION[0]), r.uniform(*REGION[1])])
            pl = np.r_[tp, zg + P.DROP]
            self.wps = [(g - P.BACK * P.AXIS, -1, step), (g, -1, low), (None, 1, 0), (g + [0, 0, P.LIFT], 1, step),
                        (pl + [-P.LOW_BACK, 0, P.LOW_UP], 1, step), (pl, 1, low), (None, -1, 0), (pl - 0.07 * P.AXIS, -1, step)]
        elif u < P_PLACE + P_PUSH:
            self.kind = "push"; ang = r.uniform(0, 2 * np.pi); dv = np.array([np.cos(ang), np.sin(ang)]); rr = sp[j]["r"]
            z = P.TABLE_Z + r.uniform(0.01, min(1.5 * sp[j]["h"], 0.08))
            st = np.r_[pos[j, :2] - dv * (rr + 0.04), z]; en = np.r_[pos[j, :2] - dv * (rr * r.uniform(0.2, 1.0) - r.uniform(0.0, 0.03)), z]
            self.wps = [(st + [0, 0, 0.06], grip, step), (st, grip, low), (en, grip, low), (en + [0, 0, 0.08], grip, step)]
        else:
            self.kind = "sweep"; self.wps = [(np.r_[pos[int(r.integers(n)), :2] + r.uniform(-0.05, 0.05, 2), P.TABLE_Z + r.uniform(0.01, 0.12)], grip, step)
                                             for _ in range(3)]

    def next(self):
        """-> the next command [x, y, z, gripper]"""
        sim = self.sim; cur = np.array(sim.target, float)
        while True:
            if self.i >= len(self.wps):
                self._new()
            w, grip, step = self.wps[self.i]
            if w is None:
                self.wait += 1
                if self.wait >= 6:
                    self.i, self.wait = self.i + 1, 0
                return np.r_[cur, grip].astype(np.float32)
            w = w + self.shift; dd = w - cur; nd = float(np.linalg.norm(dd))
            if nd < 1e-4:
                self.i += 1; continue
            return np.r_[cur + dd * min(1.0, step / nd), grip].astype(np.float32)


# ------------------------------------------------------------------------------------------------ near-miss bundles
K, WIN = 6, 20                                          # variants per bundle, commands per window (2 s)
KEEP_UNIFORM = 0.25
EP_CMDS = 400                                           # commands per scene before a new one


def _offset(r):
    mag = np.exp(r.uniform(np.log(0.002), np.log(0.040))) if r.random() < 0.8 else r.uniform(0.040, 0.170)
    v = r.normal(size=3); v[2] *= 0.5; return v / np.linalg.norm(v) * mag


def _variant(sim, ag, snap, nz, kind, off):
    """run one variant from snap with a copy of the agent: kind 0 as planned, 1 edit-like (first 2 commands + off), 2 waypoints shifted"""
    import copy
    import pnp_task as P
    P.restore(sim, snap); a = copy.copy(ag); a.wps = list(ag.wps); a.r = np.random.default_rng(0); a.sim = sim
    if kind == 2:
        a.shift = np.r_[off[:2], 0.0]
    t0, z0 = P.tilts(sim).copy(), sim.data.xpos[sim.bodies][:, 2].copy(); xs = [state2(sim)]; us = []
    for c in range(WIN):
        u = a.next().copy()
        if kind == 1 and c < 2:
            u[:3] += off
        u[:3] -= nz[c]; us.append(u); sim.execute(u)
        if c % 2 == 1:
            xs.append(state2(sim))
    return np.stack(xs), np.stack(us), new_failures(sim, t0, z0)


def bundle_job(args):
    """one worker: scenes until `quota` windows are kept -> dict of arrays"""
    import uncertainty_monitor_dev as um
    import pnp_task as P
    import pnp_wm as W
    wid, quota, split, seed = args; r = np.random.default_rng([20261128, 41, seed, wid]); snips = np.load(um.BENCH)["snippets"]
    X, U, S, M = [], [], [], []; kept = 0; scene = 0; stats = {"bundles": 0, "mixed": 0, "scenes": 0, "rejected_scenes": 0}
    while kept < quota:
        spec = sample_scene(r, split); sim = gso_sim(spec, f"{wid}")
        if not settle(sim):
            stats["rejected_scenes"] += 1; continue
        scene += 1; stats["scenes"] += 1; st = static2(sim); ag = Agent(sim, r)
        for c in range(EP_CMDS):
            d = sim.data; hp = d.site_xpos[sim.site]; pos = d.xpos[sim.bodies]
            near = min(np.linalg.norm(pos[i, :2] - hp[:2]) - spec[i]["r"] for i in range(len(spec))) < 0.04 and hp[2] < P.TABLE_Z + 0.18
            if c % 10 == 5 and near and kept < quota:
                snap = P.snapshot(sim); nz = np.concatenate([snips[r.integers(len(snips))][:8] for _ in range(3)])[:WIN] * W.NOISE
                ag_state = (list(ag.wps), ag.i, ag.wait, ag.kind)
                res = [_variant(sim, ag, snap, nz, k, _offset(r)) for k in (0, 1, 1, 1, 2, 2)]
                f = np.array([bool(z[2].any()) for z in res]); stats["bundles"] += 1; mixed = 0 < f.sum() < K; stats["mixed"] += int(mixed)
                if mixed or r.random() < KEEP_UNIFORM:
                    for k, (x, u, nf) in enumerate(res):
                        X.append(x); U.append(u); S.append(st); M.append((scene, stats["bundles"], k, float(nf.any()), float(mixed), wid))
                    kept += K
                P.restore(sim, snap); ag.wps, ag.i, ag.wait, ag.kind = ag_state
            if c % 8 == 0:
                nzm = snips[r.integers(len(snips))] * W.NOISE
            u = ag.next().copy(); u[:3] -= nzm[c % 8]; sim.execute(u)
            t = P.tilts(sim); z = sim.data.xpos[sim.bodies][:, 2]
            if (t >= P.TOPPLE_DEG).any() or (z < P.TABLE_Z - 0.02).any():
                break
    return {"X": np.stack(X), "U": np.stack(U), "S": np.stack(S), "M": np.array(M), "stats": stats}


def bundles(total, procs, split, seed, out):
    import multiprocessing as mp
    import time
    t0 = time.time(); per = -(-total // procs // K) * K
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(bundle_job, [(w, per, split, seed) for w in range(procs)])
    D = {k: np.concatenate([r_[k] for r_ in res]) for k in ("X", "U", "S", "M")}; M = D["M"]
    np.savez(out, X=D["X"], U=D["U"], S=D["S"], scene=M[:, 0], bundle=M[:, 1], variant=M[:, 2], fail=M[:, 3], mixed=M[:, 4], worker=M[:, 5])
    st = {k: sum(r_["stats"][k] for r_ in res) for k in res[0]["stats"]}
    st.update(windows=int(len(M)), fail_share=round(float(M[:, 3].mean()), 4), mixed_window_share=round(float(M[:, 4].mean()), 4),
              mixed_bundle_share=round(st["mixed"] / max(st["bundles"], 1), 4), wall_s=round(time.time() - t0, 1))
    Path(str(out).replace(".npz", ".json")).write_text(json.dumps(st, indent=1)); print(json.dumps(st), flush=True)


PLAY = OUT / "play"


def play_job(args):
    import generic_play as G
    import pnp_task as P
    config, seed = args
    sim = P.PnpSim(config); S, A = [], []; ex0 = type(sim).execute

    def ex(a, _s=sim):
        if not S:
            S.append(state2(_s))
        r = ex0(_s, a); A.append(np.asarray(a, np.float32)[:4].copy()); S.append(state2(_s)); return r
    sim.execute = ex
    try:
        res = G.episode(sim, seed, float(os.environ.get("PNP_NOISE", 1.0)), [])
    finally:
        del sim.execute
    st = static2(sim); sim.renderer.close(); sim.segment_renderer.close()
    return config, seed, np.stack(S), np.stack(A), res, st


def play(procs):
    import multiprocessing as mp
    import time
    import pnp_task as P
    assert os.environ.get("GP_STOP_AT_FAIL") == "1" and os.environ.get("PNP_NOBJ") == "8" and os.environ.get("PNP_VARY") == "1"
    PLAY.mkdir(parents=True, exist_ok=True); t0 = time.time(); got = {}; stat = {}
    jobs = [(c, s_) for c in P.CONFIGS for s_ in range(110000, 110200)]
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, (c, s_, st, a, res, sta) in enumerate(pool.imap_unordered(play_job, jobs, chunksize=1)):
            got.setdefault(c, []).append((s_, st, a, res)); stat[c] = sta
            if i % 400 == 0:
                print("episodes", i, "of", len(jobs), "wall_s", round(time.time() - t0), flush=True)
    summ = {}
    for c, eps in got.items():
        eps.sort(key=lambda e: e[0]); lens = [len(e[2]) for e in eps]; s_all = np.concatenate([e[1] for e in eps])
        np.savez(PLAY / f"{c}.npz", s=s_all, a=np.concatenate([e[2] for e in eps]), ep_start=np.r_[0, np.cumsum(lens)], seed=np.array([e[0] for e in eps]), static=stat[c])
        old = np.load(ROOT / "results/program_b/wm_play" / f"{c}.npz")["s"]
        summ[c] = {"episodes": len(eps), "commands": int(sum(lens)), "state_v1_part_identical_to_wm_play": bool(old.shape[0] == len(s_all) and np.array_equal(old, s_all[:, :old.shape[1]]))}
    summ["wall_s"] = round(time.time() - t0, 1); (PLAY / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ), flush=True)


def probe():
    import mujoco
    OUT.mkdir(parents=True, exist_ok=True); out = {}
    for name in sorted(os.listdir(GSO)):
        if not pieces(name):
            continue
        a, g = _obj_xml(name)
        xml = f'<mujoco><asset>{a}</asset><worldbody><geom type="plane" size="1 1 0.1"/><body name="o" pos="0 0 0.3"><freejoint/>{g}</body></worldbody></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d); b = m.body("o").id
        for _ in range(3000):
            mujoco.mj_step(m, d)
        q = d.xquat[b].copy(); R = d.xmat[b].reshape(3, 3); tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        gs = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]  # mesh vertices live in each piece's own frame
        Rv = np.concatenate([d.geom_xpos[g] + m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]]
                             @ d.geom_xmat[g].reshape(3, 3).T for g in gs])
        ext = Rv.max(0) - Rv.min(0)                                   # extent in the resting pose (world axes)
        out[name] = {"pieces": len(pieces(name)), "extent_rest_m": [round(float(e), 4) for e in ext], "rest_quat": [round(float(x), 6) for x in q],
                     "rest_tilt_deg": round(tilt, 1), "mass_kg_at_500": round(float(m.body_mass[b]), 4), "speed": float(np.linalg.norm(d.qvel[:6]))}
        print(name[:44].ljust(45), out[name], flush=True)
    names = sorted(out); rng = np.random.default_rng(20261128); held = sorted(rng.choice(names, N_HELD, replace=False).tolist())
    res = {"objects": out, "held_out": held, "train": [n for n in names if n not in held]}
    (OUT / "gso_objects.json").write_text(json.dumps(res, indent=1)); print("objects", len(out), "held out", held, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"probe": probe, "speed": lambda: speed(int(a[1]) if len(a) > 1 else 5),
     "bundles": lambda: bundles(int(a[1]), int(a[2]), a[3], int(a[4]), a[5]), "play": lambda: play(int(a[1]) if len(a) > 1 else 8)}[a[0]]()
