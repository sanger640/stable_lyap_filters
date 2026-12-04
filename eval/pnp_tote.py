"""Tote-to-tote picking (pnp_protocol state_filter_v2 tote_to_tote; user 2026-11-27: "keep trying harder and harder (and more realistic)
pick and place tasks"; chosen: tote-to-tote, shallow 5 cm walls, clutter in both totes, topples inside a tote count, totes raised so
leaving a tote = falling).
The robot picks a real scanned item (Google Scanned Objects, external/gso, real size, 50 g; the shelf test's pickable set) out of a
cluttered SOURCE tote and places it among items in a DESTINATION tote. Each tote = a floor board with its top at table height + 4 walls
5 cm high, 1 cm thick; there is no table around them, so an item knocked over a wall falls (the existing off-support check counts it).
The critic (C10g, never retrained) sees items as bounding cylinders and nothing of the walls; the 8 imagined copies use the true scans
and totes. Policy: the scripted expert, unchanged (its 9 cm lift clears the walls).
Layout format: neighbours with ext["src"] = True are placed relative to the picked item's spawn (reset patched for tote layouts only),
the others relative to the target spot T as usual. pnp_task / pnp_shelf are not edited.
usage: PNP_VARY=1 python eval/pnp_tote.py gen        -> results/pnp/layouts_tote.json (10 gated layouts per level)
       PNP_VARY=1 MUJOCO_GL=egl python eval/pnp_tote.py pictures
       <the usual pnp_rss env> python eval/pnp_tote.py run <tag> <seed0> <n> [procs]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GSO = ROOT / "external" / "gso"
OBJ_FILE, LAY_FILE = P.OUT / "shelf_objects.json", P.OUT / "layouts_tote.json"     # item measurements shared with the shelf test
SCALE, MASS, GRASP_FRAC, SEED = 1.0, 0.05, 0.4, 20261128
OPEN_GAIN = 0.04 * 100 / 110
EXCLUDE = {"Marc_Anthony_True_Professional_Oil_of_Morocco_Argan_Oil_Treatment"}
NAMES_ALL = sorted(p.name for p in GSO.iterdir() if p.is_dir() and p.name not in EXCLUDE) if GSO.exists() else []
SHORT = {k: f"q{i}" for i, k in enumerate(NAMES_ALL)}
# tote INNER areas (world xy); walls 1 cm thick outside them, 5 cm high above the floor top (TABLE_Z)
SRC = ((0.34, 0.62), (-0.30, -0.02)); DST = ((0.44, 0.70), (0.01, 0.30))
WALL_H, WALL_T = 0.05, 0.01
LEVELS = {"light": ((1, 2), (2, 3), 0.010, 0.060), "medium": ((2, 3), (3, 4), 0.006, 0.040), "full": ((3, 3), (4, 4), 0.004, 0.020)}
PER_LEVEL = 10
SRC_MAX_H = 0.12                                   # source neighbours: the gripper's home pose above the pick spot knocks taller ones


def _pieces(name):
    return sorted((p for p in (GSO / name).glob("model_collision_*.obj")), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def _yaw_quat(deg):
    a = np.radians(deg) / 2
    return f"{np.cos(a):.6f} 0 0 {np.sin(a):.6f}"


def _assets(name, o):
    k, d, sc = SHORT[name], GSO / name, f"{SCALE} {SCALE} {SCALE}"
    a = "".join(f'<mesh name="{k}_c{i}" file="{p}" scale="{sc}"/>' for i, p in enumerate(_pieces(name)))
    return a + f'<texture type="2d" name="{k}_t" file="{d / "texture.png"}"/><material name="{k}_m" texture="{k}_t" specular="0.3"/><mesh name="{k}_v" file="{d / "model.obj"}" scale="{sc}"/>'


def _geoms(name, o):
    """body origin = the scaled bounding-box centre; the narrow side along y (as the shelf test)"""
    k = SHORT[name]; q = _yaw_quat(o["yaw"]); c = -SCALE * np.asarray(o["center"])
    if o["yaw"]:
        c = np.array([-c[1], c[0], c[2]])
    pos = f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"
    g = f'<geom type="mesh" mesh="{k}_v" pos="{pos}" quat="{q}" material="{k}_m" contype="0" conaffinity="0" density="0" group="1"/>'
    return g + "".join(f'<geom type="mesh" mesh="{k}_c{i}" pos="{pos}" quat="{q}" density="{o["density"]:.6g}" rgba="0.5 0.5 0.5 0" group="3"/>' for i in range(len(_pieces(name))))


def _objs():
    return json.loads(OBJ_FILE.read_text())


def register():
    if not LAY_FILE.exists():
        return []
    lay = json.loads(LAY_FILE.read_text())["layouts"]
    for k in sorted(lay):
        g = lay[k]; P.CFG[k] = {**g, "half": tuple(g["half"]), "T": tuple(g["T"]), "nb": [(tuple(e[0]), e[1]) + ((e[2],) if len(e) > 2 else ()) for e in g["nb"]]}
        if k not in P.ALL_CONFIGS:
            P.ALL_CONFIGS = P.ALL_CONFIGS + [k]
    return sorted(lay)


_scene_xml0 = P.scene_xml
TABLE_GEOM = '<geom size="0.2 0.4 0.025" type="box" rgba="0.9 0.9 0.9 1" pos="0 0 0.4" mass="1000" contype="1" conaffinity="1"/>'


def _box(x0, x1, y0, y1, z0, z1, rgba):
    """a static box in the table body's frame (body at x 0.5, y 0; table top at z 0.425 in the world = 0.425 in the body)"""
    return (f'<geom size="{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} {(z1 - z0) / 2:.4f}" type="box" rgba="{rgba}" '
            f'pos="{(x0 + x1) / 2 - 0.5:.4f} {(y0 + y1) / 2:.4f} {(z0 + z1) / 2:.4f}" mass="1000" contype="1" conaffinity="1"/>')


def _tote_geoms():
    g, top, floor = [], P.TABLE_Z, "0.9 0.9 0.9 1"; wall = "0.25 0.45 0.75 1"
    for (x0, x1), (y0, y1) in (SRC, DST):
        g.append(_box(x0 - WALL_T, x1 + WALL_T, y0 - WALL_T, y1 + WALL_T, top - 0.05, top, floor))
        for b in ((x0 - WALL_T, x0, y0 - WALL_T, y1 + WALL_T), (x1, x1 + WALL_T, y0 - WALL_T, y1 + WALL_T),
                  (x0, x1, y0 - WALL_T, y0), (x0, x1, y1, y1 + WALL_T)):
            g.append(_box(*b, top, top + WALL_H, wall))
    return "".join(g)


def scene_xml(config):
    """pnp_task.scene_xml for every other layout; for a tote layout: scanned items as the bodies, two raised totes instead of the table"""
    c = P.CFG[config]
    if "tote" not in c:
        return _scene_xml0(config)
    import tempfile
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{P._xml_tag(config)}_t.xml"
    if not out.exists():
        O = _objs(); names = [c["mesh"]] + [e[2]["mesh"] for e in c["nb"]]
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/>{_geoms(names[0], O[names[0]])}</body>']
        qpos = [f"{P.PICK[0]} {P.PICK[1]} {P.TABLE_Z + c['half'][2] + 0.0005} 1 0 0 0"]
        for i, (n, nm) in enumerate(zip(P.nbs(config), names[1:])):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{_geoms(nm, O[nm])}</body>')
            qpos.append(f"0.56 {0.05 + 0.08 * (i + 1)} {P.TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos="0.5 0 0")
        assert xml.count(TABLE_GEOM) == 1, "table geom not found"
        xml = xml.replace(TABLE_GEOM, _tote_geoms(), 1)
        xml = xml.replace("</asset>", "".join(_assets(nm, O[nm]) for nm in sorted(set(names))) + "</asset>", 1)
        wide = base / "panda_wide.xml"                   # the Panda with the fingers opening 2 x 40 mm (as the shelf / containers tests)
        if not wide.exists():
            pt = (base / "panda.xml").read_text(); old = 'gainprm="0.01568627451 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n'
            assert pt.count(old) == 1, "panda.xml gripper actuator not found"
            tw = wide.with_suffix(f".{os.getpid()}.tmp"); tw.write_text(pt.replace(old, f'gainprm="{OPEN_GAIN:.10g} 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n')); tw.replace(wide)
        xml = xml.replace('<include file="panda.xml"/>', '<include file="panda_wide.xml"/>', 1)
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(xml); tmp.replace(out)
    return out


_reset0 = P.reset


def reset(sim, seed):
    """pnp_task.reset (same random streams, same jitters) except that source-tote neighbours are placed relative to the picked item's
    spawn instead of the target spot"""
    c = P.CFG[sim.config]
    if "tote" not in c:
        return _reset0(sim, seed)
    m, d, mj = sim.model, sim.data, sim.mj
    rng = np.random.default_rng([20261111, 11, P.CONFIGS.index(sim.config), int(seed)])
    mj.mj_resetDataKeyframe(m, d, 0)
    T, off = P.offsets(sim.config, seed, sim.clear)
    T = T + rng.uniform(-0.01, 0.01, 2)
    a = P.adr(sim, sim.obj); pick = P.PICK + P.shift(sim.config) + rng.uniform(-0.01, 0.01, 2)
    d.qpos[a:a + 2] = pick; d.qpos[a + 3:a + 7] = P.quat_z(np.radians(rng.uniform(-5, 5)))
    for b, o, n, e in zip(sim.bodies[1:], off, P.nbs(sim.config), c["nb"]):
        a = P.adr(sim, b); src = len(e) > 2 and e[2].get("src", False)
        d.qpos[a:a + 2] = (pick if src else T) + o + rng.uniform(-0.002, 0.002, 2); d.qpos[a + 3:a + 7] = P.quat_z(np.radians(n["yaw"] + rng.uniform(-3, 3)))
        d.qpos[a + 2] = P.TABLE_Z + n["half"][2] + 0.0005
    mj.mj_forward(m, d)
    sim.T = np.r_[T, P.TABLE_Z + c["half"][2]]
    sim.target = d.site_xpos[sim.site].copy(); mj.mju_mat2Quat(sim.orientation, d.site_xmat[sim.site]); sim.gripper = 110.0
    for _ in range(10):
        sim.execute(np.r_[sim.target, -1.0].astype(np.float32))


_wp0 = P.Expert.waypoints


def waypoints(self, sim, p):
    """pnp_task.Expert.waypoints, but the perceived target spot comes from the DESTINATION neighbours only (the expert places the item
    where it sits relative to its destination neighbours; source-tote neighbours are relative to the pick spot)"""
    c = P.CFG[sim.config]
    if "tote" not in c:
        return _wp0(self, sim, p)
    keep = [i for i, e in enumerate(c["nb"]) if not (len(e) > 2 and e[2].get("src", False))]
    full = self.off; self.off = full[keep]
    try:
        return _wp0(self, sim, p[[0] + [i + 1 for i in keep]])
    finally:
        self.off = full


P.scene_xml = scene_xml
P.reset = reset
P.Expert.waypoints = waypoints
NAMES = register()
if NAMES and len(sys.argv) > 1 and sys.argv[1] == "run" or os.environ.get("TOTE_RUN"):
    os.environ["TOTE_RUN"] = "1"                          # spawn workers re-import this file as __mp_main__ without argv
    P.CONFIGS = P._Layouts(NAMES)
    import pnp_rss  # noqa: E402,F401  (after the layouts are registered: the filter's patches must also load in every spawn worker)


def _cyl(name, O):
    hx, hy, hz = O[name]["half_scaled"]; r = max(hx, hy)
    return [round(r, 4), round(r, 4), round(hz, 4)]


def _inside(p, r, box, margin=0.003):
    (x0, x1), (y0, y1) = box
    return x0 + r + margin < p[0] < x1 - r - margin and y0 + r + margin < p[1] < y1 - r - margin


FINGER_CLEAR = 0.055                               # m from the picked item's centre: the open finger's outer edge (2 x 40 mm opening + finger)


def _ring(rng, centre, half, k, names, O, box, gmin, gmax, taken, src, narrow=None):
    """k neighbours around centre inside box; the approach side (from -x) kept clear; bounding cylinders for spacing. Source tote:
    neighbours along the finger axis (within 35 deg of +-y) keep the open fingers' room (gap >= FINGER_CLEAR - the item's narrow half)"""
    import gen_clutter as GC
    u = lambda a, b: float(rng.uniform(a, b)); out = []
    for _ in range(6000):
        if len(out) == k:
            break
        nm = names[rng.integers(len(names))]; h = _cyl(nm, O); ang = u(0, 2 * np.pi)
        if np.cos(ang - np.pi) > np.cos(np.radians(70)):
            continue
        lo = max(gmin, FINGER_CLEAR - narrow) if src and abs(np.sin(ang)) > np.cos(np.radians(35)) else gmin
        d = GC.radius_along(half, "cylinder", ang) + GC.radius_along(h, "cylinder", ang) + u(lo, max(lo, gmax)) + (u(0.0, 0.06) if len(out) >= 2 else 0.0)
        off = np.array([np.cos(ang), np.sin(ang)]) * d; p = np.array(centre) + off
        if not _inside(p, h[0] + 0.025, box) or any(np.linalg.norm(p - q) < h[0] + rq + 0.006 for q, rq in taken):   # + 2.5 cm: the episode's
            continue                                                                                                   # gap can push it out
        taken.append((p, h[0])); ext = {"shape": "cylinder", "off": [round(float(off[0]), 4), round(float(off[1]), 4)], "yaw": 0.0, "mesh": nm}
        if src:
            ext["src"] = True
        out.append([h, "off", ext])
    return out


def sample(rng, O, level):
    (smin, smax), (dmin, dmax), gmin, gmax = LEVELS[level]; u = lambda a, b: float(rng.uniform(a, b))
    pick = [n for n in O if O[n]["pickable"]]; on = pick[rng.integers(len(pick))]; half = _cyl(on, O)
    T = [u(0.48, 0.66), u(0.05, 0.25)]
    if not _inside(T, half[0], DST) or not _inside(P.PICK, half[0] + 0.01, SRC):
        return None
    taken = [(np.array(P.PICK), half[0] + 0.01)]
    src_names = [n for n in O if O[n]["neighbour"] and 2 * O[n]["half_scaled"][2] <= SRC_MAX_H]
    src = _ring(rng, P.PICK, half, int(rng.integers(smin, smax + 1)), src_names, O, SRC, gmin, gmax, taken, True, O[on]["half_scaled"][1])
    taken = [(np.array(T), half[0])]
    dst = _ring(rng, T, half, int(rng.integers(dmin, dmax + 1)), [n for n in O if O[n]["neighbour"]], O, DST, gmin, gmax, taken, False)
    if len(src) < smin or len(dst) < dmin:
        return None
    return {"shape": "cylinder", "half": half, "grasp": round(2 * GRASP_FRAC * half[2], 4), "T": [round(t, 4) for t in T], "nb": src + dst,
            "shift": [0.0, 0.0], "mesh": on, "tote": level, "n_src": len(src), "n_dst": len(dst), "wall_h": WALL_H, "src_box": SRC, "dst_box": DST}


def upright_after_reset(name, seeds=5):
    for seed in range(seeds):
        sim = P.PnpSim(name); sim.reset(seed); t = float(P.tilts(sim).max()); low = bool((sim.data.xpos[sim.bodies][:, 2] < P.TABLE_Z).any()); sim.close()
        if t > 10 or low:
            return False
    return True


def gen():
    import multiprocessing as mp
    import gen_clutter as GC
    O = _objs(); rng = np.random.default_rng(SEED); out = {}; log = []
    for level in LEVELS:
        got, tries = 0, 0
        while got < PER_LEVEL and tries < 120:
            tries += 1; c = sample(rng, O, level); name = f"t{len(out):02d}"
            if c is None or not GC.scene_ok(name, c) or not upright_after_reset(name):
                log.append({"level": level, "try": tries, "scene_ok": False}); continue
            with mp.get_context("spawn").Pool(int(os.environ.get("TOTE_PROCS", 6))) as pool:
                res = pool.map(GC.gate_job, [(name, c, 900000 + i) for i in range(50)])
            succ = float(np.mean([r[1] for r in res])); fail = float(np.mean([r[2] for r in res])); ok = succ >= 0.70
            log.append({"level": level, "try": tries, "mesh": c["mesh"], "n_src": c["n_src"], "n_dst": c["n_dst"], "success": round(succ, 3), "fail": round(fail, 3), "kept": ok})
            print(name, level, "try", tries, c["mesh"][:24], "src", c["n_src"], "dst", c["n_dst"], "policy success", round(succ, 3), "fail", round(fail, 3), "kept" if ok else "", flush=True)
            if ok:
                c["gate"] = {"success": round(succ, 3), "fail": round(fail, 3)}; out[name] = c; got += 1
    LAY_FILE.write_text(json.dumps({"layouts": out, "seed": SEED, "scale": SCALE, "mass": MASS, "levels": LEVELS, "src": SRC, "dst": DST,
                                    "wall_h": WALL_H, "gate": "policy alone >= 0.70 success on 50 episodes (seeds 900000+)", "tries": log}, indent=1))
    print("wrote", LAY_FILE, len(out), "layouts", flush=True)


def pictures():
    import mujoco
    from PIL import Image, ImageDraw
    W_, H_, cols = 384, 288, 5; ims = []
    for name in NAMES:
        sim = P.PnpSim(name); sim.reset(0); r = mujoco.Renderer(sim.model, H_, W_); r.update_scene(sim.data, camera=P.camera(mujoco)); ims.append((name, Image.fromarray(r.render()))); r.close(); sim.close()
    rows = (len(ims) + cols - 1) // cols; strip = Image.new("RGB", (W_ * cols, (H_ + 18) * rows), (255, 255, 255)); d = ImageDraw.Draw(strip)
    for i, (name, im) in enumerate(ims):
        x, y = (i % cols) * W_, (i // cols) * (H_ + 18); strip.paste(im, (x, y + 18)); c = P.CFG[name]
        d.text((x + 4, y + 3), f"{name} {c['tote']}, src {c['n_src']} dst {c['n_dst']}, policy fail {c['gate']['fail']:.2f}", fill=(0, 0, 0))
    o = P.OUT / "layouts_tote.png"; strip.save(o); print("wrote", o, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    else:
        {"gen": gen, "pictures": pictures}[a[0]]()
