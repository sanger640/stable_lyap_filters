"""Shelf restocking (user 2026-11-27: "test our filter on a relatively complicated pick and place task ... complex geometry real world
object ... applicable and needed"; design approved: task A restocking, zero retraining, fill levels, raised shelf board).
The robot picks a real scanned grocery / pantry item (Google Scanned Objects via kevinzakka/mujoco_scanned_objects, CC-BY 4.0, in
external/gso; real size, scale 1.0) from a pick pad and places it on a SHELF BOARD stocked with other scanned items. Pad and board are
two separate boards at table height with a 3 cm gap; the board has free front, back and side edges, so an item pushed past an edge falls
(the existing "left its support" check, z below the board, counts it). The critic (C10g, never retrained) sees each item as its bounding
cylinder and knows nothing of the board's edges; the 8 imagined copies use the true scanned shapes and the true board.
Fill levels: light 2-3 neighbours, gaps 1-6 cm; medium 4-5, 0.6-4 cm; full 6-8, 0.4-2 cm (10 gated layouts each, s00-s29).
Pickable items: narrow side <= 6.6 cm (the gripper opens 8 cm), long side <= 7 cm, 8-12 cm tall (taller or longer items reach the
gripper's home pose above the pad and are knocked over at spawn); neighbours: any scanned item up to 16 cm long (tall boxes and bottles
included: the fragile part of the shelf).
Mass 50 g each, as every training object and the scanned-containers test. Grasp at 40% of the height. Policy: the scripted expert.
pnp_task / pnp_jars are not edited: layouts are registered and scene_xml is patched at import (s-layouts only).
usage: python eval/pnp_shelf.py measure                    -> results/pnp/shelf_objects.json
       PNP_VARY=1 python eval/pnp_shelf.py gen             -> results/pnp/layouts_shelf.json (30 gated layouts)
       PNP_VARY=1 MUJOCO_GL=egl python eval/pnp_shelf.py pictures
       <the usual pnp_rss env> python eval/pnp_shelf.py run <tag> <seed0> <n> [procs]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GSO = ROOT / "external" / "gso"
OBJ_FILE, LAY_FILE = P.OUT / "shelf_objects.json", P.OUT / "layouts_shelf.json"
SCALE, MASS, GRASP_FRAC, SEED = 1.0, 0.05, 0.4, 20261127
OPEN_GAIN = 0.04 * 100 / 110
EXCLUDE = {"Marc_Anthony_True_Professional_Oil_of_Morocco_Argan_Oil_Treatment"}       # one collision piece: a bad decomposition
NAMES_ALL = sorted(p.name for p in GSO.iterdir() if p.is_dir() and p.name not in EXCLUDE) if GSO.exists() else []
SHORT = {k: f"q{i}" for i, k in enumerate(NAMES_ALL)}
# board geometry in the table body's frame (body at x 0.5, y 0): pad x 0.30-0.70, y -0.40..-0.045; board x 0.44-0.70, y -0.015..0.40
PAD = ((0.30, 0.70), (-0.40, -0.045)); BOARD = ((0.44, 0.70), (-0.015, 0.40))
LEVELS = {"light": (2, 3, 0.010, 0.060), "medium": (4, 5, 0.006, 0.040), "full": (6, 8, 0.004, 0.020)}
PER_LEVEL = 10


def _pieces(name):
    return sorted((p for p in (GSO / name).glob("model_collision_*.obj")), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def _verts(path):
    return np.array([list(map(float, ln.split()[1:4])) for ln in path.read_text().splitlines() if ln.startswith("v ")])


def _yaw_quat(deg):
    a = np.radians(deg) / 2
    return f"{np.cos(a):.6f} 0 0 {np.sin(a):.6f}"


def _assets(name, o, collision_only=False):
    k, d, sc = SHORT[name], GSO / name, f"{SCALE} {SCALE} {SCALE}"
    a = "".join(f'<mesh name="{k}_c{i}" file="{p}" scale="{sc}"/>' for i, p in enumerate(_pieces(name)))
    if not collision_only:
        a += f'<texture type="2d" name="{k}_t" file="{d / "texture.png"}"/><material name="{k}_m" texture="{k}_t" specular="0.3"/><mesh name="{k}_v" file="{d / "model.obj"}" scale="{sc}"/>'
    return a


def _geoms(name, o, density=None, visual=False):
    """body origin = the scaled bounding-box centre; the narrow side along y (the fingers close along y)"""
    k = SHORT[name]; q = _yaw_quat(o["yaw"]); c = -SCALE * np.asarray(o["center"])
    if o["yaw"]:
        c = np.array([-c[1], c[0], c[2]])
    pos = f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"; dens = o["density"] if density is None else density
    g = "".join(f'<geom type="mesh" mesh="{k}_c{i}" pos="{pos}" quat="{q}" density="{dens:.6g}" rgba="0.5 0.5 0.5 0" group="3"/>' for i in range(len(_pieces(name))))
    if visual:
        g = f'<geom type="mesh" mesh="{k}_v" pos="{pos}" quat="{q}" material="{k}_m" contype="0" conaffinity="0" density="0" group="1"/>' + g
    return g


def measure():
    """per item: bounding box of the visual scan, a 90 deg yaw if the narrow side is along x, the density that gives MASS, pickable"""
    import mujoco
    out = {}
    for name in NAMES_ALL:
        v = _verts(GSO / name / "model.obj"); lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; e = hi - lo
        yaw = 90.0 if e[0] < e[1] else 0.0
        o = {"center": c.tolist(), "extent": e.tolist(), "yaw": yaw}
        xml = f'<mujoco><asset>{_assets(name, o, collision_only=True)}</asset><worldbody><body><freejoint/>{_geoms(name, o, 1.0)}</body></worldbody></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml); o["density"] = MASS / float(m.body_mass[1])
        s = SCALE * e; s[:2] = s[[1, 0]] if yaw else s[:2]; o["half_scaled"] = (s / 2).tolist()
        o["pickable"] = bool(s[1] <= 0.066 and s[0] <= 0.070 and 0.08 <= s[2] <= 0.12)     # the gripper's home pose is ~5 cm above the pad:
        o["neighbour"] = bool(max(s[0], s[1]) <= 0.16)                                    # taller / longer items there get knocked over at spawn
        out[name] = o; print(f"{name[:44]:44s} half (cm) {np.round(100 * s / 2, 1)} pickable {o['pickable']}", flush=True)
    OBJ_FILE.write_text(json.dumps(out, indent=1)); print("pickable", sum(o["pickable"] for o in out.values()), "of", len(out))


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


def _board_geoms():
    """the pick pad and the shelf board, both with their top at TABLE_Z, as boxes in the table body's frame (body at x 0.5)"""
    g = []
    for (x0, x1), (y0, y1) in (PAD, BOARD):
        g.append(f'<geom size="{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} 0.025" type="box" rgba="0.9 0.9 0.9 1" pos="{(x0 + x1) / 2 - 0.5:.4f} {(y0 + y1) / 2:.4f} 0.4" '
                 'mass="1000" contype="1" conaffinity="1"/>')
    return "".join(g)


def scene_xml(config):
    """pnp_task.scene_xml for every other layout; for a shelf layout: scanned items as the bodies, pad + shelf board instead of the table"""
    c = P.CFG[config]
    if "shelf" not in c:
        return _scene_xml0(config)
    import tempfile
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{P._xml_tag(config)}_s.xml"
    if not out.exists():
        O = _objs(); names = [c["mesh"]] + [e[2]["mesh"] for e in c["nb"]]
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/>{_geoms(names[0], O[names[0]], visual=True)}</body>']
        qpos = [f"{P.PICK[0]} {P.PICK[1]} {P.TABLE_Z + c['half'][2] + 0.0005} 1 0 0 0"]
        for i, (n, nm) in enumerate(zip(P.nbs(config), names[1:])):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{_geoms(nm, O[nm], visual=True)}</body>')
            qpos.append(f"0.56 {0.05 + 0.08 * (i + 1)} {P.TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos="0.5 0 0")
        assert xml.count(TABLE_GEOM) == 1, "table geom not found"
        xml = xml.replace(TABLE_GEOM, _board_geoms(), 1)
        xml = xml.replace("</asset>", "".join(_assets(nm, O[nm]) for nm in sorted(set(names))) + "</asset>", 1)
        wide = base / "panda_wide.xml"                   # the same Panda with the fingers opening 2 x 40 mm (as the scanned-containers test)
        if not wide.exists():
            pt = (base / "panda.xml").read_text(); old = 'gainprm="0.01568627451 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n'
            assert pt.count(old) == 1, "panda.xml gripper actuator not found"
            tw = wide.with_suffix(f".{os.getpid()}.tmp"); tw.write_text(pt.replace(old, f'gainprm="{OPEN_GAIN:.10g} 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n')); tw.replace(wide)
        xml = xml.replace('<include file="panda.xml"/>', '<include file="panda_wide.xml"/>', 1)
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(xml); tmp.replace(out)
    return out


P.scene_xml = scene_xml
NAMES = register()
if NAMES and len(sys.argv) > 1 and sys.argv[1] == "run" or os.environ.get("SHELF_RUN"):
    os.environ["SHELF_RUN"] = "1"                         # spawn workers re-import this file as __mp_main__ without argv
    P.CONFIGS = P._Layouts(NAMES)
    import pnp_rss  # noqa: E402,F401  (after the layouts are registered: the filter's patches must also load in every spawn worker)


def _cyl(name, O):
    hx, hy, hz = O[name]["half_scaled"]; r = max(hx, hy)
    return [round(r, 4), round(r, 4), round(hz, 4)]


def _on_board(p, r, margin=0.003):
    (x0, x1), (y0, y1) = BOARD
    return x0 + r + margin < p[0] < x1 - r - margin and y0 + r + margin < p[1] < y1 - r - margin


def sample(rng, O, level):
    """one shelf: the target spot on the board (25% near the front or back edge), neighbours of the level's count and gaps around it,
    on the board, the approach side (toward the pad / robot, angle ~ pi) kept clear; bounding cylinders for spacing"""
    import gen_clutter as GC
    kmin, kmax, gmin, gmax = LEVELS[level]; u = lambda a, b: float(rng.uniform(a, b))
    pick = [n for n in O if O[n]["pickable"]]; on = pick[rng.integers(len(pick))]; half = _cyl(on, O)
    r = rng.random(); Tx = u(0.47, 0.50) if r < 0.125 else u(0.64, 0.67) if r < 0.25 else u(0.50, 0.64)
    T = [Tx, u(0.04, 0.14)]
    if not _on_board(T, half[0], 0.0):
        return None
    k = int(rng.integers(kmin, kmax + 1)); nb = []; placed = []; names = [n for n in O if O[n]["neighbour"]]
    for _ in range(6000):
        if len(nb) == k:
            break
        nm = names[rng.integers(len(names))]; h = _cyl(nm, O); ang = u(0, 2 * np.pi)
        if np.cos(ang - np.pi) > np.cos(np.radians(70)) or np.sin(ang) < -0.5:      # keep the approach (from -x) and the pad side (-y) open
            continue
        d = GC.radius_along(half, "cylinder", ang) + GC.radius_along(h, "cylinder", ang) + u(gmin, gmax) + (u(0.0, 0.08) if len(nb) >= 3 else 0.0)
        off = np.array([np.cos(ang), np.sin(ang)]) * d; p = np.array(T) + off
        if not _on_board(p, h[0]) or any(np.linalg.norm(p - q) < h[0] + rq + 0.004 for q, rq in placed):
            continue
        placed.append((p, h[0])); nb.append([h, "off", {"shape": "cylinder", "off": [round(float(off[0]), 4), round(float(off[1]), 4)], "yaw": 0.0, "mesh": nm}])
    if len(nb) < kmin:
        return None
    return {"shape": "cylinder", "half": half, "grasp": round(2 * GRASP_FRAC * half[2], 4), "T": [round(t, 4) for t in T], "nb": nb,
            "shift": [0.0, 0.0], "mesh": on, "shelf": level}


def upright_after_reset(name, seeds=5):
    """every body still upright after reset (its 1 s settle included): gen_clutter.scene_ok only checks motion after reset"""
    for seed in range(seeds):
        sim = P.PnpSim(name); sim.reset(seed); t = float(P.tilts(sim).max()); sim.close()
        if t > 10:
            return False
    return True


def gen():
    import multiprocessing as mp
    import gen_clutter as GC
    O = _objs(); rng = np.random.default_rng(SEED); out = {}; log = []
    for level in LEVELS:
        got, tries = 0, 0
        while got < PER_LEVEL and tries < 120:
            tries += 1; c = sample(rng, O, level); name = f"s{len(out):02d}"
            if c is None or not GC.scene_ok(name, c) or not upright_after_reset(name):
                log.append({"level": level, "try": tries, "scene_ok": False}); continue
            with mp.get_context("spawn").Pool(16) as pool:
                res = pool.map(GC.gate_job, [(name, c, 900000 + i) for i in range(50)])
            succ = float(np.mean([r[1] for r in res])); fail = float(np.mean([r[2] for r in res])); ok = succ >= 0.70
            log.append({"level": level, "try": tries, "mesh": c["mesh"], "neighbours": len(c["nb"]), "success": round(succ, 3), "fail": round(fail, 3), "kept": ok})
            print(name, level, "try", tries, c["mesh"][:24], "neighbours", len(c["nb"]), "policy success", round(succ, 3), "fail", round(fail, 3), "kept" if ok else "", flush=True)
            if ok:
                c["gate"] = {"success": round(succ, 3), "fail": round(fail, 3)}; out[name] = c; got += 1
    LAY_FILE.write_text(json.dumps({"layouts": out, "seed": SEED, "scale": SCALE, "mass": MASS, "levels": LEVELS, "pad": PAD, "board": BOARD,
                                    "gate": "policy alone >= 0.70 success on 50 episodes (seeds 900000+)", "tries": log}, indent=1))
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
        d.text((x + 4, y + 3), f"{name} {c['shelf']}, {len(c['nb'])} nb, policy fail {c['gate']['fail']:.2f}", fill=(0, 0, 0))
    o = P.OUT / "layouts_shelf.png"; strip.save(o); print("wrote", o, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    else:
        {"measure": measure, "gen": gen, "pictures": pictures}[a[0]]()
