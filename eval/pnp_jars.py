"""Jars and bottles (user 2026-11-23: "test C100g vs C10g on something with complex geometry ... spice jar"; design approved "build it as
proposed"). Real scanned containers from Google Scanned Objects (kevinzakka/mujoco_scanned_objects, CC-BY 4.0; downloaded to external/gso,
each with its ~32-piece convex decomposition as collision geometry and the textured scan as the visual):
  jars     5 supplement / pill jars (spice-jar shape: lid, shoulder) + 1 coffee jar
  bottles  1 sauce bottle with a neck + 2 tall tapered lotion bottles
Scaled x0.8 (jars ~ spice-jar size, 4-6 cm wide, 8-10 cm tall; bottles ~15-16 cm tall), 50 g each (as every training object), narrow side
across the fingers. The task is the clutter task: pick one container at the pick spot and place it into a spot among 4-7 other containers
(eval/gen_clutter.sample's placement rules, approach side clear), the clutter test set's fair-test gate (policy alone >= 70% success).
What the critic sees: each container as its bounding cylinder (radius = the larger half-width, half height), position = the bounding-box
centre (the body origin). The 8 imagined copies use the true scanned shapes. Policy: the scripted expert, grasp at 40% of the height.
pnp_task is not edited: layouts are registered and scene_xml is patched at import (layouts named j00-j19, appended after all others).
usage: python eval/pnp_jars.py measure                    -> results/pnp/jars_objects.json (bounding box, scale, density for 50 g)
       PNP_VARY=1 python eval/pnp_jars.py gen             -> results/pnp/layouts_jars.json (20 gated layouts)
       PNP_VARY=1 MUJOCO_GL=egl python eval/pnp_jars.py pictures
       <the usual pnp_rss env> python eval/pnp_jars.py run <tag> <seed0> <n> [procs]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GSO = ROOT / "external" / "gso"
OBJ_FILE, LAY_FILE = P.OUT / "jars_objects.json", P.OUT / "layouts_jars.json"
SCALE, MASS, GRASP_FRAC, N_LAY, SEED = 0.8, 0.05, 0.4, 20, 20261124
OPEN_GAIN = 0.04 * 100 / 110                             # finger target = gain * ctrl / 100 per finger; ctrl 110 = open
OBJECTS = {"AllergenFree_JarroDophilus": "jar", "JarroDophilusFOS_Value_Size": "jar", "Jarrow_Formulas_Glucosamine_Hci_Mega_1000_100_ct": "jar",
           "Krill_Oil": "jar", "Lactoferrin": "jar", "Nescafe_Tasters_Choice_Instant_Coffee_Decaf_House_Blend_Light_7_oz": "jar",
           "Weston_No_33_Signature_Sausage_Tonic_12_fl_oz": "bottle", "Marc_Anthony_Skip_Professional_Oil_of_Morocco_Conditioner_with_Argan_Oil": "bottle",
           "Marc_Anthony_True_Professional_Strictly_Curls_Curl_Defining_Lotion": "bottle"}
SHORT = {k: f"g{i}" for i, k in enumerate(OBJECTS)}


def _pieces(name):
    return sorted((p for p in (GSO / name).glob("model_collision_*.obj")), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def _verts(path):
    v = [list(map(float, ln.split()[1:4])) for ln in path.read_text().splitlines() if ln.startswith("v ")]
    return np.array(v)


def _yaw_quat(deg):
    a = np.radians(deg) / 2
    return f"{np.cos(a):.6f} 0 0 {np.sin(a):.6f}"


def measure():
    """per object (unscaled mesh frame): bounding box of the visual scan; a 90 deg yaw if the narrow side is along x (the fingers close
    along y); the collision density that gives MASS"""
    import mujoco
    out = {}
    for name, kind in OBJECTS.items():
        v = _verts(GSO / name / "model.obj"); lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; e = hi - lo
        yaw = 90.0 if e[0] < e[1] else 0.0
        o = {"kind": kind, "center": c.tolist(), "extent": e.tolist(), "yaw": yaw}
        xml = f'<mujoco><asset>{_assets(name, o, collision_only=True)}</asset><worldbody><body><freejoint/>{_geoms(name, o, 1.0)}</body></worldbody></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml); vol = float(m.body_mass[1])
        o["density"] = MASS / vol; s = SCALE * e; s[:2] = s[[1, 0]] if yaw else s[:2]
        o["half_scaled"] = (s / 2).tolist(); o["pieces"] = len(_pieces(name))
        out[name] = o; print(name[:40], "half (cm)", np.round(100 * s / 2, 2), "pieces", o["pieces"], "density", round(o["density"], 1), flush=True)
    OBJ_FILE.write_text(json.dumps(out, indent=1))


def _assets(name, o, collision_only=False):
    k, d, sc = SHORT[name], GSO / name, f"{SCALE} {SCALE} {SCALE}"
    a = "".join(f'<mesh name="{k}_c{i}" file="{p}" scale="{sc}"/>' for i, p in enumerate(_pieces(name)))
    if not collision_only:
        a += f'<texture type="2d" name="{k}_t" file="{d / "texture.png"}"/><material name="{k}_m" texture="{k}_t" specular="0.3"/><mesh name="{k}_v" file="{d / "model.obj"}" scale="{sc}"/>'
    return a


def _geoms(name, o, density=None, visual=False):
    """geoms placed so the body origin is the scaled bounding-box centre and the narrow side lies along y"""
    k = SHORT[name]; q = _yaw_quat(o["yaw"]); c = -SCALE * np.asarray(o["center"])
    if o["yaw"]:
        c = np.array([-c[1], c[0], c[2]])
    pos = f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}"; dens = o["density"] if density is None else density
    g = "".join(f'<geom type="mesh" mesh="{k}_c{i}" pos="{pos}" quat="{q}" density="{dens:.6g}" rgba="0.5 0.5 0.5 0" group="3"/>' for i in range(len(_pieces(name))))
    if visual:
        g = f'<geom type="mesh" mesh="{k}_v" pos="{pos}" quat="{q}" material="{k}_m" contype="0" conaffinity="0" density="0" group="1"/>' + g
    return g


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


def scene_xml(config):
    """pnp_task.scene_xml for every other layout; for a jar layout the same scene with scanned containers as the bodies"""
    c = P.CFG[config]
    if "mesh" not in c:
        return _scene_xml0(config)
    import tempfile
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{P._xml_tag(config)}_w.xml"          # _w: built with panda_wide.xml
    if not out.exists():
        O = _objs(); names = [c["mesh"]] + [e[2]["mesh"] for e in c["nb"]]
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/>{_geoms(names[0], O[names[0]], visual=True)}</body>']
        qpos = [f"{P.PICK[0]} {P.PICK[1]} {P.TABLE_Z + c['half'][2] + 0.0005} 1 0 0 0"]
        for i, (n, nm) in enumerate(zip(P.nbs(config), names[1:])):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{_geoms(nm, O[nm], visual=True)}</body>')
            qpos.append(f"0.56 {0.05 + 0.08 * (i + 1)} {P.TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        tp = P.shift(config) + [0.5, 0.0]
        xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos=f"{tp[0]:g} {tp[1]:g} 0")
        xml = xml.replace("</asset>", "".join(_assets(nm, O[nm]) for nm in sorted(set(names))) + "</asset>", 1)
        wide = base / "panda_wide.xml"                   # the same Panda; the open command (110) opens the fingers fully (2 x 40 mm, not 2 x 17 mm)
        if not wide.exists():
            pt = (base / "panda.xml").read_text(); old = 'gainprm="0.01568627451 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n'
            assert pt.count(old) == 1, "panda.xml gripper actuator not found"
            tw = wide.with_suffix(f".{os.getpid()}.tmp"); tw.write_text(pt.replace(old, f'gainprm="{OPEN_GAIN:.10g} 0 0" biasprm="0 -100 -10"/>\n  </actuator>\n')); tw.replace(wide)
        xml = xml.replace('<include file="panda.xml"/>', '<include file="panda_wide.xml"/>', 1)
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(xml); tmp.replace(out)
    return out


P.scene_xml = scene_xml
NAMES = register()
if NAMES and len(sys.argv) > 1 and sys.argv[1] == "run" or os.environ.get("JARS_RUN"):
    os.environ["JARS_RUN"] = "1"                          # spawn workers re-import this file as __mp_main__ without argv
    P.CONFIGS = P._Layouts(NAMES)
    import pnp_rss  # noqa: E402,F401  (after the layouts are registered: the filter's patches must also load in every spawn worker)


def _cyl(name, O):
    hx, hy, hz = O[name]["half_scaled"]; r = max(hx, hy)
    return [round(r, 4), round(r, 4), round(hz, 4)]


def sample(rng, O, kmin=4, kmax=7):
    """gen_clutter.sample's placement rules with containers: object and neighbours drawn from the 9 (with replacement), bounding cylinders"""
    import gen_clutter as GC
    u = lambda a, b: float(rng.uniform(a, b)); names = list(OBJECTS)
    on = names[rng.integers(len(names))]; half = _cyl(on, O)
    edge = rng.random() < 0.2
    T = [u(0.60, 0.64), u(-0.02, 0.10)] if edge else [u(0.52, 0.62), u(-0.02, 0.10)]
    sh = [u(-0.04, 0.04), u(-0.04, 0.04)]; k = int(rng.integers(kmin, kmax + 1)); nb = []; placed = []
    for _ in range(4000):
        if len(nb) == k:
            break
        nm = names[rng.integers(len(names))]; h = _cyl(nm, O); ang = u(0, 2 * np.pi)
        if np.cos(ang - np.pi) > np.cos(np.radians(70)):
            continue
        d = GC.radius_along(half, "cylinder", ang) + GC.radius_along(h, "cylinder", ang) + 0.006 + u(0.0, 0.06)
        off = np.array([np.cos(ang), np.sin(ang)]) * d; p = np.array(T) + off; rb = h[0]
        if not (0.40 + rb < p[0] < P.EDGE_X - 0.002 and -0.35 < p[1] < 0.35) or np.linalg.norm(p - P.PICK) < rb + 0.06:
            continue
        if any(np.linalg.norm(p - q) < rb + rq + 0.008 for q, rq in placed):
            continue
        placed.append((p, rb)); nb.append([h, "off", {"shape": "cylinder", "off": [round(float(off[0]), 4), round(float(off[1]), 4)], "yaw": 0.0, "mesh": nm}])
    if len(nb) < kmin:
        return None
    return {"shape": "cylinder", "half": half, "grasp": round(2 * GRASP_FRAC * half[2], 4), "T": [round(t, 4) for t in T], "nb": nb,
            "shift": [round(x, 4) for x in sh], "mesh": on}


def gen():
    import multiprocessing as mp
    import gen_clutter as GC
    O = _objs(); rng = np.random.default_rng(SEED); out = {}; tries = 0; log = []
    while len(out) < N_LAY and tries < 300:
        tries += 1; c = sample(rng, O); name = f"j{len(out):02d}"
        if c is None or not GC.scene_ok(name, c):
            log.append({"try": tries, "scene_ok": False}); continue
        with mp.get_context("spawn").Pool(16) as pool:
            res = pool.map(GC.gate_job, [(name, c, 900000 + i) for i in range(50)])
        succ = float(np.mean([r[1] for r in res])); fail = float(np.mean([r[2] for r in res])); ok = succ >= 0.70
        log.append({"try": tries, "object": OBJECTS[c["mesh"]], "mesh": c["mesh"], "neighbours": len(c["nb"]), "success": round(succ, 3), "fail": round(fail, 3), "kept": ok})
        print(name, "try", tries, c["mesh"][:24], "neighbours", len(c["nb"]), "policy success", round(succ, 3), "fail", round(fail, 3), "kept" if ok else "", flush=True)
        if ok:
            c["gate"] = {"success": round(succ, 3), "fail": round(fail, 3)}; out[name] = c
    LAY_FILE.write_text(json.dumps({"layouts": out, "seed": SEED, "scale": SCALE, "mass": MASS, "gate": "policy alone >= 0.70 success on 50 episodes (seeds 900000+)", "tries": log}, indent=1))
    print("wrote", LAY_FILE, len(out), "layouts in", tries, "tries", flush=True)


def pictures():
    import mujoco
    from PIL import Image, ImageDraw
    W_, H_, cols = 384, 288, 5; ims = []
    for name in NAMES:
        sim = P.PnpSim(name); sim.reset(0); r = mujoco.Renderer(sim.model, H_, W_); r.update_scene(sim.data, camera=P.camera(mujoco)); ims.append((name, Image.fromarray(r.render()))); r.close(); sim.close()
    rows = (len(ims) + cols - 1) // cols; strip = Image.new("RGB", (W_ * cols, (H_ + 18) * rows), (255, 255, 255)); d = ImageDraw.Draw(strip)
    for i, (name, im) in enumerate(ims):
        x, y = (i % cols) * W_, (i // cols) * (H_ + 18); strip.paste(im, (x, y + 18)); c = P.CFG[name]
        d.text((x + 4, y + 3), f"{name} {OBJECTS[c['mesh']]}, {len(c['nb'])} nb, policy fail {c['gate']['fail']:.2f}", fill=(0, 0, 0))
    o = P.OUT / "layouts_jars.png"; strip.save(o); print("wrote", o, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    else:
        {"measure": measure, "gen": gen, "pictures": pictures}[a[0]]()
