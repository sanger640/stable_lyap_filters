"""Training scenes for the in-context world model (pnp_protocol state_filter_v2.wm_gso.in_context_wm; user 2026-12-02: "yes go with the
defaults, start recording tonight"). Each scene gets several recorded task episodes so a world model can be trained to read some of a
scene's episodes as context and predict others.
Two families, new seed (20261202), no layout is a test layout:
  g000-g499  boxes / cylinders, the generator of the training and held-out clutter layouts (gen_clutter.sample, 1-7 neighbours, corridor)
  m000-m499  the 34 TRAINING Google Scanned Objects (wm_gso.gso_objects.json "train") in the held-out-object builder's layouts
             (pnp_heldobj: standard gripper, scale min(26 mm / narrow side, 70 mm / long side, 120 mm / height), 50 g, 4-7 neighbours)
Both pass the generators' scene check (nothing moves when the hand holds still); NO policy gate (the 50-episode gate of the test layouts would
cost more than the recording; training scenes need not be solvable).
Recording = wm_site.job unchanged (the scripted policy, its own perception, 1x execution noise; play-format record + near-miss bundles at
every decision near an object), 20 episodes per scene, seeds 400000+. -> results/program_b/wm_gso/icwm/scenes/<layout>.npz
usage: PNP_VARY=1 python3 eval/icwm_scenes.py measure | gen
       PNP_NOBJ=8 PNP_VARY=1 python3 eval/icwm_scenes.py record <episodes per scene> <procs>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.pop("SITE_LAYOUT", None)
import pnp_task as P  # noqa: E402
import pnp_heldobj as H  # noqa: E402  (mesh helpers; registers k00-k19 and patches scene_xml for k*, both unused here)

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("ICWM_OUT", ROOT / "results/program_b/wm_gso/icwm"))                 # ICWM_OUT: smoke runs elsewhere
OBJ_FILE, LAY_FILE, SC = OUT / "trainobj_objects.json", OUT / "layouts_icwm.json", OUT / "scenes"
TRAIN = json.loads((ROOT / "results/program_b/wm_gso/gso_objects.json").read_text())["train"]
H.SHORT.update({k: f"m{i}" for i, k in enumerate(TRAIN)})          # mesh asset names for the training objects
N_G, N_M, SEED, SEED0 = int(os.environ.get("ICWM_NG", 500)), int(os.environ.get("ICWM_NM", 500)), 20261202, 400000


def measure():
    """pnp_heldobj.measure for the 34 training objects -> OBJ_FILE"""
    import mujoco
    OUT.mkdir(parents=True, exist_ok=True); out = {}
    for name in TRAIN:
        v = H._verts(H.GSO / name / "model.obj"); lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; e = hi - lo
        yaw = 90.0 if e[0] < e[1] else 0.0; nar, lon = min(e[0], e[1]), max(e[0], e[1])
        sc = float(min(H.NARROW / nar, H.LONG / lon, H.HMAX / e[2]))
        o = {"center": c.tolist(), "extent": e.tolist(), "yaw": yaw, "scale": sc}
        xml = f'<mujoco><asset>{H._assets(name, o, collision_only=True)}</asset><worldbody><body><freejoint/>{H._geoms(name, o, 1.0)}</body></worldbody></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml); vol = float(m.body_mass[1])
        o["density"] = H.MASS / vol; s = sc * e; s[:2] = s[[1, 0]] if yaw else s[:2]
        o["half_scaled"] = (s / 2).tolist(); o["pieces"] = len(H._pieces(name)); out[name] = o
        print(name[:40], "scale", round(sc, 3), "half (cm)", np.round(100 * s / 2, 2), "pieces", o["pieces"], flush=True)
    OBJ_FILE.write_text(json.dumps(out, indent=1))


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
    """pnp_heldobj.scene_xml for m* layouts (training scanned objects); every other layout unchanged"""
    c = P.CFG[config]
    if not (config.startswith("m") and "mesh" in c):
        return _scene_xml0(config)
    import tempfile
    import uncertainty_monitor_dev as um
    from jenga_short_held_tails import extract_sim
    base = Path(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="pnp_"))).parent
    out = base / f"panda_pnp_setup_{P._xml_tag(config)}_m.xml"
    if not out.exists():
        O = _objs(); names = [c["mesh"]] + [e[2]["mesh"] for e in c["nb"]]
        bodies = [f'    <body name="obj" pos="0 0 0"><joint type="free"/>{H._geoms(names[0], O[names[0]], visual=True)}</body>']
        qpos = [f"{P.PICK[0]} {P.PICK[1]} {P.TABLE_Z + c['half'][2] + 0.0005} 1 0 0 0"]
        for i, (n, nm) in enumerate(zip(P.nbs(config), names[1:])):
            bodies.append(f'    <body name="n{i}" pos="0 0 0"><joint type="free"/>{H._geoms(nm, O[nm], visual=True)}</body>')
            qpos.append(f"0.56 {0.05 + 0.08 * (i + 1)} {P.TABLE_Z + n['half'][2] + 0.0005} 1 0 0 0")
        tp = P.shift(config) + [0.5, 0.0]
        xml = P.SCENE.format(bodies="\n".join(bodies), qpos=" ".join(qpos), table_pos=f"{tp[0]:g} {tp[1]:g} 0")
        xml = xml.replace("</asset>", "".join(H._assets(nm, O[nm]) for nm in sorted(set(names))) + "</asset>", 1)
        tmp = out.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(xml); tmp.replace(out)
    return out


P.scene_xml = scene_xml
NAMES = register()


def _sample_m(rng, O):
    """pnp_heldobj.sample with the 34 training objects"""
    saved = H.OBJECTS
    try:
        H.OBJECTS = list(TRAIN); return H.sample(rng, O)
    finally:
        H.OBJECTS = saved


def _check(args):
    import gen_clutter as GC
    name, c = args
    try:
        return name, bool(GC.scene_ok(name, c))
    except Exception as e:  # noqa: BLE001  (a scene that fails to build is just dropped)
        return name, False


def gen():
    import multiprocessing as mp
    import gen_clutter as GC
    O = _objs(); rng = np.random.default_rng(SEED); out = {}; log = {"g": [0, 0], "m": [0, 0]}
    for fam, n in (("g", N_G), ("m", N_M)):
        while sum(1 for k in out if k[0] == fam) < n:
            need = n - sum(1 for k in out if k[0] == fam); cands = []
            while len(cands) < int(need * 1.3) + 8:
                c = GC.sample(rng, 1, 7, corridor=True) if fam == "g" else _sample_m(rng, O)
                if c is not None:
                    cands.append(c)
            base = sum(log[fam]); named = [(f"{fam}{base + i:04d}", c) for i, c in enumerate(cands)]
            with mp.get_context("spawn").Pool(24) as pool:
                ok = dict(pool.map(_check, named))
            for nm, c in named:
                log[fam][0 if ok[nm] else 1] += 1
                k = sum(1 for q in out if q[0] == fam)
                if ok[nm] and k < n:
                    out[f"{fam}{k:03d}"] = c
            print(fam, "kept", sum(1 for k in out if k[0] == fam), "of", n, "| scene check passed / failed", log[fam], flush=True)
    LAY_FILE.write_text(json.dumps({"layouts": out, "seed": SEED, "scene_check": log, "gate": "none (training scenes)"}, indent=1))
    print("wrote", LAY_FILE, len(out), "layouts", flush=True)


def _job(args):
    import wm_site as WS
    try:
        g = WS.job(args); g["config"] = args[0]
        for k in ("X", "U"):                                  # float32 guard (site data is float32)
            if g[k] is not None:
                g[k] = g[k].astype(np.float32)
        return g
    except Exception as e:  # noqa: BLE001
        return {"seed": int(args[1]), "config": args[0], "error": repr(e)[:300]}


def _save(config, got):
    ok = sorted((g for g in got if "error" not in g), key=lambda g: g["seed"]); errs = [g for g in got if "error" in g]
    if not ok:
        return {"layout": config, "episodes": 0, "errors": len(errs)}
    lens = [len(g["a"]) for g in ok]; b = [g for g in ok if g["X"] is not None]
    D = dict(s=np.concatenate([g["s"] for g in ok]), a=np.concatenate([g["a"] for g in ok]), ep_start=np.r_[0, np.cumsum(lens)],
             seed=np.array([g["seed"] for g in ok]), static=ok[0]["static"], success=np.array([g["res"]["success"] for g in ok], bool),
             fail=np.array([g["res"]["fail"] for g in ok], bool))
    if b:
        M = np.concatenate([g["M"] for g in b])
        D.update(X=np.concatenate([g["X"] for g in b]), U=np.concatenate([g["U"] for g in b]), S=np.repeat(ok[0]["static"][None], len(M), 0),
                 scene=M[:, 0], bundle=M[:, 1], variant=M[:, 2], bfail=M[:, 3], mixed=M[:, 4])
    tmp = SC / f"{config}.tmp.npz"; np.savez(tmp, **D); tmp.replace(SC / f"{config}.npz")
    return {"layout": config, "episodes": len(ok), "errors": len(errs), "commands": int(sum(lens)), "success": int(D["success"].sum()),
            "fail": int(D["fail"].sum()), "bundle_windows": int(len(D["X"])) if b else 0}


def record(n, procs):
    import multiprocessing as mp
    SC.mkdir(parents=True, exist_ok=True); t0 = time.time()
    todo = [c for c in NAMES if not (SC / f"{c}.npz").exists()]
    tasks = [(c, SEED0 + i) for c in todo for i in range(n)]; buf = {c: [] for c in todo}; done = 0; summ = []
    print("record", len(todo), "of", len(NAMES), "scenes x", n, "episodes =", len(tasks), "jobs,", procs, "workers", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=50) as pool:
        for g in pool.imap_unordered(_job, tasks, chunksize=1):
            c = g["config"]
            buf[c].append(g)
            if len(buf[c]) == n:
                s = _save(c, buf.pop(c)); summ.append(s); done += 1
                with open(OUT / "record_summary.jsonl", "a") as f:
                    f.write(json.dumps(s) + "\n")
                if done % 10 == 0 or done == len(todo):
                    print("scenes", done, "of", len(todo), "wall_s", round(time.time() - t0), "last", json.dumps(s), flush=True)
    print("RECORD_DONE scenes", done, "wall_s", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(int(a[1]), int(a[2]))
    else:
        {"measure": measure, "gen": gen}[a[0]]()
