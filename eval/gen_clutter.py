"""Clutter layouts for the scaling sweep (user 2026-11-18): 100 training layouts c000-c099 (nested sets 10 / 30 / 100 = the first n) and
a clutter test set t0-t4 (5-7 neighbours). No task gate for training layouts (generic play needs no task policy); a scene check only:
reset + 1 s settle on 5 seeds, no object moves > 5 mm or tilts > 10 deg (no overlaps). Test layouts also pass the fair-test rule for
the pick-and-place policy (policy alone >= 70% success on 50 gate episodes, seeds 900000+).
Per layout: object box (70%) or cylinder; 1-7 neighbours (test: 5-7), each box (75%, yaw +-30 deg) or cylinder; neighbours around the
target spot at a random angle, touching distance + 0-60 mm (VARY gaps add 0-25 mm per episode), no two closer than 8 mm (bounding circles),
none near the pick spot or off the table; test layouts keep the hand's approach side (within 70 deg of -x) clear; target spot anywhere reachable (20% at the far edge); whole scene shifted +-4 cm (= robot base moved).
usage: PNP_VARY=1 MUJOCO_GL=egl python eval/gen_clutter.py gen | test | pictures"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

FILE = P.OUT / "layouts_clutter.json"


def radius_along(half, shape, ang):
    """extent of a footprint along direction ang (box axis-aligned approximation; cylinder: radius)"""
    return half[0] if shape == "cylinder" else abs(np.cos(ang)) * half[0] + abs(np.sin(ang)) * half[1]


def sample(rng, kmin=1, kmax=7, corridor=False):
    u = lambda a, b: float(rng.uniform(a, b))
    oshape = "box" if rng.random() < 0.7 else "cylinder"
    if oshape == "box":
        half = [u(0.008, 0.022), u(0.009, 0.013), u(0.012, 0.04)]
    else:
        r = u(0.009, 0.013); half = [r, r, u(0.015, 0.04)]
    grasp = min(1.4 * half[2], 2 * half[2] - 0.006)
    edge = rng.random() < 0.2
    T = [u(0.60, 0.64), u(-0.02, 0.10)] if edge else [u(0.52, 0.62), u(-0.02, 0.10)]
    sh = [u(-0.04, 0.04), u(-0.04, 0.04)]
    k = int(rng.integers(kmin, kmax + 1)); nb = []; placed = []
    for _ in range(2000):
        if len(nb) == k:
            break
        s = "box" if rng.random() < 0.75 else "cylinder"
        if s == "box":
            h = [u(0.008, 0.03), u(0.008, 0.03), u(0.015, 0.05)]; yaw = u(-30, 30)
        else:
            r = u(0.008, 0.02); h = [r, r, u(0.015, 0.05)]; yaw = 0.0
        ang = u(0, 2 * np.pi)
        if corridor and np.cos(ang - np.pi) > np.cos(np.radians(70)):          # test layouts: keep the hand's approach side (-x) clear
            continue
        d = radius_along(half, oshape, ang) + radius_along(h, s, ang) + 0.006 + u(0.0, 0.06)
        off = np.array([np.cos(ang), np.sin(ang)]) * d; p = np.array(T) + off; rb = float(np.hypot(h[0], h[1]))
        far = P.EDGE_X - (0.0 if edge else 0.0)
        if not (0.40 + rb < p[0] < far - 0.002 and -0.35 < p[1] < 0.35):
            continue
        if np.linalg.norm(p - P.PICK) < rb + 0.06:
            continue
        if any(np.linalg.norm(p - q) < rb + rq + 0.008 for q, rq in placed):
            continue
        placed.append((p, rb)); nb.append([[round(x, 4) for x in h], "off", {"shape": s, "off": [round(float(off[0]), 4), round(float(off[1]), 4)], "yaw": round(yaw, 1)}])
    if len(nb) < kmin:
        return None
    return {"shape": oshape, "half": [round(x, 4) for x in half], "grasp": round(grasp, 4), "T": [round(t, 4) for t in T], "nb": nb, "shift": [round(x, 4) for x in sh]}


def scene_ok(name, cfg):
    import pnp_task as P2
    P2.CFG[name] = {**cfg, "half": tuple(cfg["half"]), "T": tuple(cfg["T"]), "nb": [(tuple(e[0]), e[1], e[2]) for e in cfg["nb"]]}
    if name not in P2.ALL_CONFIGS:
        P2.ALL_CONFIGS = P2.ALL_CONFIGS + [name]
    for seed in range(5):
        sim = P2.PnpSim(name); sim.reset(seed); p0 = sim.data.xpos[sim.bodies].copy()
        for _ in range(10):
            sim.execute(P2.hold_action(sim))
        moved = float(np.abs(sim.data.xpos[sim.bodies] - p0).max()); tilt = float(P2.tilts(sim).max()); sim.close()
        if moved > 0.005 or tilt > 10:
            return False
    return True


def check_job(args):
    return args[0], scene_ok(*args)


def gate_job(args):
    name, cfg, seed = args
    import gen_layouts as GL
    return GL.gate_job((name, cfg, seed))


def gen():
    import multiprocessing as mp
    rng = np.random.default_rng(20261118); out = {}
    cands = []
    while len(cands) < 160:
        c = sample(rng)
        if c is not None:
            cands.append(c)
    with mp.get_context("spawn").Pool(24) as pool:
        ok = pool.map(check_job, [(f"c{i:03d}", c) for i, c in enumerate(cands)])
    good = [c for (n, o), c in zip(ok, cands) if o]
    print("scene check: kept", len(good), "of", len(cands), flush=True)
    for i, c in enumerate(good[:100]):
        out[f"c{i:03d}"] = c
    test = {}; trng = np.random.default_rng(20261119); tries = 0
    while len(test) < 5 and tries < 300:
        tries += 1; c = sample(trng, 5, 7, corridor=True); name = f"t{len(test)}"
        if c is None or not scene_ok(name, c):
            continue
        with mp.get_context("spawn").Pool(16) as pool:
            res = pool.map(gate_job, [(name, c, 900000 + i) for i in range(50)])
        succ = float(np.mean([r[1] for r in res])); fail = float(np.mean([r[2] for r in res]))
        print(name, "try", tries, "neighbours", len(c["nb"]), "policy success", round(succ, 3), "fail", round(fail, 3), flush=True)
        if succ >= 0.70:
            c["gate"] = {"success": round(succ, 3), "fail": round(fail, 3)}; test[name] = c
    out.update(test)
    FILE.write_text(json.dumps({"layouts": out, "seed": 20261118, "test_seed": 20261119, "n_train": 100, "test": sorted(test)}, indent=1))
    print("wrote", FILE, "train", sum(1 for k in out if k.startswith("c")), "test", sorted(test), flush=True)


def pictures():
    import mujoco
    from PIL import Image, ImageDraw
    names = [n for n in P.ALL_CONFIGS if n.startswith("t")] + [n for n in P.ALL_CONFIGS if n.startswith("c")][:20]
    W_, H_ = 320, 240; cols = 5; ims = []
    for name in names:
        sim = P.PnpSim(name); sim.reset(0); r = mujoco.Renderer(sim.model, H_, W_); r.update_scene(sim.data, camera=P.camera(mujoco)); ims.append((name, Image.fromarray(r.render()))); r.close(); sim.close()
    rows = (len(ims) + cols - 1) // cols; strip = Image.new("RGB", (W_ * cols, (H_ + 20) * rows), (255, 255, 255)); d = ImageDraw.Draw(strip)
    for i, (name, im) in enumerate(ims):
        x, y = (i % cols) * W_, (i // cols) * (H_ + 20); strip.paste(im, (x, y + 20)); n = P.CFG[name]
        d.text((x + 6, y + 4), f"{name} ({n['shape']}, {len(n['nb'])} nb{', test' if name.startswith('t') else ''})", fill=(0, 0, 0))
    o = P.OUT / "layouts_clutter.png"; strip.save(o); print("wrote", o, flush=True)


if __name__ == "__main__":
    {"gen": gen, "pictures": pictures}[sys.argv[1]]()
