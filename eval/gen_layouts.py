"""Generated training layouts F-O (user 2026-11-17, roadmap step 2): 7 box-object and 3 cylinder-object layouts, drawn from the ranges
the user approved, each kept only if it passes a sanity gate (50 policy-alone episodes, PNP_VARY=1 gaps: success >= 85% and failures
(definition v2) between 3% and 60%, so the layout is doable but has something to learn). Writes results/pnp/layouts_gen.json, which
pnp_task loads at import. A-E stay the test layouts.
usage: PNP_VARY=1 python eval/gen_layouts.py gen | pictures"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

NAMES, SHAPES = "FGHIJKLMNO", ["box"] * 7 + ["cylinder"] * 3
EDGE_NAME = None                                        # no forced edge layout: an edge draw failed the gate 9 times (the policy pushes the overhanging neighbour off; user-approved ranges otherwise)
GATE_N, GATE_SEED0 = 50, 900000
OK_SUCCESS, FAIL_RANGE = 0.85, (0.03, 0.60)


def sample(rng, name, shape):
    u = lambda a, b: round(float(rng.uniform(a, b)), 4)
    if shape == "box":
        half = (u(0.008, 0.022), u(0.009, 0.013), u(0.012, 0.04))
    else:
        r = u(0.009, 0.013); half = (r, r, u(0.015, 0.04))
    grasp = round(min(1.4 * half[2], 2 * half[2] - 0.006), 4)
    k = int(rng.integers(1, 4)); sides = list(rng.choice(["x", "+y", "-y"], k, replace=False))
    if name == EDGE_NAME and "x" not in sides:
        sides[0] = "x"
    sides.sort(key=lambda s: s != "x")                  # a neighbour behind goes first (the edge rule reads it)
    nb = []
    for sd in sides:
        h = (u(0.008, 0.0125), u(0.015, 0.03), u(0.02, 0.05)) if sd == "x" else (u(0.01, 0.03), u(0.008, 0.0125), u(0.02, 0.05))
        nb.append([list(h), str(sd)])
    T = None if name == EDGE_NAME else [u(0.54, 0.58), u(0.03, 0.07)]
    return {"shape": shape, "half": list(half), "grasp": grasp, "T": T, "nb": nb}


def gate_job(args):
    name, cfg, seed = args
    import pnp_task as P2
    import pnp_wm as W
    P2.CFG[name] = {**cfg, "half": tuple(cfg["half"]), "T": None if cfg["T"] is None else tuple(cfg["T"]), "nb": [(tuple(e[0]), e[1]) + ((e[2],) if len(e) > 2 else ()) for e in cfg["nb"]]}
    if name not in P2.ALL_CONFIGS:
        P2.ALL_CONFIGS = P2.ALL_CONFIGS + [name]
    sim = P2.PnpSim(name)
    try:
        r = P2.run_episode(sim, seed, W.NOISE, None)
    finally:
        sim.close()
    return name, bool(r["success"]), bool(r["fail"] or r.get("obj_tilt", 0.0) >= P2.TOPPLE_DEG)


def gen():
    import multiprocessing as mp
    rng = np.random.default_rng(20261117); out, gate, tries = {}, {}, {}
    for name, shape in zip(NAMES, SHAPES):
        for t in range(12):
            cfg = sample(rng, name, shape)
            with mp.get_context("spawn").Pool(16) as pool:
                res = pool.map(gate_job, [(name, cfg, GATE_SEED0 + i) for i in range(GATE_N)])
            succ = np.mean([r[1] for r in res]); fail = np.mean([r[2] for r in res])
            ok = succ >= OK_SUCCESS and FAIL_RANGE[0] <= fail <= FAIL_RANGE[1]
            print(name, "try", t, json.dumps(cfg), "success", round(succ, 3), "fail", round(fail, 3), "KEEP" if ok else "redraw", flush=True)
            if ok:
                out[name] = cfg; gate[name] = {"success": round(float(succ), 3), "fail": round(float(fail), 3), "tries": t + 1}; break
        else:
            raise RuntimeError(f"no valid layout for {name} in 12 tries")
    P.GEN_FILE.write_text(json.dumps({"layouts": out, "gate": gate, "seed": 20261117, "gate_n": GATE_N,
                                      "rule": f"success >= {OK_SUCCESS}, failures (v2) in {FAIL_RANGE}"}, indent=1)); print("wrote", P.GEN_FILE, flush=True)


def pictures():
    """one frame per layout at its start (fixed camera), in a strip: results/pnp/layouts_gen.png"""
    import mujoco
    from PIL import Image
    ims = []
    for name in P.ALL_CONFIGS:
        sim = P.PnpSim(name); sim.reset(0); r = mujoco.Renderer(sim.model, 240, 320)
        r.update_scene(sim.data, camera=P.camera(mujoco)); ims.append((name, Image.fromarray(r.render()))); r.close(); sim.close()
    W_, H_ = 320, 240; cols = 5; rows = (len(ims) + cols - 1) // cols; strip = Image.new("RGB", (W_ * cols, (H_ + 20) * rows), (255, 255, 255))
    from PIL import ImageDraw
    d = ImageDraw.Draw(strip)
    for i, (name, im) in enumerate(ims):
        x, y = (i % cols) * W_, (i // cols) * (H_ + 20); strip.paste(im, (x, y + 20)); d.text((x + 6, y + 4), f"{name} ({P.CFG[name]['shape']}, {len(P.CFG[name]['nb'])} nb)", fill=(0, 0, 0))
    out = P.OUT / "layouts_gen.png"; strip.save(out); print("wrote", out, flush=True)


if __name__ == "__main__":
    {"gen": gen, "pictures": pictures}[sys.argv[1]]()
