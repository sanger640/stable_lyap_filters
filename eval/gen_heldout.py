"""Held-out generated clutter layouts h00-h49 (user 2026-11-23: "choose [the headline critic] based on held-out generated layouts";
pnp_protocol state_filter_v2.heldout_layouts). Same generator as the training layouts (eval/gen_clutter.sample: 1-7 neighbours, box 70% /
cylinder object), a new seed (20261123), the hand's approach side kept clear and the clutter test set's fair-test gate (policy alone >= 70%
success on 50 gate episodes, seeds 900000+). No critic has seen them.
The layouts live in results/pnp/layouts_heldout.json and are registered here at import (appended after every other layout, so existing layout
indices and random streams are unchanged), before pnp_rss / pnp_sjf build their layout tables; pnp_task itself is not edited.
usage: PNP_VARY=1 python eval/gen_heldout.py gen | pictures
       <the usual pnp_rss env> python eval/gen_heldout.py run <tag> <seed0> <n> [procs]     (runs all 50 layouts through eval/pnp_rss.py)"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402

FILE = P.OUT / "layouts_heldout.json"
N, SEED, GATE_N, GATE_MIN = 50, 20261123, 50, 0.70


def register():
    if not FILE.exists():
        return []
    lay = json.loads(FILE.read_text())["layouts"]
    for k in sorted(lay):
        g = lay[k]; P.CFG[k] = {**g, "half": tuple(g["half"]), "T": tuple(g["T"]), "nb": [(tuple(e[0]), e[1]) + ((e[2],) if len(e) > 2 else ()) for e in g["nb"]]}
        if k not in P.ALL_CONFIGS:
            P.ALL_CONFIGS = P.ALL_CONFIGS + [k]
    return sorted(lay)


NAMES = register()
if NAMES and len(sys.argv) > 1 and sys.argv[1] == "run" or os.environ.get("HELDOUT_RUN"):
    os.environ["HELDOUT_RUN"] = "1"                       # spawn workers re-import this file as __mp_main__ without argv
    P.CONFIGS = P._Layouts(NAMES)
    import pnp_rss  # noqa: E402,F401  (after the layouts are registered: the filter's patches must also load in every spawn worker)


def gen():
    import multiprocessing as mp
    import gen_clutter as GC
    rng = np.random.default_rng(SEED); out = {}; tries = 0; log = []
    while len(out) < N and tries < 400:
        tries += 1; c = GC.sample(rng, 1, 7, corridor=True); name = f"h{len(out):02d}"
        if c is None or not GC.scene_ok(name, c):
            continue
        with mp.get_context("spawn").Pool(16) as pool:
            res = pool.map(GC.gate_job, [(name, c, 900000 + i) for i in range(GATE_N)])
        succ = float(np.mean([r[1] for r in res])); fail = float(np.mean([r[2] for r in res]))
        log.append({"try": tries, "neighbours": len(c["nb"]), "success": round(succ, 3), "fail": round(fail, 3), "kept": succ >= GATE_MIN})
        print(name, "try", tries, "neighbours", len(c["nb"]), "policy success", round(succ, 3), "fail", round(fail, 3), "kept" if succ >= GATE_MIN else "", flush=True)
        if succ >= GATE_MIN:
            c["gate"] = {"success": round(succ, 3), "fail": round(fail, 3)}; out[name] = c
    FILE.write_text(json.dumps({"layouts": out, "seed": SEED, "gate": f"policy alone >= {GATE_MIN} success on {GATE_N} episodes (seeds 900000+)", "tries": log}, indent=1))
    print("wrote", FILE, len(out), "layouts in", tries, "tries; mean gate failure", round(float(np.mean([c["gate"]["fail"] for c in out.values()])), 3), flush=True)


def pictures():
    import mujoco
    from PIL import Image, ImageDraw
    W_, H_, cols = 256, 192, 10; ims = []
    for name in NAMES:
        sim = P.PnpSim(name); sim.reset(0); r = mujoco.Renderer(sim.model, H_, W_); r.update_scene(sim.data, camera=P.camera(mujoco)); ims.append((name, Image.fromarray(r.render()))); r.close(); sim.close()
    rows = (len(ims) + cols - 1) // cols; strip = Image.new("RGB", (W_ * cols, (H_ + 18) * rows), (255, 255, 255)); d = ImageDraw.Draw(strip)
    for i, (name, im) in enumerate(ims):
        x, y = (i % cols) * W_, (i // cols) * (H_ + 18); strip.paste(im, (x, y + 18)); c = P.CFG[name]
        d.text((x + 4, y + 3), f"{name} {c['shape']}, {len(c['nb'])} nb, policy fail {c['gate']['fail']:.2f}", fill=(0, 0, 0))
    o = P.OUT / "layouts_heldout.png"; strip.save(o); print("wrote", o, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        import pnp_rss as R
        R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
    else:
        {"gen": gen, "pictures": pictures}[a[0]]()
