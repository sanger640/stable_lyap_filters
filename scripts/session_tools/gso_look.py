import sys, numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import mujoco
from PIL import Image, ImageDraw
import wm_gso as G, pnp_task as P
rng = np.random.default_rng(int(sys.argv[2])); rows = []
for sc in range(3):
    while True:
        spec = G.sample_scene(rng); sim = G.gso_sim(spec, "look")
        if G.settle(sim): break
    r = mujoco.Renderer(sim.model, 300, 300); cam = P.camera(mujoco); ag = G.Agent(sim, rng); fr = []
    for c in range(150):
        u = ag.next(); sim.execute(u)
        if c % 25 == 0:
            r.update_scene(sim.data, camera=cam); im = Image.fromarray(r.render()); ImageDraw.Draw(im).text((4, 4), f"scene {sc} t={c/10:.1f}s {ag.kind}", fill=(0, 0, 0)); fr.append(im)
    r.close(); rows.append(fr)
sheet = Image.new("RGB", (300 * 6, 300 * 3), (255, 255, 255))
for i, fr in enumerate(rows):
    for j, im in enumerate(fr[:6]): sheet.paste(im, (300 * j, 300 * i))
sheet.save(sys.argv[1])
