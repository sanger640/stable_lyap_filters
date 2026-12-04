import sys, numpy as np
sys.path.insert(0, "eval")
import wm_gso as G
r = np.random.default_rng(0); spec = G.sample_scene(r, "train"); sim = G.gso_sim(spec, "fp"); G.settle(sim)
m, d = sim.model, sim.data
for grip in (-1.0, 1.0):
    for _ in range(15):
        sim.execute(np.r_[sim.target, grip].astype(np.float32))
    R = d.site_xmat[sim.site].reshape(3, 3); hp = d.site_xpos[sim.site]
    print("grip", grip, "opening", round(d.qpos[7] + d.qpos[8], 4))
    for n in ("left_finger", "right_finger", "hand"):
        b = m.body(n).id; print(" ", n, "body in site frame", (R.T @ (d.xpos[b] - hp)).round(4))
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b in (m.body("left_finger").id, m.body("right_finger").id) and m.geom_contype[g]:
            lo = R.T @ (d.geom_xpos[g] - hp); print("   geom", g, m.geom_type[g], "size", m.geom_size[g].round(4), "centre in site frame", lo.round(4))
