import sys, json, numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import pnp_heldobj as H, pnp_task as P, gen_clutter as GC, pnp_wm as W
O = H._objs(); rng = np.random.default_rng(int(sys.argv[1]))
for t in range(6):
    c = H.sample(rng, O)
    if c is None or not GC.scene_ok(f"kdiag{t}", c): print("scene not ok"); continue
    name = f"kdiag{t}"; P.CFG[name] = {**c, "half": tuple(c["half"]), "T": tuple(c["T"]), "nb": [(tuple(e[0]), e[1], e[2]) for e in c["nb"]]}
    for s in range(3):
        sim = P.PnpSim(name); r = P.run_episode(sim, 900000 + s, W.NOISE, None); sim.close()
        print(name, c["mesh"][:20], "half", c["half"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ("success", "fail", "neighbour_toppled", "neighbour_off_table", "object_off_table", "released", "obj_tilt", "obj_dist_mm", "max_neighbour_tilt")}, flush=True)
