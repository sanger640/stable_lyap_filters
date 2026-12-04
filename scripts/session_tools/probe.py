import sys, time, os
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import numpy as np
import pnp_ibe as IB
J = IB.J; P = J.P; SD = J.SD
print("TAG", J.TAG, "SACF", J.SACF, "GAMMA", J.GAMMA_CBF, "NO", J.NO, "LM", J.LM, "DD", J.DD, "GRIP", J.GRIP, J.GRIP_KEEP, "CLIP", J.CLIP, "MAX_STEP", J.MAX_STEP, "SKIP", IB.V2.SKIP_LOST, "THR", IB.V2.THR)
print("CONFIGS", list(P.CONFIGS), P.CONFIGS.index("B"), "ALL", P.ALL_CONFIGS[:6], len(P.ALL_CONFIGS))
sim = J.W.cpu_sim("B"); sim.reset(140000)
print("dt", sim.model.opt.timestep, "spa", sim.steps_per_action, "cone", sim.model.opt.cone, "impratio", sim.model.opt.impratio)
b = sim.bodies[1]; g = [i for i in range(sim.model.ngeom) if sim.model.geom_bodyid[i] == b]
print("nb geom", g, sim.model.geom_size[g], "friction", sim.model.geom_friction[g], "table friction", sim.model.geom_friction[sim.model.geom("floor").id], "mass", sim.model.body_mass[b])
print("solref", sim.model.geom_solref[g], "margin", sim.model.geom_margin[g])
print("obj pos", sim.data.xpos[sim.bodies[0]], "nb pos", sim.data.xpos[b], "nb quat", sim.data.xquat[b])
print("hand target", sim.target, "site", sim.data.site_xpos[sim.site], "grip", sim.gripper)
for n in ("left_finger", "right_finger", "hand"):
    try: print(n, sim.data.xpos[sim.model.body(n).id])
    except Exception as e: print(n, e)
t0 = time.time()
for _ in range(20): sim.execute(P.hold_action(sim))
print("20 exec s", time.time() - t0)
import torch; torch.set_num_threads(1)
t0 = time.time(); F = IB.FilterIBE(dev="cpu"); print("filter load s", time.time() - t0)
x = SD.state(sim); X = torch.as_tensor(x[None]); cfg = torch.full((8,), 1)
with torch.no_grad():
    v = F.V(X, cfg[:1]); A = torch.as_tensor(np.stack([P.hold_action(sim)] * 2)); xs = J.perceive(X.repeat(8, 1), F.rng)
    q = F.V.q(xs, cfg, IB.V2.d_policy(xs, A[None].expand(8, -1, -1)))
print("V", float(v), "q", q.numpy(), "x len", len(x))
