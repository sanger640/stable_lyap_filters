import sys; sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import numpy as np, sep_phase as S
IB, J, P, SD = S._mods()
sim, snap, b, half, xy0 = S.base_sim(); res = []
for sub in (1, 5):
    S.set_state(sim, snap, b, half, xy0, 7.0, 1.2); spa = sim.steps_per_action; sim.steps_per_action = spa // sub
    for _ in range(20 * sub): sim.execute(P.hold_action(sim))
    sim.steps_per_action = spa; res.append(sim.data.qpos.copy())
print("identical", np.array_equal(res[0], res[1]), np.abs(res[0] - res[1]).max())
