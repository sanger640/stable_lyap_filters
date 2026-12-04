import sys; sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import numpy as np, sep_phase as S
IB, J, P, SD = S._mods()
sim, snap, b, half, xy0 = S.base_sim(); print(half, xy0)
for th, w in [(0, 0), (5, 0), (9.09, 0), (15, -2.0), (5, 2.5)]:
    S.set_state(sim, snap, b, half, xy0, th, w)
    R = sim.data.xmat[b].reshape(3, 3); p = sim.data.xpos[b]; hx, hy, hz = half
    cz = [p[2] + (R @ np.array([sx*hx, 0, -hz]))[2] - P.TABLE_Z for sx in (-1, 1)]
    vel = np.zeros(6); sim.mj.mj_objectVelocity(sim.model, sim.data, sim.mj.mjtObj.mjOBJ_BODY, b, vel, 0)
    e = p + R @ np.array([hx, 0, -hz]); ve = vel[3:] + np.cross(vel[:3], e - p)
    print(th, w, "tilt", P.tilts(sim)[1].round(3), "corner z mm", np.round(np.array(cz)*1000, 4), "edge vel", ve.round(5), "ncon", sim.data.ncon)
    traj = []
    for _ in range(20):
        sim.execute(P.hold_action(sim)); traj.append(P.tilts(sim)[1])
    print("   tilt traj", np.round(traj[::2], 1), P.failure(sim)[1])
