"""Is a recorded mujoco 3.13 snapshot restored correctly (a) by this env's CPU MuJoCo through the repo's own pnp_task.restore
and pnp_wm.perception_shift, and (b) per world on the GPU by warp_sim.WarpPnp.load? Compared with export_cpu_reference.py.
  cd <repo> && env -u PYTHONPATH PYTHONNOUSERSITE=1 <probe python> -B eval/warp_label/verify_restore.py <reference.npz>"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import warp_label as WL  # noqa: E402
import warp_sim as WS  # noqa: E402

ref = dict(np.load(sys.argv[1])); xmls = WS.scene_xmls(); WL._init(False, xmls)
import pnp_task as P  # noqa: E402
import pnp_wm as _W  # noqa: E402
WL.W_run = lambda e, c: _W.run_file(_W.TRAIN_TAG, e, c)
keys = sorted({tuple(t.split("|")[0].split(":")) for t in ref}); keys = [(int(a), b, int(c)) for a, b, c in keys]
worst = {}
def upd(name, v):
    worst[name] = max(worst.get(name, 0.0), float(np.max(np.abs(v))) if np.size(v) else 0.0)
for config in P.CONFIGS:
    ks = [k for k in keys if k[1] == config]; sts = [WL.prep(k) for k in ks]; sim_c = WL._G["sims"][config]; nq, nv, nb = sim_c.model.nq, sim_c.model.nv, len(sim_c.bodies)
    # (a) CPU of this env: restore
    for k, st in zip(ks, sts):
        e, c, kk = k; tag = f"{e}:{c}:{kk}"; S = dict(np.load(WL.W_run(e, c))); i = int(np.flatnonzero(S["chunk_index"] == kk)[0])
        P.restore(sim_c, (S["state"][i], S["target"][i], float(S["gripper"][i]), S["orientation"][i], S["T"][i])); d = sim_c.data; r = ref[tag + "|restore"]; o = 0
        for name, v in (("cpu restore qpos", d.qpos), ("cpu restore qvel", d.qvel), ("cpu restore ctrl", d.ctrl), ("cpu restore warmstart", d.qacc_warmstart),
                        ("cpu restore time", [d.time]), ("cpu restore site_xpos (m)", d.site_xpos[sim_c.site]), ("cpu restore object xpos (m)", d.xpos[sim_c.bodies].ravel()),
                        ("cpu restore target", sim_c.target), ("cpu restore orientation", sim_c.orientation), ("cpu restore gripper", [sim_c.gripper]),
                        ("cpu restore held flag", [float(P.held(sim_c))])):
            v = np.asarray(v, float).ravel(); upd(name, v - r[o:o + len(v)]); o += len(v)
        for cpy in range(4):
            r = ref[tag + f"|shift{cpy}"]; upd("perception shift e (m)", st["shifts"][cpy].ravel() - r[:2 * nb]); upd("cpu shifted qpos", st["qpos"][cpy] - r[2 * nb:2 * nb + nq])
            upd("cpu shifted warmstart", st["warm"][cpy] - r[2 * nb + nq:2 * nb + nq + nv])
    # (b) GPU: world w = copy w % 4 of state w // 4, straight after load()
    W = 4 * len(ks); sim = WS.WarpPnp(config, xmls[config], W); sim.warm()
    cat = lambda f: np.concatenate([f(s) for s in sts])                                                      # noqa: E731
    sim.load(cat(lambda s: s["qpos"][:4]), cat(lambda s: s["qvel"][:4]), cat(lambda s: s["ctrl"][:4]), cat(lambda s: s["warm"][:4]), cat(lambda s: s["time"][:4]),
             cat(lambda s: np.tile(s["hold"][:3], (4, 1))), cat(lambda s: np.tile(s["orientation"], (4, 1))), cat(lambda s: np.full(4, s["gripper"])))
    g = dict(qpos=sim.d.qpos.numpy(), qvel=sim.d.qvel.numpy(), ctrl=sim.d.ctrl.numpy(), warm=sim.d.qacc_warmstart.numpy(), xpos=sim.d.xpos.numpy()[:, sim.bodies],
             site=sim.d.site_xpos.numpy()[:, sim.site], target=sim.target.numpy(), grip=sim.grip.numpy(), rt=sim.rt.numpy())
    for si, (k, st) in enumerate(zip(ks, sts)):
        tag = f"{k[0]}:{k[1]}:{k[2]}"; r0 = ref[tag + "|restore"]
        for cpy in range(4):
            w = 4 * si + cpy; r = ref[tag + f"|shift{cpy}"]; o = 2 * nb
            upd("gpu qpos vs dp_venv shifted qpos", g["qpos"][w] - r[o:o + nq]); upd("gpu warmstart vs dp_venv", g["warm"][w] - r[o + nq:o + nq + nv])
            upd("gpu object xpos vs dp_venv (m)", g["xpos"][w].ravel() - r[o + nq + nv:o + nq + nv + 3 * nb]); upd("gpu site_xpos vs dp_venv (m)", g["site"][w] - r[-3:])
            upd("gpu qvel vs dp_venv", g["qvel"][w] - r0[nq:nq + nv]); upd("gpu ctrl vs dp_venv", g["ctrl"][w] - r0[nq + nv:nq + nv + 8])
            t0 = nq + 2 * nv + 8 + 1 + 3 + 3 * nb
            upd("gpu target vs float32(dp_venv target)", g["target"][w] - r0[t0:t0 + 3].astype(np.float32)); upd("gpu gripper vs dp_venv", g["grip"][w] - r0[t0 + 7])
            upd("gpu commanded rotation vs quat2Mat(dp_venv orientation)", g["rt"][w] - WS.quat2mat(r0[t0 + 3:t0 + 7]))
    sim.graph = None; del sim
print(f"{len(keys)} states x 4 copies; largest absolute difference from the dp_venv (mujoco 3.13) reference:")
for k, v in worst.items():
    print(f"  {k:58s} {v:.3e}")
