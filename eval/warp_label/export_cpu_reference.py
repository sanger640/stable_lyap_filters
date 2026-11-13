"""Reference for verify_restore.py (run in dp_venv, the real PnpSim on mujoco 3.13): for a few states per layout, the simulator
right after pnp_wm.restore_rec and after pnp_wm.perception_shift for the first 4 copies' seeds of pnp_chunk.label_job.
  cd <repo> && dp_venv/bin/python -B eval/warp_label/export_cpu_reference.py <out.npz> [n per layout]"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402
import pnp_chunk as C  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

out = {}; n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
for key in KY.subset(n):
    e, config, k = key; sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([C.SEED, P.CONFIGS.index(config), e, k]); rng.uniform(-C.SHIFT, C.SHIFT, (C.K_SHIFT, 3)); tag = f"{e}:{config}:{k}"
    W.restore_rec(sim, S, i); d = sim.data
    out[tag + "|restore"] = np.concatenate([d.qpos, d.qvel, d.ctrl, d.qacc_warmstart, [d.time], d.site_xpos[sim.site], d.xpos[sim.bodies].ravel(),
                                            sim.target, sim.orientation, [sim.gripper], [float(P.held(sim))]])
    for c in range(4):
        seed = int(rng.integers(2 ** 31)); rng.integers(64)
        W.restore_rec(sim, S, i); es = W.perception_shift(sim, np.random.default_rng(seed))
        out[tag + f"|shift{c}"] = np.concatenate([es.ravel(), d.qpos, d.qacc_warmstart, d.xpos[sim.bodies].ravel(), d.site_xpos[sim.site]])
np.savez(sys.argv[1], **out); print("saved", len(out), "arrays ->", sys.argv[1])
