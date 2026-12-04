"""record combined turn+tilt (clock) episodes through pnp_combo._exec; copy of rec_tilt. record wrist-rotation episodes for pnp_replay_vid render: argv = <out.pkl> specs...; PNP_ARM=policy -> no filter.
Own copy of pnp_replay_vid.rec: its frame hook calls type(sim).execute directly, which skips pnp_yaw's wrist turn; this one goes
through pnp_yaw._exec and restores the instance hook afterwards (cached sims)."""
import os, sys, pickle
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ["YAW_RUN"] = "1"
import pnp_yaw as Y
import pnp_combo as T
import pnp_rss as R
I = R.I; J, W = I.J, I.W
if os.environ.get("PNP_ARM") == "policy":
    J.C1.Monitor = lambda: None
M = J.C1.Monitor(); res = {}
for spec in sys.argv[2:]:
    config, seed = spec.split(":"); seed = int(seed); sim = W.cpu_sim(config); frames = []; old = sim.__dict__.get("execute")
    def ex(a, trace=None, _s=sim, _f=frames):
        r = T._exec(_s, a, trace); _f.append(_s.data.qpos.copy()); return r
    sim.execute = ex
    try:
        row = J.C1.episode(config, seed, M)
    finally:
        if old is not None: sim.execute = old
        else: del sim.execute
    res[spec] = {"qpos": np.array(frames), "row": row, "margin": False}
    print(spec, "fail", row["fail"], "success", row["success"], "edited chunks", row["chunks_intervened"], "psi0", round(float(np.degrees(Y.EP.get("psi0", 0))), 1), "theta0", round(float(np.degrees(Y.EP.get("theta0", 0))), 1), flush=True)
Path(sys.argv[1]).write_bytes(pickle.dumps(res))
