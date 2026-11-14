"""Re-planned chunks stored by warp_label.py --error-model replan (probe env's CPU MuJoCo 4 stand-in) against
cpu_replan_reference.py chunks (dp_venv, real PnpSim): same perception seeds -> the same chunks?
  python -B eval/warp_label/replan_fidelity.py <label dir> <reference.npz>"""
import sys
from pathlib import Path

import numpy as np

ref = np.load(sys.argv[2]); D = Path(sys.argv[1]); worst = 0.0; n = 0; nexact = 0; by = {}; grip = 0
for key in ref.files:
    e, c, k = key.split(":"); f = D / f"ep{e}_{c}_s{k}.npz"
    if not f.exists():
        continue
    a = np.load(f)["chunks"]; b = ref[key][:len(a)]; assert a.shape == b.shape, (a.shape, b.shape)
    dd = float(np.abs(a - b).max()); worst = max(worst, dd); n += 1; nexact += int(np.array_equal(a, b)); by[c] = by.get(c, 0) + 1; grip += int((a[..., 3] != b[..., 3]).sum())
print(f"{n} decisions ({by}), {a.shape[0]} copies each: bit-identical chunk arrays in {nexact}; largest absolute difference {worst:.3e} (targets in m, gripper +-1); gripper commands differing {grip}")
