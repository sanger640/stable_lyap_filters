import json, sys
import numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as V, wm_v3 as W3
NO = W3.NO; HB = [0, 0.02, 0.026, 0.035, 0.05, 1]
d = np.load(sys.argv[1]); X = d["X"]; S = d["S"]; ex = S[..., 12] > 0.5
t0 = V._tilt(X[:, 0, :NO*13].reshape(-1, NO, 13)); tT = V._tilt(X[:, -1, :NO*13].reshape(-1, NO, 13))
fT = ex & (tT >= 45) & (t0 < 45); h = S[..., 2]
print(json.dumps({f"{a*100:.1f}-{b*100:.1f}": [int((fT&(h>=a)&(h<b)).sum()), int((ex&(h>=a)&(h<b)).sum())] for a, b in zip(HB[:-1], HB[1:])}))
