import sys, numpy as np; sys.path.insert(0, "eval")
import os; os.environ["ICWM3_OUT"] = sys.argv[1]
import icwm_scenes_rand4 as R4
P = R4.P
print("gaps", P.gaps("g000_d1", 400000), P.gaps("g000", 400000), P.CONFIGS.index("g000_d1"), P.CONFIGS.index("g000"))
for c in ("g000", "g000_d1"):
    s = R4.R.PnpSimRand(c); s.reset(400000); print(c, np.round(s.data.xpos[s.bodies][:3], 4).tolist())
a = np.load("results/program_b/wm_gso/icwm3/scenes/g000.npz"); print("rec d0", np.round(a["s"][0][:8*13].reshape(8,13)[:3,:3],4).tolist(), a["seed"][:2])
