"""concat bundle files: python3 concat.py out.npz a.npz b.npz ... (worker ids offset by 50 per extra file so bundle ids stay unique)"""
import sys, numpy as np
fs = [np.load(p) for p in sys.argv[2:]]; out = {}
for k in fs[0].files:
    parts = [f[k] + (50 * i if k == "worker" else 0) for i, f in enumerate(fs)]; out[k] = np.concatenate(parts)
np.savez(sys.argv[1], **out); print("windows", len(out["X"]), "fail share", round(float(out["fail"].mean()), 4), flush=True)
