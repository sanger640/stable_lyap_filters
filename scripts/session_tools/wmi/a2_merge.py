"""training pool for the targeted-data rounds: python3 a2_merge.py out.npz base_bundles.npz a2_dir [a2_dir ...] -> X, U, S only (all wm_v2.train reads)"""
import sys, glob, numpy as np
b = np.load(sys.argv[2]); X, U, S = [b["X"]], [b["U"]], [b["S"]]; n0 = len(X[0]); nf = 0
for d in sys.argv[3:]:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f); X.append(z["X"]); U.append(z["U"]); S.append(z["S"]); nf += 1
X, U, S = np.concatenate(X), np.concatenate(U), np.concatenate(S)
np.savez(sys.argv[1], X=X, U=U, S=S); print("base windows", n0, "targeted windows", len(X) - n0, "from", nf, "files", flush=True)
