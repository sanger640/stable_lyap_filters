"""Origin-convention test: re-express every object of a window with its body origin at the bottom of its box (the convention of v3's
near-miss training bundles: z ~ table, box centre cz ~ hz, COM iz ~ hz), instead of at the box centre (play + every test layout).
Same physical scene; positions, linear velocities and the static descriptors change consistently. Then the same rollout + analysis."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag as Dg
NO = Dg.NO

def qmat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

def convert(X, S):
    """X (N, T, D), S (N, NO, 13) -> converted copies"""
    X, S = X.copy(), S.copy(); ex = S[..., 12] > 0.5
    off = np.zeros(S.shape[:2] + (3,), np.float32); off[..., 2] = S[..., 5] - S[..., 2]          # body-frame new origin (0, 0, cz - hz)
    off[~ex] = 0
    o = X[..., :NO * 13].reshape(X.shape[0], X.shape[1], NO, 13)
    R = qmat(o[..., 3:7] / np.linalg.norm(o[..., 3:7], axis=-1, keepdims=True))                 # (N, T, NO, 3, 3)
    r = np.einsum("ntkij,nkj->ntki", R, off)
    w_local = o[..., 10:13]; v_add = np.einsum("ntkij,ntkj->ntki", R, np.cross(w_local, off[:, None]))
    o[..., :3] += r; o[..., 7:10] += v_add
    X[..., :NO * 13] = o.reshape(X.shape[0], X.shape[1], NO * 13)
    S[..., 3:6] -= off; S[..., 6:9] -= off
    return X, S

if __name__ == "__main__":
    import torch
    out = sys.argv[1]; model = os.environ.get("MODEL", "/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/wm_v3.pt"); R_ = {}
    for p in sys.argv[2:]:
        d = np.load(p); X, S = convert(d["X"], d["S"]); f = d["fail"].astype(bool)
        tmp = out + ".tmp.npz"; np.savez(tmp, X=X, U=d["U"], S=S, fail=d["fail"])
        X2, S2, f2, XP = Dg.roll(model, tmp); r, _ = Dg.analyse(X2, S2, f2, XP); os.remove(tmp)
        R_[os.path.basename(p)] = r; print("CONVERTED", os.path.basename(p), json.dumps({k: v for k, v in r.items() if k not in ("per slot",)}), flush=True)
    open(out, "w").write(json.dumps(R_, indent=1))
