import sys, json, numpy as np, torch
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as W, pnp_task as P
NO, D1 = W.NO, W.D1
wm = W.load(sys.argv[1], "cuda")
for path in sys.argv[2:]:
    d = np.load(path); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); n = len(X); mt = np.zeros(n); off = np.zeros(n, bool)
    for i0 in range(0, n, 2048):
        sl = slice(i0, min(n, i0 + 2048)); x = torch.as_tensor(X[sl, 0], device="cuda"); st = torch.as_tensor(S[sl], device="cuda")
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2], device="cuda")); x = torch.cat([x[:, :D1], torch.as_tensor(X[sl, t + 1, D1:], device="cuda")], 1)
        o0 = X[sl, 0, :NO * 13].reshape(-1, NO, 13); o1 = x[:, :NO * 13].cpu().numpy().reshape(-1, NO, 13); ex = S[sl, :, 12] > 0.5
        t0, t1 = W._tilt(o0), W._tilt(o1); up = (t0 < 45) & ex
        mt[sl] = np.where(up, t1, -1).max(1); off[sl] = (((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02)) & ex).any(1)
    print("==", path.split("/")[-1], "windows", n, "fail share", round(f.mean(), 3))
    for thr in (45, 35, 30, 25, 20, 15, 10):
        pf = (mt >= thr) | off
        print(f"  tilt >= {thr:2d}: recall {pf[f].mean():.3f}  false alarm (of safe windows) {pf[~f].mean():.3f}  predicted-safe that fail {f[~pf].mean():.3f}")
