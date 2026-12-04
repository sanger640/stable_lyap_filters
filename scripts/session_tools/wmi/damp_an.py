"""Does the no-overlap model under-react? On true windows: predicted vs true motion/tilt of objects the simulator moves.
usage: python3 damp_an.py <model.pt> <data.npz>..."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as W
NO, D1 = W.NO, W.D1
def run(path, data):
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); wm = W.load(path, "cuda"); out = []
    for i0 in range(0, len(X), 2048):
        sl = slice(i0, min(len(X), i0 + 2048)); x = torch.as_tensor(X[sl, 0], device="cuda"); st = torch.as_tensor(S[sl], device="cuda")
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2*t:2*t+2], device="cuda")); x = torch.cat([x[:, :D1], torch.as_tensor(X[sl, t+1, D1:], device="cuda")], 1)
        out.append(x[:, :NO*13].cpu().numpy().reshape(-1, NO, 13))
    o1 = np.concatenate(out); o0 = X[:, 0, :NO*13].reshape(-1, NO, 13); oT = X[:, -1, :NO*13].reshape(-1, NO, 13); ex = S[..., 12] > 0.5
    mv_t = np.linalg.norm(oT[..., :3] - o0[..., :3], axis=-1); mv_p = np.linalg.norm(o1[..., :3] - o0[..., :3], axis=-1)
    tt = W._tilt(oT) - W._tilt(o0); tp = W._tilt(o1) - W._tilt(o0)
    m = ex & (mv_t > 0.01); top = ex & (tt > 30) & f[:, None]
    return {"objects_moved_>1cm": int(m.sum()), "median_pred/true_move": round(float(np.median(mv_p[m] / mv_t[m])), 3),
            "toppling_objects": int(top.sum()), "mean_true_tilt_deg": round(float(tt[top].mean()), 1), "mean_pred_tilt_deg": round(float(tp[top].mean()), 1),
            "still_objects_pred_move_mm": round(float(1000 * mv_p[ex & (mv_t < 0.002)].mean()), 2)}
for p in sys.argv[2:]:
    print(sys.argv[1].split("/")[-1], p.split("/")[-1], json.dumps(run(sys.argv[1], p)), flush=True)
