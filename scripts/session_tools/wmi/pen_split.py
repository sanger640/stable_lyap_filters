"""Which part of the overlap penalty did world model v2 pay, and on which windows? 10-step rollouts, penalty per window split
into object-object and object-table, for windows where an object truly topples vs not."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as W, wm_v2phys as PH
NO, D1 = W.NO, W.D1
def run(path, data):
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); wm = W.load(path, "cuda"); PP, TP = [], []
    for i0 in range(0, len(X), 1024):
        sl = slice(i0, min(len(X), i0 + 1024)); x = torch.as_tensor(X[sl, 0], device="cuda"); st = torch.as_tensor(S[sl], device="cuda"); pa = ta = 0
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2*t:2*t+2], device="cuda")); xt = torch.as_tensor(X[sl, t+1], device="cuda")
                pp, tp = PH.penetration(x, st); pt, tt = PH.penetration(xt, st)
                pa = pa + (((pp - pt - PH.SLACK).clamp_min(0) / PH.SCALE) ** 2).sum((1, 2)); ta = ta + (((tp - tt - PH.SLACK).clamp_min(0) / PH.SCALE) ** 2).sum(1)
                x = torch.cat([x[:, :D1], xt[:, D1:]], 1)
        PP.append(pa.cpu().numpy()); TP.append(ta.cpu().numpy())
    P, T = np.concatenate(PP), np.concatenate(TP)
    return {k: {"windows": int(m.sum()), "object_object": round(float(P[m].mean()), 2), "object_table": round(float(T[m].mean()), 2)} for k, m in (("topple windows", f), ("safe windows", ~f))}
for p in sys.argv[2:]:
    print(sys.argv[1].split("/")[-1], p.split("/")[-1], json.dumps(run(sys.argv[1], p)), flush=True)
