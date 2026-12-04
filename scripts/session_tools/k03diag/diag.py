"""k03 blindness diagnosis (user 2026-12-01 evening: "Diagnose the k03 blindness"). Offline, CPU, existing data only.
For on-site windows of a layout (bundles + held, never seen by v3) and, as the reference, v3's own training-family windows (trainsub3k):
roll v3 10 steps on its own predictions; for every object that really fell (newly toppled >= 45 deg or off the table) classify the prediction:
  still   = predicted tilt change < 10 deg and height change < 1 cm and xy move < 1 cm (the model never starts the object moving)
  pushed  = moved (xy >= 1 cm or tilt >= 10 deg) but predicted tilt < 45 deg and stays on the table (starts, stops short)
  fell    = predicted >= 45 deg or off table
plus: hand error at the end (is the hand itself predicted right?), true xy move of the fallers, and static descriptors of the fallers vs
the training range (out-of-range object sizes / mass / inertia).
usage: WM_DEV=cpu python3 diag.py <out.json> <data.npz>..."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as V, wm_v3 as W3
NO, D1 = V.NO, V.D1
COLS = ["hx", "hy", "hz", "cx", "cy", "cz", "ix", "iy", "iz", "mass", "gyr", "fric", "exists"]

def roll(path, data):
    import torch
    torch.set_num_threads(8)
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool)
    wm = W3.load(path, "cpu"); out = []
    for i0 in range(0, len(X), 1024):
        sl = slice(i0, min(len(X), i0 + 1024)); x = torch.as_tensor(X[sl, 0]); st = torch.as_tensor(S[sl])
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2]))
        out.append(x.numpy())
    return X, S, f, np.concatenate(out)

def analyse(X, S, f, XP):
    o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13); oT = X[:, -1, :NO * 13].reshape(-1, NO, 13); oP = XP[:, :NO * 13].reshape(-1, NO, 13)
    ex = S[..., 12] > 0.5
    t0, tT, tP = V._tilt(o0), V._tilt(oT), V._tilt(oP)
    zT, zP, z0 = oT[..., 2], oP[..., 2], o0[..., 2]
    fellT = ex & (((tT >= 45) & (t0 < 45)) | ((zT < 0.405) & (z0 >= 0.405)))
    fellP = ((tP >= 45) & (t0 < 45)) | ((zP < 0.405) & (z0 >= 0.405))
    dxyT = np.linalg.norm(oT[..., :2] - o0[..., :2], axis=-1); dxyP = np.linalg.norm(oP[..., :2] - o0[..., :2], axis=-1)
    movedP = (dxyP >= 0.01) | (np.abs(tP - t0) >= 10) | (np.abs(zP - z0) >= 0.01)
    cls = {"fell": int((fellT & fellP).sum()), "pushed_stopped_short": int((fellT & ~fellP & movedP).sum()), "still": int((fellT & ~movedP).sum())}
    n = int(fellT.sum())
    hand = np.linalg.norm(XP[:, D1:D1 + 3] - X[:, -1, D1:D1 + 3], axis=-1)
    # false alarms: objects predicted to fall that did not
    fa = int((ex & fellP & ~fellT).sum())
    # window level: does the model flag the window (any object predicted to fall)?
    wT, wP = fellT.any(1), (ex & fellP).any(1)
    res = {"windows": len(X), "windows with a real fall": int(wT.sum()), "window recall": round(float(wP[wT].mean()), 3) if wT.any() else None,
           "window false alarm": round(float(wP[~wT].mean()), 3) if (~wT).any() else None,
           "falling objects": n, "classes": {k: [v, round(v / max(n, 1), 3)] for k, v in cls.items()}, "objects predicted to fall that did not": fa,
           "fallers: true tilt change (median)": round(float(np.median((tT - t0)[fellT])), 1) if n else None,
           "fallers: predicted tilt change (median)": round(float(np.median((tP - t0)[fellT])), 1) if n else None,
           "fallers: true xy move cm (median)": round(100 * float(np.median(dxyT[fellT])), 2) if n else None,
           "fallers: predicted xy move cm (median)": round(100 * float(np.median(dxyP[fellT])), 2) if n else None,
           "off-table share of real falls": round(float(((zT < 0.405) & fellT).sum() / max(n, 1)), 3),
           "hand end error cm (median, all windows)": round(100 * float(np.median(hand)), 2),
           "hand end error cm (median, windows with a fall)": round(100 * float(np.median(hand[wT])), 2) if wT.any() else None}
    # per object slot (k-layouts: fixed objects per slot)
    slot = {}
    for j in range(NO):
        m = fellT[:, j]
        if m.sum():
            slot[j] = {"falls": int(m.sum()), "predicted fell": int((m & fellP[:, j]).sum()), "static": [round(float(v), 4) for v in S[m, j][0][:12]]}
    res["per slot"] = slot
    return res, fellT

if __name__ == "__main__":
    out, ref = sys.argv[1], None; model = os.environ.get("MODEL", "/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/wm_v3.pt"); R = {}
    for p in sys.argv[2:]:
        X, S, f, XP = roll(model, p); r, fellT = analyse(X, S, f, XP)
        st = S[S[..., 12] > 0.5]; r["static range (exists)"] = {c: [round(float(st[:, i].min()), 4), round(float(st[:, i].max()), 4)] for i, c in enumerate(COLS[:12])}
        R[os.path.basename(p)] = r; print(os.path.basename(p), json.dumps({k: v for k, v in r.items() if k not in ("per slot", "static range (exists)")}), flush=True)
    open(out, "w").write(json.dumps(R, indent=1))
