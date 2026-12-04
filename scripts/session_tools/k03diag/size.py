"""v3 fall recall by object height and slenderness: k03 / t3 / h28 site windows vs v3's own training-family windows (trainsub3k);
plus how many real falls of each size class v3's training bundles contain (bundles500k)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag as Dg
NO = Dg.NO; O = "/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso"; M = O + "/wm_v3.pt"
HB = [0, 0.02, 0.026, 0.035, 0.05, 1]; SB = [0, 1.5, 2.5, 4, 100]

def fallers(X, S, XP=None):
    o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13); oT = X[:, -1, :NO * 13].reshape(-1, NO, 13); ex = S[..., 12] > 0.5
    t0, tT = Dg.V._tilt(o0), Dg.V._tilt(oT)
    fT = ex & (tT >= 45) & (t0 < 45)
    fP = None
    if XP is not None:
        tP = Dg.V._tilt(XP[:, :NO * 13].reshape(-1, NO, 13)); fP = (tP >= 45) & (t0 < 45)
    h = S[..., 2]; sl = S[..., 2] / np.maximum(np.minimum(S[..., 0], S[..., 1]), 1e-4)
    return fT, fP, h, sl, ex

def table(fT, fP, h, sl, ex):
    out = {}
    for a, b in zip(HB[:-1], HB[1:]):
        m = fT & (h >= a) & (h < b)
        out[f"half-height {a*100:.1f}-{b*100:.1f} cm"] = [int(m.sum()), round(float(fP[m].mean()), 2) if m.sum() else None]
    for a, b in zip(SB[:-1], SB[1:]):
        m = fT & (sl >= a) & (sl < b)
        out[f"height/half-width {a}-{b}"] = [int(m.sum()), round(float(fP[m].mean()), 2) if m.sum() else None]
    return out

R = {}
for p in [O + "/site/k03_bundles.npz", O + "/site/t3_bundles.npz", O + "/site/h28_bundles.npz", O + "/trainsub3k.npz"]:
    X, S, f, XP = Dg.roll(M, p); R[os.path.basename(p)] = table(*fallers(X, S, XP))
    print(os.path.basename(p), json.dumps(R[os.path.basename(p)]), flush=True)
d = np.load(O + "/bundles500k.npz"); X = d["X"][:, [0, -1]]; S = d["S"]
fT, _, h, sl, ex = fallers(X, S)
cnt = {}
for a, b in zip(HB[:-1], HB[1:]):
    cnt[f"half-height {a*100:.1f}-{b*100:.1f} cm"] = [int((fT & (h >= a) & (h < b)).sum()), int((ex & (h >= a) & (h < b)).sum())]
for a, b in zip(SB[:-1], SB[1:]):
    cnt[f"height/half-width {a}-{b}"] = [int((fT & (sl >= a) & (sl < b)).sum()), int((ex & (sl >= a) & (sl < b)).sum())]
R["bundles500k falls / objects"] = cnt; print("bundles500k falls/objects", json.dumps(cnt), flush=True)
open("size_v3.json", "w").write(json.dumps(R, indent=1))
