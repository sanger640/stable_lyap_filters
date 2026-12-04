"""What goes wrong where model B said 'safe' (0 of 8 fail) and the simulator copies said >= 1 of 8 fail (round-1 targeted data).
Per window (one simulator copy, 10 steps = 2 s, true states): which object fails inside the window (held = object 0 / neighbour), how
(tilt >= 45 deg / off the table), was the hand near it (min hand-object centre distance), was it already tilting / moving at the start;
and B's own 10-step rollout on the same window (true hand each step, as in wm_v2.fit): the failing object's predicted vs true tilt.
Also writes the hard-window file for the oversampled training variant (all 8 windows of every such judgement).
usage: PNP_NOBJ=8 python3 hard_an.py <a2 dir> <model.pt> <out_hard.npz> <out.json>"""
import glob, json, os, sys
from collections import Counter
import numpy as np
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2 as V
import pnp_task as P
NO = V.NO; D1 = V.D1
d, mp, out_npz, out_json = sys.argv[1:5]
X, U, S, ROLE, CFG, WMK, SHK = [], [], [], [], [], [], []
for f in sorted(glob.glob(f"{d}/*.npz")):
    z = np.load(f); c = z["calls"]; w = z["call"]; ok = (w >= 0) & (w < len(c))
    cc = c[np.clip(w, 0, len(c) - 1)]; hard = ok & (cc[:, 1] == 0) & (cc[:, 2] >= 1)
    if hard.any():
        X.append(z["X"][hard]); U.append(z["U"][hard]); S.append(z["S"][hard]); ROLE.append(cc[hard, 0]); WMK.append(cc[hard, 1]); SHK.append(cc[hard, 2])
        CFG += [os.path.basename(f).split("_")[0]] * int(hard.sum())
X, U, S, ROLE, WMK, SHK = map(np.concatenate, (X, U, S, ROLE, WMK, SHK)); CFG = np.array(CFG)
np.savez_compressed(out_npz, X=X, U=U, S=S, role=ROLE, sh_k=SHK, config=CFG)
n = len(X); print("hard windows", n, flush=True)
o = X[:, :, :NO * 13].reshape(n, X.shape[1], NO, 13); ex = S[:, :, 12] > 0.5
tilt = V._tilt(o); z = o[..., 2]; hp = X[:, :, D1:D1 + 3]
newf = (((tilt >= P.TOPPLE_DEG) & (tilt[:, :1] < P.TOPPLE_DEG)) | ((z < P.TABLE_Z - 0.02) & (z[:, :1] >= P.TABLE_Z - 0.02))) & ex[:, None]
fails = newf.any(1)                                                     # (n, NO) object fails inside the 2 s window
wf = fails.any(1)
# B's rollout on the same windows
import torch
wm = V.load(mp, "cpu"); torch.set_num_threads(16); P1 = np.zeros_like(o)
with torch.no_grad():
    for i0 in range(0, n, 4096):
        sl = slice(i0, min(n, i0 + 4096)); x = torch.as_tensor(X[sl, 0]); st = torch.as_tensor(S[sl]); P1[sl, 0] = o[sl, 0]
        for t in range(X.shape[1] - 1):
            x = wm.step(x, st, torch.as_tensor(U[sl, 2 * t:2 * t + 2])); x = torch.cat([x[:, :D1], torch.as_tensor(X[sl, t + 1, D1:])], 1)
            P1[sl, t + 1] = x[:, :NO * 13].numpy().reshape(-1, NO, 13)
ptilt = V._tilt(P1); pz = P1[..., 2]
pnew = (((ptilt >= P.TOPPLE_DEG) & (ptilt[:, :1] < P.TOPPLE_DEG)) | ((pz < P.TABLE_Z - 0.02) & (pz[:, :1] >= P.TABLE_Z - 0.02))) & ex[:, None]
pf = pnew.any(1)
rows = []; kinds = Counter(); B_err = Counter()
for i in np.flatnonzero(wf):
    for k in np.flatnonzero(fails[i]):
        t_on = int(np.argmax(newf[i, :, k])); how = "off table" if (z[i, :, k] < P.TABLE_Z - 0.02).any() else "tilt >= 45"
        dist = float(np.linalg.norm(o[i, :t_on + 1, k, :3] - hp[i, :t_on + 1], axis=-1).min())
        who = "held object" if k == 0 else "neighbour"
        tilt0 = float(tilt[i, 0, k]); v0 = float(np.linalg.norm(o[i, 0, k, 7:10])); w0 = float(np.linalg.norm(o[i, 0, k, 10:13]))
        near = "hand within 6 cm" if dist < 0.06 else "hand farther"
        kinds[(who, how, near)] += 1
        pt = float(ptilt[i, :, k].max()); tt = float(tilt[i, :, k].max())
        B_err["B also fails it" if pnew[i].any(0)[k] else ("B tilts it >= 20 deg" if pt >= 20 else ("B tilts it 5-20 deg" if pt >= 5 else "B leaves it < 5 deg"))] += 1
        rows.append(dict(who=who, how=how, dist=dist, tilt0=tilt0, v0=v0, w0=w0, t_on=t_on, ptilt=pt, ttilt=tt, cfg=str(CFG[i]), role=int(ROLE[i])))
R = dict(hard_windows=int(n), judgements=None, windows_with_failure_inside_2s=int(wf.sum()), failing_objects=len(rows),
         by_role={("first look" if r == 0 else "closed loop"): int((ROLE == r).sum()) for r in (0, 1)},
         kinds={" / ".join(k): v for k, v in kinds.most_common()},
         B_on_the_failing_object=dict(B_err.most_common()),
         B_window_level_catch=round(float(pf[wf].any(1).mean()), 3) if wf.any() else None,
         start_state=dict(already_tilted_over_10deg=round(float(np.mean([r["tilt0"] > 10 for r in rows])), 3),
                          moving_at_start=round(float(np.mean([(r["v0"] > 0.05) or (r["w0"] > 1.0) for r in rows])), 3),
                          median_onset_step=float(np.median([r["t_on"] for r in rows])),
                          median_true_max_tilt=round(float(np.median([r["ttilt"] for r in rows])), 1),
                          median_B_max_tilt=round(float(np.median([r["ptilt"] for r in rows])), 1)),
         by_layout=dict(Counter(r["cfg"] for r in rows).most_common()))
print(json.dumps(R, indent=1)); json.dump(R, open(out_json, "w"), indent=1)
