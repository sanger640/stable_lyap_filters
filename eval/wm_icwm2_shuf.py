"""ICWM v2 Stage A, shuffled-context control (user 2026-12-02 "yes add the shuffled context control"; evaluation only, no retraining,
the registered Stage A bars are unchanged). Question: does a context arm use WHAT the context says about this scene, or only that a
context is there? Each held-out scene gets the context of a DIFFERENT held-out scene (the donor), everything else as evala: the same
40 scenes x 50 target windows and the same context rows (rebuilt with evala's seed), per-window loss without input noise.
Donor = the next held-out scene with the same set of existing objects (so slots line up), else simply the next scene.
Reported per context arm and context size: matched (must equal evala.json, a check that the rows are the same), shuffled, off.
  evals <out.json> <arm.pt>...
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm2_shuf.py evals results/program_b/wm_gso/icwm2/evala_shuf.json <summary_hid.pt> <retrieval_hid.pt>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm2 as I2  # noqa: E402

V, W3, IC = I2.V, I2.W3, I2.IC


def rows_as_evala(D, va):
    """exactly evala's row construction (same seed, same order of rng calls)"""
    rng = np.random.default_rng(20261203); rows = []
    for j in va:
        E = D.eps[j]; n = len(E); perm = rng.permutation(n); te = perm[10:]
        pp = np.concatenate([np.arange(E[e][0], E[e][1]) for e in te]); bb = np.concatenate([E[e][4] for e in te])
        tgt = (rng.choice(pp, 40), rng.choice(bb, 10) if len(bb) else np.zeros(0, int), rng.integers(0, D.BX.shape[1] - V.U, 10))
        cis = {}
        for name, nctx, k in (("ctx10_K64", 10, 64), ("ctx10_K256", 10, 256)):
            pool = np.concatenate([np.arange(E[e][2], E[e][3]) for e in perm[:min(nctx, n)]]); nr = pool[D.near[pool]]
            cis[name] = np.concatenate([rng.choice(nr if len(nr) else pool, k // 2), rng.choice(pool, k - k // 2)])
        rows.append((j, cis) + tgt)
    return rows


def donors(D, va):
    ex = [tuple((D.ST[j][:, 12] > 0.5).tolist()) for j in va]; n = len(va); out = []; same = 0
    for i in range(n):
        d = next((i2 for s in range(1, n) for i2 in [(i + s) % n] if ex[i2] == ex[i]), None)
        same += d is not None; out.append(d if d is not None else (i + 1) % n)
    return out, same


def evals(out, paths):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); D = IC.Data(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None)
    ns = len(D.eps); val = max(1, min(IC.VAL, ns // 10)); va = np.arange(ns - val, ns); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    rows = rows_as_evala(D, va); dn, same = donors(D, va)
    res = {"scenes": len(va), "donor with the same existing objects": same, "donor": [int(va[d]) for d in dn]}
    for path in paths:
        arch, hidden = I2._arm(path)
        if arch == "none":
            continue
        net = I2.build2(arch, hidden).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); m = W3.WMv3(net); r = {}
        for sname in ("ctx10_K64", "ctx10_K256"):
            for mode in ("matched", "shuffled", "off"):
                if mode == "off" and sname != "ctx10_K64":
                    continue
                L = []
                with torch.no_grad():
                    for i, (j, cis, pr, br, bt) in enumerate(rows):
                        p = to(D.pw[pr]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + q] for q in range(2 * V.U)], 1)
                        tg = torch.stack([S[p[:, 0] + 2 * (q + 1)] for q in range(V.U)], 1); st = ST[p[:, 2]]
                        if len(br):
                            b_, t_ = to(br), to(bt); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + q] for q in range(2 * V.U)], 1)
                            tgb = torch.stack([BX[b_, t_ + 1 + q] for q in range(V.U)], 1)
                            x, cmd, tg, st = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]), torch.cat([st, ST[to([j] * len(br))]])
                        if mode == "off":
                            net.ctx = None
                        else:
                            jc, ci = (j, cis[sname]) if mode == "matched" else (rows[dn[i]][0], rows[dn[i]][1][sname])
                            net.ctx = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci[None], np.ones((1, len(ci)), bool), [jc], to))
                        L.append(I2._per_window(m, x, cmd, tg, st).cpu().numpy())
                L = np.concatenate(L); key = "no context" if mode == "off" else f"{sname} {mode}"
                r[key] = {"windows": len(L), "median": round(float(np.median(L)), 4), "mean": round(float(L.mean()), 3),
                          "q25": round(float(np.quantile(L, 0.25)), 4), "q75": round(float(np.quantile(L, 0.75)), 4)}
        res[Path(path).stem] = r; print(Path(path).stem, json.dumps(r), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "evals":
        evals(a[1], a[2:])
