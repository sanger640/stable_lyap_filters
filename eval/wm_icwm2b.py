"""In-context world model v2, Stage B (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v2 'stage B draft v2 (after stage A)';
user 2026-12-02: "yes approve stage B, add context dropout, record after v1"). Can the model read PHYSICS (mass, friction) from the robot's
own task episodes? Data: eval/icwm_scenes_phys.py (v1 scenes re-recorded with per-object friction / mass x logU[0.5, 2]).
Arms (wm_icwm2.build2 with nothing zeroed; what differs is which descriptor table the model sees):
  none_true        true mass / friction given, no context (reference)
  none_nom         nominal mass / friction, no context (what v3 would assume)
  retrieval_nom    nominal + retrieval context (primary)          summary_nom   nominal + summary context (secondary)
Training as wm_icwm2.train (warm start wm_v3.pt, AdamW 3e-4, cosine over ICWM2_STEPS, K from (32, 64, 128) per step) + CONTEXT DROPOUT:
  each scene's context is replaced by the EMPTY context (codes 0, context tokens 0) with probability PDROP = 0.1, so the model has a
  defined fallback when a site has no episodes yet (stage A's context-off was out of distribution).
Evaluation (evalb), 40 held-out scenes (the last 40), the same rows as stage A (seed 20261203; context = 10 episodes, K 64):
  loss   per-window loss on 40 play + 10 bundle windows per scene (median; also median on near-contact windows: a neighbour moves > 1 mm)
  recall rollouts of ALL near-miss bundle windows of the scene's non-context episodes (10 steps on own predictions, as wm_v3.fit):
         recall / false alarms pooled, and per scene
  modes  matched (own context), shuffled (another held-out scene with the same objects, different physics draw), empty, bundle context
         (diagnostic: K transitions from the context episodes' near-miss bundles instead of their task transitions)
  probe  ridge from each object's context code to log friction / log mass factors: fit on 400 training scenes, R^2 on the 40 held-out
  train <arch> <true|nom> <out.pt>          evalb <out.json> <arm.pt>...   (arm name from the file: <arch>_<true|nom>.pt)
usage: PNP_NOBJ=8 PNP_VARY=1 ICWM2_STEPS=40000 python3 eval/wm_icwm2b.py train retrieval nom results/program_b/wm_gso/icwm2b/retrieval_nom.pt"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm2 as I2  # noqa: E402

V, W3, IC = I2.V, I2.W3, I2.IC
NO = W3.NO
IC.SC = Path(os.environ.get("ICWM2B_SC", Path(__file__).resolve().parent.parent / "results/program_b/wm_gso/icwm2b/scenes"))
PDROP = float(os.environ.get("ICWM2B_PDROP", "0.1"))


class DataB(IC.Data):
    """IC.Data + per scene the nominal descriptor table, the physics draw, and per bundle row its failure label"""

    def __init__(self, maxsc=None):
        super().__init__(maxsc)
        fs = [IC.SC / f"{n}.npz" for n in self.names]; nom, dr, bf = [], [], []
        for f in fs:
            d = np.load(f); nom.append(d["static_nom"]); dr.append(d["draw"])
            if "X" in d.files:
                bf.append(d["bfail"].astype(bool))
        self.ST_true, self.ST_nom, self.draw = self.ST, np.stack(nom), np.stack(dr)
        self.bfail = np.concatenate(bf) if bf else np.zeros(0, bool)

    def use(self, desc):
        self.ST = self.ST_true if desc == "true" else self.ST_nom
        return self


def _empty(net, G, K, dev):
    import torch
    d = net.ic.zo.in_features; h = net.ic.ce[0].out_features
    return (torch.zeros(G, NO, d, device=dev), torch.zeros(G, d, device=dev), torch.zeros(G, NO, K, h, device=dev),
            torch.ones(G, K, dtype=torch.bool, device=dev))


def train(arch, desc, out):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    D = DataB(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None).use(desc); ns = len(D.eps)
    val = max(1, min(IC.VAL, ns // 10)); tr_sc = np.arange(ns - val); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    net = I2.build2(arch, 0).to(dev); net.ic.base.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); m = W3.WMv3(net)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); G = IC.G; NST = int(os.environ["ICWM2_STEPS"])
    print("icwm2b", arch, desc, "scenes", ns, "steps", NST, "context dropout", PDROP if arch != "none" else None, flush=True)
    t0 = time.time(); drops = 0
    for it in range(NST):
        for g_ in opt.param_groups:
            g_["lr"] = 3e-4 * 0.5 * (1 + np.cos(np.pi * it / NST))
        IC.K = int(rng.choice(I2.KS)); scenes = rng.choice(tr_sc, G, replace=len(tr_sc) < G)
        ci, cm_, prow, pg, brow, bt, bg = D.sample(rng, scenes)
        p = to(D.pw[prow]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + j] for j in range(2 * V.U)], 1)
        tg = torch.stack([S[p[:, 0] + 2 * (j + 1)] for j in range(V.U)], 1); st = ST[p[:, 2]]; gp = pg
        if len(brow):
            b_, t_ = to(brow), to(bt); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + j] for j in range(2 * V.U)], 1)
            tgb = torch.stack([BX[b_, t_ + 1 + j] for j in range(V.U)], 1)
            x, cmd, tg = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]); st = torch.cat([st, ST[to(np.asarray(scenes))[to(bg)]]]); gp = np.concatenate([pg, bg])
        if arch != "none":
            co, cg, h, cm = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci, cm_, scenes, to))
            keep = to(rng.random(len(scenes)) >= PDROP).float(); drops += int((keep == 0).sum())
            co, cg, h = co * keep[:, None, None], cg * keep[:, None], h * keep[:, None, None, None]
            net.ctx = (co, cg, h, cm, to(gp))
        net.train(); loss, lo, lh = I2.IC_loss(m, x, cmd, tg, st)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); net.ctx = None
        if it % 2000 == 0:
            print("step", it, "loss", round(float(loss), 3), "objects", round(lo, 3), "hand", round(lh, 3), "K", IC.K, "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out)
    print("saved", out, "steps", NST, "dropped contexts", drops, "wall_s", round(time.time() - t0, 1), flush=True)


def _rows(D, va):
    """stage A's evala rows (same seed, same rng calls) + the context / target episode split"""
    rng = np.random.default_rng(20261203); rows = []
    for j in va:
        E = D.eps[j]; n = len(E); perm = rng.permutation(n); te = perm[10:]
        pp = np.concatenate([np.arange(E[e][0], E[e][1]) for e in te]); bb = np.concatenate([E[e][4] for e in te])
        tgt = (rng.choice(pp, 40), rng.choice(bb, 10) if len(bb) else np.zeros(0, int), rng.integers(0, D.BX.shape[1] - V.U, 10))
        cis = {}
        for name, nctx, k in (("ctx10_K64", 10, 64), ("ctx10_K256", 10, 256)):
            pool = np.concatenate([np.arange(E[e][2], E[e][3]) for e in perm[:min(nctx, n)]]); nr = pool[D.near[pool]]
            cis[name] = np.concatenate([rng.choice(nr if len(nr) else pool, k // 2), rng.choice(pool, k - k // 2)])
        rows.append(dict(j=j, ci=cis["ctx10_K64"], pr=tgt[0], br=tgt[1], bt=tgt[2], cep=perm[:10], tep=te))
    return rows


def _arm(path):
    a, d = Path(path).stem.split("_")[:2]; return a, d


def evalb(out, paths):
    import torch
    import pnp_task as P
    import wm_icwm2_shuf as SH
    dev = os.environ.get("WM_DEV", "cuda"); D = DataB(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None)
    ns = len(D.eps); val = max(1, min(IC.VAL, ns // 10)); va = np.arange(ns - val, ns); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, BX, BU = to(D.S), to(D.A), to(D.BX), to(D.BU); CTt = to(D.ct)
    rows = _rows(D, va); dn, same = SH.donors(D, va); brng = np.random.default_rng(7)
    bctx = []                                                     # bundle-context diagnostic: K 64 (bundle, step) from the context episodes
    for r in rows:
        E = D.eps[r["j"]]; bb = np.concatenate([E[e][4] for e in r["cep"]])
        bctx.append(None if not len(bb) else (brng.choice(bb, 64), brng.integers(0, D.BX.shape[1] - 1, 64)))
    res = {"scenes": len(va), "donor with the same existing objects": same, "context dropout": PDROP}
    for path in paths:
        arch, desc = _arm(path); D.use(desc); ST = to(D.ST)
        net = I2.build2(arch, 0).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); m = W3.WMv3(net)
        modes = ("none",) if arch == "none" else ("matched", "shuffled", "empty", "bundle context")

        def setctx(mode, i):
            r = rows[i]
            if mode == "none":
                net.ctx = None
            elif mode == "empty":
                net.ctx = _empty(net, 1, 64, dev)
            elif mode == "bundle context":
                if bctx[i] is None:
                    return False
                b_, t_ = to(bctx[i][0]), to(bctx[i][1])
                cx, cnx = BX[b_, t_][None], BX[b_, t_ + 1][None]; ccm = torch.stack([BU[b_, 2 * t_], BU[b_, 2 * t_ + 1]], 1)[None]
                net.ctx = net.encode(cx, ccm, cnx, ST[to([r["j"]])], torch.ones(1, 64, dtype=torch.bool, device=dev))
            else:
                jc, ci = (r["j"], r["ci"]) if mode == "matched" else (rows[dn[i]]["j"], rows[dn[i]]["ci"])
                net.ctx = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci[None], np.ones((1, len(ci)), bool), [jc], to))
            return True
        R = {}
        for mode in modes:
            L, NC, pf_all, f_all, per = [], [], [], [], []
            with torch.no_grad():
                for i, r in enumerate(rows):
                    if not setctx(mode, i):
                        continue
                    j = r["j"]; p = to(D.pw[r["pr"]]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + q] for q in range(2 * V.U)], 1)
                    tg = torch.stack([S[p[:, 0] + 2 * (q + 1)] for q in range(V.U)], 1); st = ST[p[:, 2]]
                    if len(r["br"]):
                        b_, t_ = to(r["br"]), to(r["bt"]); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + q] for q in range(2 * V.U)], 1)
                        tgb = torch.stack([BX[b_, t_ + 1 + q] for q in range(V.U)], 1)
                        x, cmd, tg, st = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]), torch.cat([st, ST[to([j] * len(r["br"]))]])
                    L.append(I2._per_window(m, x, cmd, tg, st).cpu().numpy())
                    o0 = x[:, :NO * 13].view(-1, NO, 13)[:, 1:, :3]; o1 = tg[:, -1, :NO * 13].view(-1, NO, 13)[:, 1:, :3]
                    NC.append((((o1 - o0).norm(dim=-1) > 0.001) & (st[:, 1:, 12] > 0.5)).any(1).cpu().numpy())
                    E = D.eps[j]; bb = np.concatenate([E[e][4] for e in r["tep"]])      # recall: all bundle windows of the target episodes
                    if not len(bb):
                        continue
                    X0 = BX[to(bb), 0]; stb = ST[to([j] * len(bb))]; xx = X0
                    for t in range(D.BX.shape[1] - 1):
                        xx = m.step(xx, stb, BU[to(bb), 2 * t:2 * t + 2])
                    o0 = X0[:, :NO * 13].view(-1, NO, 13).cpu().numpy(); o1 = xx[:, :NO * 13].view(-1, NO, 13).cpu().numpy(); ex = D.ST[j][:, 12] > 0.5
                    t0, t1 = V._tilt(o0), V._tilt(o1)
                    new = (((t1 >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02))) & ex[None]
                    pf, f = new.any(1), D.bfail[bb]; pf_all.append(pf); f_all.append(f)
                    per.append((int(j), int(f.sum()), int((pf & f).sum()), int(pf.sum())))
            L, NC = np.concatenate(L), np.concatenate(NC); pf, f = np.concatenate(pf_all), np.concatenate(f_all)
            R[mode] = {"windows": len(L), "median": round(float(np.median(L)), 4), "mean": round(float(L.mean()), 3),
                       "near-contact windows": int(NC.sum()), "median near contact": round(float(np.median(L[NC])), 4) if NC.any() else None,
                       "bundle windows": int(len(f)), "fail share": round(float(f.mean()), 4), "recall": round(float(pf[f].mean()), 4) if f.any() else None,
                       "false alarms": round(float((~f[pf]).mean()), 4) if pf.any() else None, "per scene (scene, fails, caught, alarms)": per}
        if arch != "none":
            R["probe"] = _probe(D, net, ST, S, A, CTt, to, va, dev)
        res[Path(path).stem] = R; print(Path(path).stem, json.dumps({k: {q: v for q, v in R[k].items() if not q.startswith("per scene")} for k in R}), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def _probe(D, net, ST, S, A, CTt, to, va, dev):
    """ridge from per-object context codes (matched context, 10 episodes, K 64) to log friction / log mass factors"""
    import torch
    rng = np.random.default_rng(11); ns = len(D.eps); trs = rng.choice(np.arange(ns - len(va)), min(400, ns - len(va)), replace=False)

    def feats(scs):
        Xf, Y = [], []
        with torch.no_grad():
            for j in scs:
                ci, cm_ = D.sample(rng, [j], nctx=10)[:2]
                co = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci, cm_, [j], to))[0][0].cpu().numpy()
                ex = D.ST_true[j][:, 12] > 0.5; Xf.append(co[ex]); Y.append(np.log(D.draw[j][ex]))
        return np.concatenate(Xf), np.concatenate(Y)
    Xt, Yt = feats(trs); Xv, Yv = feats(va)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; Xt, Xv = (Xt - mu) / sd, (Xv - mu) / sd
    Xt1, Xv1 = np.c_[Xt, np.ones(len(Xt))], np.c_[Xv, np.ones(len(Xv))]
    W = np.linalg.solve(Xt1.T @ Xt1 + 1.0 * np.eye(Xt1.shape[1]), Xt1.T @ Yt); P_ = Xv1 @ W
    r2 = 1 - ((Yv - P_) ** 2).sum(0) / ((Yv - Yv.mean(0)) ** 2).sum(0)
    return {"objects train / held-out": [len(Xt), len(Xv)], "R2 log friction": round(float(r2[0]), 3), "R2 log mass": round(float(r2[1]), 3)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], a[2], a[3])
    elif a[0] == "evalb":
        evalb(a[1], a[2:])
