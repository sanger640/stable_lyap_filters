"""In-context world model v3 (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v3; user 2026-12-03 "yes go ahead with all three ...
the model should figure it out itself"). Data: eval/icwm_scenes_rand.py (200 v1 layouts re-recorded with hidden per-object centre-of-mass
offset, mass and friction; the model sees nominal values for all three and is told nothing about which vary).
Changes vs Stage B (wm_icwm2b), all aimed at "context can only add, and sees contact":
  start      the strong 1,000-scene model (v1 with its context zeroed, folded into v3: icwm_headroom/start_ctx0_v3fmt.pt), trunk FROZEN;
             only the context path trains (encoder, zero-initialised injection zo / zg, retrieval q / k / v / o with o zero-initialised),
             so at step 0 the model IS the start and it cannot drift below it on what it already does
  tokens     each context (transition, object) token also carries its 2 nearest existing neighbours: position relative to the object and
             their own motion over the transition (topples are pairwise)
  dropout    20% of scenes per step get the empty context (the start's behaviour)
  loss       v3's loss per window (input noise as v3), windows where a neighbour moves > 1 mm weighted 5x (normalised)
  arch       retrieval (summary code + per-object cross-attention to the context tokens), K from (32, 64, 128)
Evaluation: wm_icwm2b.evalb unchanged (held-out = last VAL scenes; modes matched / shuffled / empty / bundle context; recall from all
near-miss bundles of the non-context episodes) + references none_nom (the frozen start, nominal descriptors) and none_true (the same
start given the TRUE descriptors: what knowing COM / mass / friction is worth to it without retraining). Probe: ridge from the context
codes to the hidden draw (log f, log m, dx, dy, dz).
  train <out.pt>     refs <dir>     evalb <out.json> <arm.pt>...
usage: PNP_NOBJ=8 PNP_VARY=1 ICWM3_STEPS=20000 python3 eval/wm_icwm3.py train results/program_b/wm_gso/icwm3/retrieval_nom.pt"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ICWM2B_SC", str(Path(__file__).resolve().parent.parent / "results/program_b/wm_gso/icwm3/scenes"))
os.environ.setdefault("ICWM2B_PDROP", "0.2")
import wm_icwm2b as B  # noqa: E402  (sets IC.SC from ICWM2B_SC)

I2, V, W3, IC = B.I2, B.V, B.W3, B.IC
NO, D1 = W3.NO, W3.D1
START = Path(__file__).resolve().parent.parent / "results/program_b/wm_gso/icwm_headroom/start_ctx0_v3fmt.pt"
NNB, WNEAR = 2, 5.0
_build2_0 = I2.build2


def build3(arch, hidden, d=128):
    """build2 with the neighbour-aware context encoder; base loaded from START and frozen"""
    import torch
    from torch import nn
    net = _build2_0(arch, hidden, d); ic = net.ic
    ic.ce = nn.Sequential(nn.Linear(IC.CT + 6 * NNB, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
    ic.ce.register_forward_hook(lambda m, i, o: setattr(net, "_h", o))
    enc0 = ic.encode

    def encode(cx, ccm, cnx, cst, cmask):
        Gc, Kc = cx.shape[:2]; o0 = cx[..., :NO * 13].reshape(Gc, Kc, NO, 13)[..., :3]; o1 = cnx[..., :NO * 13].reshape(Gc, Kc, NO, 13)[..., :3]
        ex = cst[..., 12] > 0.5                                                            # (Gc, NO)
        dd = (o0[..., :, None, :2] - o0[..., None, :, :2]).norm(dim=-1)                    # (Gc, Kc, NO, NO)
        bad = (~ex[:, None, None, :]) | torch.eye(NO, dtype=torch.bool, device=cx.device)[None, None]
        dd = dd.masked_fill(bad, 1e3); nb = dd.topk(NNB, -1, largest=False)                # nearest existing neighbours
        idx = nb.indices; ok = (nb.values < 1e2).float()[..., None]
        g = lambda t: torch.gather(t[..., None, :, :].expand(Gc, Kc, NO, NO, 3), 3, idx[..., None].expand(Gc, Kc, NO, NNB, 3))
        rel = (g(o0) - o0[..., None, :]) / 0.05; mv = (g(o1) - g(o0)) / 0.01
        extra = (torch.cat([rel, mv], -1) * ok).flatten(-2)                                # (Gc, Kc, NO, 6 * NNB)
        ce0 = ic.ce

        class _Cat(nn.Module):                                                             # feed [v1 token, neighbour features] to ce
            def forward(self, tok):
                return ce0(torch.cat([tok, extra], -1))
        ic.ce = _Cat()
        try:
            return enc0(cx, ccm, cnx, cst, cmask)
        finally:
            ic.ce = ce0
    ic.encode = encode
    sd = torch.load(START, map_location="cpu"); ic.base.load_state_dict(sd)
    for p in ic.base.parameters():
        p.requires_grad_(False)
    return net


I2.build2 = build3                                                                         # evalb builds arms through I2.build2
CTX = os.environ.get("ICWM3_CTX", "task")                                                  # arm B: ICWM3_CTX=probe


class DataP(B.DataB):
    """arm B: each scene's probe episode (icwm3/probes/<layout>.npz) appended to S / A; context transitions come from the probe only
    (half where an object moved > 1 mm over the 2-command transition, half uniform); targets unchanged (task episodes + bundles)"""

    def __init__(self, maxsc=None):
        super().__init__(maxsc)
        pdir = IC.SC.parent / "probes"; S, A, ct, mv = [self.S], [self.A], [], []; so, ao = len(self.S), len(self.A); self.pct = []
        for j, n in enumerate(self.names):
            d = np.load(pdir / f"{n}.npz"); s_, a_ = d["s"].astype(np.float32), d["a"].astype(np.float32); m_ = d["moved"]
            r0 = len(ct)
            for c in range(0, len(a_) - 1, 2):
                ct.append((so + c, ao + c, j)); mv.append(bool(m_[c:c + 2].any()))
            self.pct.append(np.arange(r0, len(ct))); S.append(s_); A.append(a_); so += len(s_); ao += len(a_)
        self.S, self.A = np.concatenate(S), np.concatenate(A)
        off = len(self.ct); self.ct = np.concatenate([self.ct, np.array(ct)]); self.near = np.concatenate([self.near, np.array(mv)])
        self.pct = [p_ + off for p_ in self.pct]

    def probe_ci(self, rng, j, k):
        pool = self.pct[j]; nr = pool[self.near[pool]]
        return np.concatenate([rng.choice(nr if len(nr) else pool, k // 2), rng.choice(pool, k - k // 2)])

    def sample(self, rng, scenes, nctx=None):
        out = list(super().sample(rng, scenes, nctx))
        out[0] = np.stack([self.probe_ci(rng, j, out[0].shape[1]) for j in scenes]); return tuple(out)


if CTX == "probe":
    B.DataB = DataP
    _rows0 = B._rows

    def _rows_probe(D, va):
        rows = _rows0(D, va); rng = np.random.default_rng(20261204)
        for r in rows:
            r["ci"] = D.probe_ci(rng, r["j"], 64)
        return rows
    B._rows = _rows_probe


def _wloss(m, x, cmd, tg, st):
    """v3 loss per window with v3's input noise; windows where a neighbour moves > 1 mm weighted WNEAR (normalised to mean 1)"""
    import torch
    import wm_meta as MT
    ex = st[..., 12]; xn = MT._noise(x.clone()); lo = lh = 0.0
    o0 = x[:, :NO * 13].view(-1, NO, 13)[:, 1:, :3]; o1 = tg[:, -1, :NO * 13].view(-1, NO, 13)[:, 1:, :3]
    near = (((o1 - o0).norm(dim=-1) > 0.001) & (st[:, 1:, 12] > 0.5)).any(1).float(); w = 1 + (WNEAR - 1) * near; w = w / w.mean()
    for u in range(V.U):
        xn = m.step(xn, st, cmd[:, 2 * u:2 * u + 2]); wu = 1.0 if u == 0 else 0.5
        lo = lo + (V.state_err(xn, tg[:, u], ex) * w).mean() * wu; lh = lh + (W3.hand_err(xn, tg[:, u]) * w).mean() * wu
    return lo + lh, float(lo), float(lh), float(near.mean())


def train(out):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    D = B.DataB(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None).use("nom"); ns = len(D.eps)   # DataP if ICWM3_CTX=probe
    val = max(1, min(IC.VAL, ns // 10)); tr_sc = np.arange(ns - val); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    net = build3("retrieval", 0).to(dev); m = W3.WMv3(net)
    tp = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(tp, 3e-4, weight_decay=1e-4); G = IC.G; NST = int(os.environ["ICWM3_STEPS"])
    print("icwm3 retrieval nom, context", CTX, "frozen start", START.name, "scenes", ns, "(val", val, ") steps", NST, "trainable", sum(p.numel() for p in tp),
          "context dropout", B.PDROP, "near weight", WNEAR, "neighbours", NNB, flush=True)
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
        co, cg, h, cm = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci, cm_, scenes, to))
        keep = to(rng.random(len(scenes)) >= B.PDROP).float(); drops += int((keep == 0).sum())
        net.ctx = (co * keep[:, None, None], cg * keep[:, None], h * keep[:, None, None, None], cm, to(gp))
        net.train(); loss, lo, lh, nr = _wloss(m, x, cmd, tg, st)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(tp, 1.0); opt.step(); net.ctx = None
        if it % 1000 == 0 or it == NST - 1:
            print("step", it, "loss", round(float(loss), 3), "objects", round(lo, 3), "hand", round(lh, 3), "near share", round(nr, 3), "K", IC.K,
                  "|zo|", round(float(net.ic.zo.weight.abs().mean()), 5), "|o|", round(float(net.o.weight.abs().mean()), 5), "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out)
    print("saved", out, "steps", NST, "dropped contexts", drops, "wall_s", round(time.time() - t0, 1), flush=True)


def refs(d):
    """none_nom.pt / none_true.pt: the frozen start in build2('none') layout (evalb picks the descriptor table from the name)"""
    import torch
    net = build3("none", 0)
    for n in ("none_nom.pt", "none_true.pt"):
        torch.save(net.state_dict(), Path(d) / n)
    print("refs saved", d, flush=True)


def _probe3(D, net, ST, S, A, CTt, to, va, dev):
    """ridge from per-object context codes (matched, 10 episodes, K 64) to the hidden draw: log f, log m, COM dx, dy, dz"""
    import torch
    rng = np.random.default_rng(11); ns = len(D.eps); trs = rng.choice(np.arange(ns - len(va)), min(400, ns - len(va)), replace=False)

    def feats(scs):
        Xf, Y = [], []
        with torch.no_grad():
            for j in scs:
                ci, cm_ = D.sample(rng, [j], nctx=10)[:2]
                co = net.encode(*I2._ctx_tensors(D, S, A, ST, CTt, ci, cm_, [j], to))[0][0].cpu().numpy()
                ex = D.ST_true[j][:, 12] > 0.5; dr = D.draw[j][ex]
                Xf.append(co[ex]); Y.append(np.c_[np.log(dr[:, :2]), dr[:, 2:] * 1000])
        return np.concatenate(Xf), np.concatenate(Y)
    Xt, Yt = feats(trs); Xv, Yv = feats(va)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; Xt, Xv = (Xt - mu) / sd, (Xv - mu) / sd
    Xt1, Xv1 = np.c_[Xt, np.ones(len(Xt))], np.c_[Xv, np.ones(len(Xv))]
    W = np.linalg.solve(Xt1.T @ Xt1 + 1.0 * np.eye(Xt1.shape[1]), Xt1.T @ Yt); P_ = Xv1 @ W
    r2 = 1 - ((Yv - P_) ** 2).sum(0) / ((Yv - Yv.mean(0)) ** 2).sum(0)
    return {"objects train / held-out": [len(Xt), len(Xv)], **{f"R2 {k}": round(float(v), 3) for k, v in zip(("log friction", "log mass", "COM dx", "COM dy", "COM dz"), r2)}}


B._probe = _probe3

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1])
    elif a[0] == "refs":
        refs(a[1])
    elif a[0] == "evalb":
        B.evalb(a[1], a[2:])
