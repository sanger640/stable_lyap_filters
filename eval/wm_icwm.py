"""In-context world model (pnp_protocol state_filter_v2.wm_gso.in_context_wm; user 2026-12-02: "yes go with the defaults").
v3 + a context encoder: the model reads K recorded transitions (state, 2 commands, state 0.2 s later) from the robot's own task episodes in
a scene and adapts to that scene in one forward pass, with no gradient steps on site.
  context token per (transition, object): the object's pose and motion over the transition, the hand's position and motion relative to it,
      the 2 commands relative to it, the finger opening, the object's descriptors (as v3's tokens)
  attention pooling over the K transitions (masked softmax of a learned score) -> per-object scene code (DC = 32); global code = mean over
      the scene's objects
  injection: object token += Lo(code_o), robot token += Lg(code_g), Lo / Lg zero-initialised -> at the start the model IS v3
  training: warm start wm_v3.pt (all weights trained); per step G scenes; per scene the context comes from 1-10 random episodes (K = 64
      transitions: half where a neighbour (any object but the picked one) moved > 1 mm over the transition, ~8% of transitions, half uniform), the targets (11 play + 5 bundle 4-step windows)
      from OTHER episodes of the same scene; loss = v3's (wm_meta.v3_loss, input noise as v3); last VAL scenes held out (val loss)
Data: results/program_b/wm_gso/icwm/scenes/<layout>.npz (eval/icwm_scenes.py).
  train <out.pt> <steps> [every]          (ICWM_MAXSC env: first n scenes only, smoke)
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm.py train results/program_b/wm_gso/icwm/wm_icwm.pt 100000 20000"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v2 as V  # noqa: E402
import wm_v3 as W3  # noqa: E402

NO, D1 = W3.NO, W3.D1
K, DC, G, NP_, NB_, NCTX_MAX, VAL = 64, 32, 24, 11, 5, 10, 40
SC = Path(__file__).resolve().parent.parent / "results/program_b/wm_gso/icwm/scenes"
CT = 3 + 6 + 3 + 6 + 6 + 3 + 6 + 2 + 1 + 13


def build(d=128, layers=4):
    import torch
    from torch import nn
    base = W3.net(d, layers)

    class ICWM(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.ce = nn.Sequential(nn.Linear(CT, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
            self.cs = nn.Linear(d, 1); self.cv = nn.Linear(d, DC)
            self.zo = nn.Linear(DC, d); self.zg = nn.Linear(DC, d)
            for z in (self.zo, self.zg):
                nn.init.zeros_(z.weight); nn.init.zeros_(z.bias)
            self.co = self.cg = None                                    # per-sample codes (B, NO, DC), (B, DC), set before stepping

        def encode(self, cx, ccm, cnx, cst, cmask):
            """cx / cnx (Gc, Kc, D2) states before / after, ccm (Gc, Kc, 2, 4) commands, cst (Gc, NO, NS), cmask (Gc, Kc) -> codes"""
            Gc, Kc = cx.shape[:2]; o0 = cx[..., :NO * 13].reshape(Gc, Kc, NO, 13); o1 = cnx[..., :NO * 13].reshape(Gc, Kc, NO, 13)
            hp0, hp1, fg = cx[..., D1:D1 + 3], cnx[..., D1:D1 + 3], cx[..., D1 + 10:D1 + 11]
            st = cst[:, None].expand(Gc, Kc, NO, cst.shape[-1])
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            rel = ((ccm[:, :, None, :, :3] - o0[..., None, :3]) / 0.04).flatten(3)
            tok = torch.cat([(o0[..., :3] - hp0[:, :, None]) / 0.05, V.rot6(o0[..., 3:7]), (o1[..., :3] - o0[..., :3]) / 0.01,
                             V.rot6(o1[..., 3:7]) - V.rot6(o0[..., 3:7]), torch.cat([o1[..., 7:10] / 0.1, o1[..., 10:13] / 2.0], -1),
                             ((hp1 - hp0) / 0.01)[:, :, None].expand(Gc, Kc, NO, 3), rel, ccm[..., 3][:, :, None].expand(Gc, Kc, NO, 2),
                             (fg / 0.04)[:, :, None].expand(Gc, Kc, NO, 1), stn], -1)
            h = self.ce(tok); s = self.cs(h)[..., 0].masked_fill(~cmask[:, :, None], -1e9)
            w = torch.softmax(s, 1)[..., None]; co = (w * self.cv(h)).sum(1)                      # (Gc, NO, DC)
            ex = cst[..., 12:13]; cg = (co * ex).sum(1) / ex.sum(1).clamp(min=1.0)
            return co, cg

        def forward(self, x, st, cmd2):
            b = self.base; B = len(x); o = x[:, :NO * 13].view(B, NO, 13); tg = x[:, NO * 13:NO * 13 + 3]; grip = x[:, NO * 13 + 3:NO * 13 + 4]
            hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]; C = b.C
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).flatten(2)
            tok = torch.cat([(o[..., :3] - hp[:, None]) / 0.05, (o[..., :3] - tg[:, None]) / 0.05, (o[..., :3] - C) / 0.2, V.rot6(o[..., 3:7]),
                             o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, stn, rel], -1)
            rob = torch.cat([(tg - C) / 0.2, (hp - C) / 0.2, V.rot6(hq), hv / 0.1, fg / 0.04, grip, ((cmd2[..., :3] - tg[:, None]) / 0.04).flatten(1),
                             ((cmd2[..., :3] - hp[:, None]) / 0.04).flatten(1), cmd2[..., 3]], -1)
            ho, hr = b.eo(tok), b.er(rob)
            if self.co is not None:
                co, cg = self.co, self.cg
                if len(co) != B:                                     # one scene's codes for a whole batch (inside the filter)
                    co, cg = co.expand(B, -1, -1), cg.expand(B, -1)
                ho = ho + self.zo(co); hr = hr + self.zg(cg)
            h = torch.cat([hr[:, None], ho], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 12] < 0.5], 1)
            z = b.tr(h, src_key_padding_mask=pad)
            return b.ho(z[:, 1:]), b.hh(z[:, 0])
    return ICWM()


class Data:
    """all scenes in flat arrays + per-episode index ranges (play windows, context transitions, bundle windows)"""

    def __init__(self, maxsc=None):
        fs = sorted(SC.glob("*.npz"), key=lambda p: p.name)
        fs = [f for f in fs if not f.name.endswith(".tmp.npz")][:maxsc] if maxsc else [f for f in fs if not f.name.endswith(".tmp.npz")]
        S, A, ST, BX, BU = [], [], [], [], []; pw, ct, near, sc = [], [], [], []; so = ao = bo = 0; self.eps = []   # eps[j] = list per episode
        for j, f in enumerate(fs):
            d = np.load(f); st = d["ep_start"]; ST.append(d["static"]); E = []
            bseed = d["scene"].astype(int) if "X" in d.files else np.zeros(0, int)
            if "X" in d.files:
                BX.append(d["X"].astype(np.float32)); BU.append(d["U"].astype(np.float32))
            for e in range(len(st) - 1):
                n = int(st[e + 1] - st[e]); s0 = so + int(st[e]) + e; a0 = ao + int(st[e])
                p0 = len(pw); pw += [(s0 + c, a0 + c, j) for c in range(0, n - 2 * V.U + 1, 2)]
                c0 = len(ct)
                se = d["s"][int(st[e]) + e:int(st[e + 1]) + e + 1]; o = se[:, :NO * 13].reshape(len(se), NO, 13)[:, :, :3]
                ex = d["static"][1:, 12] > 0.5
                for c in range(0, n - 1, 2):
                    ct.append((s0 + c, a0 + c, j))
                    near.append(bool((np.linalg.norm(o[c + 2, 1:] - o[c, 1:], axis=1)[ex] > 0.001).any()))   # a neighbour moved (contact)
                bi = np.nonzero(bseed == int(d["seed"][e]))[0] + bo
                E.append((p0, len(pw), c0, len(ct), bi))
            self.eps.append(E); S.append(d["s"].astype(np.float32)); A.append(d["a"].astype(np.float32))
            so += len(d["s"]); ao += len(d["a"]); bo += len(bseed)
        self.S, self.A, self.ST = np.concatenate(S), np.concatenate(A), np.stack(ST)
        self.BX = np.concatenate(BX) if BX else np.zeros((0, 11, self.S.shape[1]), np.float32)
        self.BU = np.concatenate(BU) if BU else np.zeros((0, 20, 4), np.float32)
        self.pw, self.ct, self.near = np.array(pw), np.array(ct), np.array(near)
        self.names = [f.stem for f in fs]

    def sample(self, rng, scenes, nctx=None):
        """per scene: context from k random episodes (K transitions, half near an object), targets from the OTHER episodes
        -> context index (G, K) into ct, mask (G, K), play rows + their scene slot, bundle rows / starts + their scene slot"""
        cidx, prow, pg, brow, bt, bg = [], [], [], [], [], []
        for g, j in enumerate(scenes):
            E = self.eps[j]; n = len(E); k = int(rng.integers(1, min(NCTX_MAX, n - 1) + 1)) if nctx is None else min(nctx, n - 1)
            perm = rng.permutation(n); ce, te = perm[:k], perm[k:]
            pool = np.concatenate([np.arange(E[e][2], E[e][3]) for e in ce]); nr = pool[self.near[pool]]
            cidx.append(np.concatenate([rng.choice(nr if len(nr) else pool, K // 2), rng.choice(pool, K - K // 2)]))
            pp = np.concatenate([np.arange(E[e][0], E[e][1]) for e in te]); bb = np.concatenate([E[e][4] for e in te])
            nb = NB_ if len(bb) else 0
            prow += list(rng.choice(pp, NP_ + NB_ - nb)); pg += [g] * (NP_ + NB_ - nb)
            if nb:
                brow += list(rng.choice(bb, nb)); bt += list(rng.integers(0, self.BX.shape[1] - V.U, nb)); bg += [g] * nb
        return (np.stack(cidx), np.ones((len(scenes), K), bool), np.array(prow), np.array(pg), np.array(brow, int), np.array(bt, int), np.array(bg, int))


def train(out, steps, every=0):
    import torch
    import wm_meta as MT
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    D = Data(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None); ns = len(D.eps); val = max(1, min(VAL, ns // 10))
    tr_sc, va_sc = np.arange(ns - val), np.arange(ns - val, ns)
    to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    net = build().to(dev); net.base.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); m = W3.WMv3(net)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    print("in-context WM from wm_v3.pt: scenes", ns, "(val", val, ") play windows", len(D.pw), "context transitions", len(D.ct), "neighbour-moved share",
          round(float(D.near.mean()), 3), "bundle windows", len(D.BX), "| per step", G, "scenes x (", NP_, "play +", NB_, "bundle ), K", K, flush=True)

    def batch(scenes, nctx=None):
        ci, cm_, prow, pg, brow, bt, bg = D.sample(rng, scenes, nctx); sc = to(np.asarray(scenes))
        c = CTt[to(ci)]                                                   # (G, K, 3): state row, command row, scene
        cx, cnx = S[c[..., 0]], S[c[..., 0] + 2]; ccm = torch.stack([A[c[..., 1]], A[c[..., 1] + 1]], 2)
        co, cg = net.encode(cx, ccm, cnx, ST[sc], to(cm_))
        p = to(D.pw[prow]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + j] for j in range(2 * V.U)], 1)
        tg = torch.stack([S[p[:, 0] + 2 * (j + 1)] for j in range(V.U)], 1); st = ST[p[:, 2]]; gp = pg
        if len(brow):
            b, t = to(brow), to(bt); xb = BX[b, t]; cmb = torch.stack([BU[b, 2 * t + j] for j in range(2 * V.U)], 1)
            tgb = torch.stack([BX[b, t + 1 + j] for j in range(V.U)], 1)
            x, cmd, tg = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]); st = torch.cat([st, ST[sc[to(bg)]]]); gp = np.concatenate([pg, bg])
        gt = to(gp); net.co, net.cg = co[gt], cg[gt]
        return x, cmd, tg, st
    t0 = time.time()
    for it in range(steps):
        net.train(); x, cmd, tg, st = batch(rng.choice(tr_sc, G, replace=len(tr_sc) < G))
        loss, lo, lh = MT.v3_loss(m, x, cmd, tg, st)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 1000 == 0 or it == steps - 1:
            with torch.no_grad():
                net.eval(); vs = rng.choice(va_sc, min(G, len(va_sc)), replace=len(va_sc) < G)
                xv = batch(vs); lv = MT.v3_loss(m, *xv)[0]
                net.co = torch.zeros_like(net.co); net.cg = torch.zeros_like(net.cg); l0 = MT.v3_loss(m, *xv)[0]
            print("step", it, "loss", round(float(loss), 3), "objects", round(lo, 3), "hand", round(lh, 3), "| val", round(float(lv), 3),
                  "val no-context", round(float(l0), 3), "| gate |zo|", round(float(net.zo.weight.abs().mean()), 5), "wall_s", round(time.time() - t0), flush=True)
        if every and (it + 1) % every == 0 and it + 1 < steps:
            ck = str(Path(out).with_name(f"{Path(out).stem}_s{it + 1}.pt")); torch.save(net.state_dict(), ck); print("CK", it + 1, ck, flush=True)
    net.co = net.cg = None; Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out)
    print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 0)
