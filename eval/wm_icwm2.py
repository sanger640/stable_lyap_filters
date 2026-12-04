"""In-context world model v2, Stage A (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v2, stage A; user 2026-12-02 "ok" to build it).
Mechanism test on the EXISTING icwm scenes, no new recording: hide the object descriptors (size, centre, COM, mass, gyration,
friction; every column but the exists flag) from the model, so geometry must be read from context. Arms (same data, same wall clock):
  none / visible     v3 with descriptors (reference: what hiding costs)
  none / hidden      v3 without descriptors, no context
  summary / hidden   v1 encoder (attention pooling -> per-object 32-d code + global code)
  retrieval / hidden v1 encoder + each object token cross-attends (4 heads) to that object's K context tokens; zero-init output
Training as wm_icwm.train (warm start wm_v3.pt, AdamW 3e-4, cosine over the wall-clock budget, v3 loss + input noise, 24 scenes x
(11 play + 5 bundle) targets from episodes not in the context) except K drawn per step from (32, 64, 128) so attention sees varied
context sizes. Evaluation (evala): fixed set, 40 held-out scenes x 50 target windows (40 play + 10 bundle) from episodes not in the
context, per-window loss without input noise; context from 10 episodes (K 64) and from the same 10 episodes with K 256 (more context, never the targets' episodes); context arms
also with the context switched off (codes zeroed / no retrieval).
  train <arch> <hidden 0|1> <out.pt> <budget_s>
  evala <out.json> <arm.pt>...            (arm name from the file: <arch>_<vis|hid>*.pt)
  bake  <arm.pt> <L>_play.npz <n episodes> <K> <out.pt>      fit <baked.pt> <npz>   (env ICWM2_ARCH / ICWM2_HIDDEN set by name)
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm2.py train retrieval 1 results/program_b/wm_gso/icwm2/retrieval_hid.pt 3300"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v2 as V  # noqa: E402
import wm_v3 as W3  # noqa: E402
import wm_icwm as IC  # noqa: E402

NO, D1, DC = W3.NO, W3.D1, IC.DC
KS = (32, 64, 128)
_V3NET = W3.net


def hide(st):
    st = st.clone(); st[..., :12] = 0
    return st


def build2(arch, hidden, d=128):
    import torch
    from torch import nn
    saved = W3.net; W3.net = _V3NET
    try:
        ic = IC.build(d)
    finally:
        W3.net = saved

    class M2(nn.Module):
        def __init__(self):
            super().__init__()
            self.ic = ic; self.arch = arch; self.hidden = bool(hidden); self.nh = 4
            if arch == "retrieval":
                self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
                nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
            self._h = None; self.ctx = None                               # ctx = (co, cg, h (G, NO, K, d), mask (G, K)) or None
            ic.ce.register_forward_hook(lambda m, i, o: setattr(self, "_h", o))

        def encode(self, cx, ccm, cnx, cst, cmask):
            cst = hide(cst) if self.hidden else cst
            co, cg = self.ic.encode(cx, ccm, cnx, cst, cmask)
            return co, cg, self._h.permute(0, 2, 1, 3), cmask            # h: (G, K, NO, d) -> (G, NO, K, d)

        def forward(self, x, st, cmd2):
            st = hide(st) if self.hidden else st
            b = self.ic.base; B = len(x); o = x[:, :NO * 13].view(B, NO, 13); tg = x[:, NO * 13:NO * 13 + 3]; grip = x[:, NO * 13 + 3:NO * 13 + 4]
            hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]; C = b.C
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).flatten(2)
            tok = torch.cat([(o[..., :3] - hp[:, None]) / 0.05, (o[..., :3] - tg[:, None]) / 0.05, (o[..., :3] - C) / 0.2, V.rot6(o[..., 3:7]),
                             o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, stn, rel], -1)
            rob = torch.cat([(tg - C) / 0.2, (hp - C) / 0.2, V.rot6(hq), hv / 0.1, fg / 0.04, grip, ((cmd2[..., :3] - tg[:, None]) / 0.04).flatten(1),
                             ((cmd2[..., :3] - hp[:, None]) / 0.04).flatten(1), cmd2[..., 3]], -1)
            ho, hr = b.eo(tok), b.er(rob)
            if self.arch != "none" and self.ctx is not None:
                co, cg, h, cm = self.ctx[:4]; gi = self.ctx[4] if len(self.ctx) > 4 else None
                if gi is None:                                            # one scene's context for a whole batch
                    gi = torch.zeros(B, dtype=torch.long, device=x.device)
                ho = ho + self.ic.zo(co)[gi]; hr = hr + self.ic.zg(cg)[gi]
                if self.arch == "retrieval":
                    nh, dh = self.nh, ho.shape[-1] // self.nh; K = h.shape[2]; cm = cm[gi]
                    q = self.q(ho).view(B, NO, nh, dh); k = self.k(h)[gi].view(B, NO, K, nh, dh); v = self.v(h)[gi].view(B, NO, K, nh, dh)
                    a = torch.einsum("bnhd,bnkhd->bnhk", q, k) / dh ** 0.5
                    a = a.masked_fill(~cm[:, None, None, :], -1e9).softmax(-1)
                    ho = ho + self.o(torch.einsum("bnhk,bnkhd->bnhd", a, v).reshape(B, NO, -1))
            hh = torch.cat([hr[:, None], ho], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 12] < 0.5], 1)
            z = b.tr(hh, src_key_padding_mask=pad)
            return b.ho(z[:, 1:]), b.hh(z[:, 0])
    return M2()


def _ctx_tensors(D, S, A, ST, CTt, ci, cm_, scenes, to):
    import torch
    c = CTt[to(ci)]; cx, cnx = S[c[..., 0]], S[c[..., 0] + 2]; ccm = torch.stack([A[c[..., 1]], A[c[..., 1] + 1]], 2)
    return cx, ccm, cnx, ST[to(np.asarray(scenes))], to(cm_)


def train(arch, hidden, out, budget):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    D = IC.Data(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None); ns = len(D.eps); val = max(1, min(IC.VAL, ns // 10))
    tr_sc = np.arange(ns - val); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    net = build2(arch, hidden).to(dev); net.ic.base.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); m = W3.WMv3(net)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); G = IC.G
    print("icwm2", arch, "hidden" if hidden else "visible", "scenes", ns, "budget_s", budget, "K per step from", KS, flush=True)
    t0 = time.time(); it = 0; NST = int(os.environ.get("ICWM2_STEPS", "0"))   # ICWM2_STEPS: equal steps per arm (GPU shared), else wall clock
    while True:
        el = time.time() - t0
        if (NST and it >= NST) or (not NST and el >= budget):
            break
        frac = it / NST if NST else el / budget
        for g_ in opt.param_groups:
            g_["lr"] = 3e-4 * 0.5 * (1 + np.cos(np.pi * frac))
        IC.K = int(rng.choice(KS)); scenes = rng.choice(tr_sc, G, replace=len(tr_sc) < G)
        ci, cm_, prow, pg, brow, bt, bg = D.sample(rng, scenes)
        p = to(D.pw[prow]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + j] for j in range(2 * V.U)], 1)
        tg = torch.stack([S[p[:, 0] + 2 * (j + 1)] for j in range(V.U)], 1); st = ST[p[:, 2]]; gp = pg
        if len(brow):
            b_, t_ = to(brow), to(bt); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + j] for j in range(2 * V.U)], 1)
            tgb = torch.stack([BX[b_, t_ + 1 + j] for j in range(V.U)], 1)
            x, cmd, tg = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]); st = torch.cat([st, ST[to(np.asarray(scenes))[to(bg)]]]); gp = np.concatenate([pg, bg])
        if arch != "none":
            net.ctx = net.encode(*_ctx_tensors(D, S, A, ST, CTt, ci, cm_, scenes, to)) + (to(gp),)
        net.train(); loss, lo, lh = IC_loss(m, x, cmd, tg, st)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); net.ctx = None
        if it % 2000 == 0:
            print("step", it, "loss", round(float(loss), 3), "objects", round(lo, 3), "hand", round(lh, 3), "K", IC.K, "wall_s", round(el), flush=True)
        it += 1
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out)
    print("saved", out, "steps", it, "wall_s", round(time.time() - t0, 1), flush=True)


def IC_loss(m, x, cmd, tg, st):
    import wm_meta as MT
    return MT.v3_loss(m, x, cmd, tg, st)


def _per_window(m, x, cm, tg, st):
    """v3 loss per window, no input noise"""
    ex = st[..., 12]; out = 0.0
    for u in range(V.U):
        x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
        out = out + (V.state_err(x, tg[:, u], ex) + W3.hand_err(x, tg[:, u])) * w
    return out


def _arm(path):
    n = Path(path).stem.split("_"); return n[0], 1 if n[1].startswith("hid") else 0


def evala(out, paths):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); D = IC.Data(int(os.environ["ICWM_MAXSC"]) if os.environ.get("ICWM_MAXSC") else None)
    ns = len(D.eps); val = max(1, min(IC.VAL, ns // 10)); va = np.arange(ns - val, ns); to = lambda v: torch.as_tensor(np.asarray(v), device=dev)
    S, A, ST, BX, BU = to(D.S), to(D.A), to(D.ST), to(D.BX), to(D.BU); CTt = to(D.ct)
    rng = np.random.default_rng(20261203); rows = []                    # same targets for every context: windows from the episodes NOT in the 10-episode context
    for j in va:
        E = D.eps[j]; n = len(E); perm = rng.permutation(n); te = perm[10:]
        pp = np.concatenate([np.arange(E[e][0], E[e][1]) for e in te]); bb = np.concatenate([E[e][4] for e in te])
        tgt = (rng.choice(pp, 40), rng.choice(bb, 10) if len(bb) else np.zeros(0, int), rng.integers(0, D.BX.shape[1] - V.U, 10))
        cis = {}
        for name, nctx, k in (("ctx10_K64", 10, 64), ("ctx10_K256", 10, 256)):
            pool = np.concatenate([np.arange(E[e][2], E[e][3]) for e in perm[:min(nctx, n)]]); nr = pool[D.near[pool]]
            cis[name] = np.concatenate([rng.choice(nr if len(nr) else pool, k // 2), rng.choice(pool, k - k // 2)])
        rows.append((j, cis) + tgt)
    sets = {"ctx10_K64": [(j, c["ctx10_K64"], pr, br, bt) for j, c, pr, br, bt in rows],
            "ctx10_K256": [(j, c["ctx10_K256"], pr, br, bt) for j, c, pr, br, bt in rows]}
    res = {}
    for path in paths:
        arch, hidden = _arm(path); net = build2(arch, hidden).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval(); m = W3.WMv3(net)
        r = {}
        for sname, rows in sets.items():
            modes = ("context", "off") if arch != "none" else ("none",)
            for mode in modes:
                if mode == "none" and sname != "ctx10_K64":
                    continue
                L = []
                with torch.no_grad():
                    for j, ci, pr, br, bt in rows:
                        p = to(D.pw[pr]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1] + q] for q in range(2 * V.U)], 1)
                        tg = torch.stack([S[p[:, 0] + 2 * (q + 1)] for q in range(V.U)], 1); st = ST[p[:, 2]]
                        if len(br):
                            b_, t_ = to(br), to(bt); xb = BX[b_, t_]; cmb = torch.stack([BU[b_, 2 * t_ + q] for q in range(2 * V.U)], 1)
                            tgb = torch.stack([BX[b_, t_ + 1 + q] for q in range(V.U)], 1)
                            x, cmd, tg, st = torch.cat([x, xb]), torch.cat([cmd, cmb]), torch.cat([tg, tgb]), torch.cat([st, ST[to([j] * len(br))]])
                        if mode == "context":
                            net.ctx = net.encode(*_ctx_tensors(D, S, A, ST, CTt, ci[None], np.ones((1, len(ci)), bool), [j], to))
                        else:
                            net.ctx = None
                        L.append(_per_window(m, x, cmd, tg, st).cpu().numpy())
                L = np.concatenate(L); key = "no context" if mode in ("off", "none") else sname
                r[key if mode != "context" else sname] = {"windows": len(L), "median": round(float(np.median(L)), 4), "mean": round(float(L.mean()), 3),
                                                        "q25": round(float(np.quantile(L, 0.25)), 4), "q75": round(float(np.quantile(L, 0.75)), 4)}
        res[Path(path).stem] = r; print(Path(path).stem, json.dumps(r), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


# ---- site offline check: bake a layout's context (as wm_icwm_bake) into a model W3.load can build (env ICWM2_ARCH, ICWM2_HIDDEN)
def baked2():
    import torch
    from torch import nn
    arch, hidden = os.environ["ICWM2_ARCH"], int(os.environ["ICWM2_HIDDEN"]); K = int(os.environ.get("ICWM2_K", "64"))

    class B2(nn.Module):
        def __init__(self):
            super().__init__(); self.m = build2(arch, hidden)
            self.register_buffer("bco", torch.zeros(1, NO, DC)); self.register_buffer("bcg", torch.zeros(1, DC))
            self.register_buffer("bh", torch.zeros(1, NO, K, 128)); self.register_buffer("bcm", torch.ones(1, K, dtype=torch.bool))

        def forward(self, x, st, cmd2):
            self.m.ctx = (self.bco, self.bcg, self.bh, self.bcm) if arch != "none" else None
            return self.m(x, st, cmd2)
    return B2()


if os.environ.get("ICWM2_ARCH"):
    W3.net = baked2


def bake(path, play, n, k, out):
    import torch
    import wm_icwm_bake as IB  # noqa  (its context sampler; WM_ARCH unset, so it does not patch W3.net)
    arch, hidden = _arm(path); IC.K = IB.K = int(k); os.environ.update(ICWM2_ARCH=arch, ICWM2_HIDDEN=str(hidden), ICWM2_K=str(k))
    m = build2(arch, hidden); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    b = baked2(); b.m.load_state_dict(m.state_dict())
    if arch != "none":
        cx, ccm, cnx, static, info = IB.context(play, n)
        T = lambda v: torch.as_tensor(v)[None]
        with torch.no_grad():
            co, cg, h, cm = m.encode(T(cx), T(ccm), T(cnx), T(static), torch.ones(1, len(cx), dtype=torch.bool))
        b.bco.copy_(co); b.bcg.copy_(cg); b.bh.copy_(h); b.bcm.copy_(cm)
    else:
        info = {}
    torch.save(b.state_dict(), out); print("baked2", Path(out).name, arch, "hidden" if hidden else "visible", "K", k, json.dumps(info), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3], float(a[4]))
    elif a[0] == "evala":
        evala(a[1], a[2:])
    elif a[0] == "bake":
        bake(a[1], a[2], int(a[3]), int(a[4]), a[5])
    elif a[0] == "fit":                                   # env ICWM2_ARCH / ICWM2_HIDDEN / ICWM2_K must match the baked file
        print(json.dumps({Path(p).stem: W3.fit(a[1], p) for p in a[2:]}), flush=True)
