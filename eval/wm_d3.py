"""D3 architecture race (pnp_protocol state_filter_v2 wm_gso.arch_race, user 2026-11-30 "go ahead with d3").
D2 showed wm_v3's network CAN fit falls when it has capacity per example (81.5 deg vs true 85.6 on 3k memorised windows) and D2b
showed the outcome is decided by the start (nudged-average tilt 81.8 deg), so v3's half falls are capacity at full data scale.
Candidates, each a drop-in for wm_v3.net (same inputs x / st / cmd2, same outputs: 12 numbers per object + 10 for the hand, same
step, loss, data, input noise and optimiser as wm_v3; select with env WM_ARCH, imported BEFORE wm_v3.install / train / fit):
  v3     wm_v3 as is (d 128, 4 layers, 0.61M parameters)
  big    the same transformer at width 256 (about 4x the parameters)
  pg     point-graph prototype on EXISTING data: each object = 26 points on its box (8 corners, 12 edge midpoints, 6 face centres;
         box = the per-object half-extents and box centre already in the state), 9 gripper points (4 per finger + palm, from the
         hand pose and finger opening; geometry measured from the Panda model), one centre node per object, one robot node.
         Edges: point <-> own centre; object point <-> centre of ANOTHER object when the point is within 2 cm of that object's box
         (exact point-to-box signed distance, contact normal, relative velocity at the point); gripper point <-> object centre the
         same way; robot <-> every object centre; robot <-> gripper points. Separate weights per edge and node type, 6 rounds of
         message passing (sum), residual, LayerNorm. Contacts are rebuilt every step from the predicted poses. Decoded at object
         centres (12) and the robot node (10). bf16 autocast inside the network.
usage: WM_ARCH=big|pg python3 eval/wm_d3.py train|fit|damp|probe ...   (train/fit as wm_v3; probe <steps>: speed + memory)
"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wm_v2 as V  # noqa: E402
import wm_v3 as W3  # noqa: E402

NO, D1 = V.NO, V.D1
ARCH = os.environ.get("WM_ARCH", "v3")
TABLE_Z = None
R_CONTACT = 0.02
ROUNDS = int(os.environ.get("WM_PG_ROUNDS", 6))
S = np.array([s for s in np.ndindex(3, 3, 3) if s != (1, 1, 1)], np.float32) - 1.0        # 26 sign patterns: corners, edges, faces


def _fingers(fg):
    """gripper points in the hand-site frame (B, 9, 3) for finger opening fg (B, 1); measured on the Panda model (finger_probe.py)"""
    import torch
    o = fg / 2; B = len(fg); pts = []
    for s in (1.0, -1.0):
        pts += [torch.cat([o * 0, s * (o + 0.0055), o * 0 + 0.010], -1), torch.cat([o * 0, s * (o + 0.026), o * 0 - 0.020], -1),
                torch.cat([o * 0 + 0.0144, s * (o + 0.0157), o * 0], -1), torch.cat([o * 0 - 0.0144, s * (o + 0.0157), o * 0], -1)]
    pts.append(torch.zeros(B, 3, device=fg.device) + torch.tensor([0.0, 0.0, -0.06], device=fg.device))
    return torch.stack(pts, 1)


def _qmat(q):
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def _box_sdf(xl, h):
    """point(s) in a box's local frame (centred), half-extents h -> signed distance, outward normal (local), both (..., 1), (..., 3)"""
    import torch
    q = xl.abs() - h; out = q.clamp(min=0); dout = out.norm(dim=-1, keepdim=True); qin = q.max(-1, keepdim=True).values
    sdf = dout + qin.clamp(max=0)
    n_out = torch.sign(xl) * out / dout.clamp(min=1e-9)
    n_in = torch.sign(xl) * torch.nn.functional.one_hot(q.argmax(-1), 3).to(xl.dtype)
    return sdf, torch.where(dout > 1e-9, n_out, n_in)


def pg_net(d=128):
    import torch
    from torch import nn
    import pnp_task as P
    tz = float(P.TABLE_Z); NP, NF = len(S), 9

    def mlp(i, o=d):
        return nn.Sequential(nn.Linear(i, d), nn.ReLU(), nn.Linear(d, o), nn.LayerNorm(o))
    EF = {"pc": 6, "cp": 6, "pj": 10, "jp": 10, "fj": 10, "jf": 10, "rc": 12, "cr": 12, "fr": 3, "rf": 3}
    SRC = {"pc": "p", "cp": "c", "pj": "p", "jp": "c", "fj": "f", "jf": "c", "rc": "r", "cr": "c", "fr": "f", "rf": "r"}
    DST = {"pc": "c", "cp": "p", "pj": "c", "jp": "p", "fj": "c", "jf": "f", "rc": "c", "cr": "r", "fr": "r", "rf": "f"}
    NF_IN = {"p": 10, "c": 28, "f": 3 + 3 + NF, "r": 31}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.en = nn.ModuleDict({k: mlp(v) for k, v in NF_IN.items()}); self.ee = nn.ModuleDict({k: mlp(v) for k, v in EF.items()})
            self.pe = nn.ModuleList([nn.ModuleDict({k: mlp(3 * d) for k in EF}) for _ in range(ROUNDS)])
            self.pn = nn.ModuleList([nn.ModuleDict({k: mlp(2 * d) for k in NF_IN}) for _ in range(ROUNDS)])
            self.ho = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 12)); self.hh = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 10))
            self.register_buffer("C", torch.tensor([0.56, 0.0, 0.4])); self.register_buffer("S", torch.as_tensor(S))
            self.register_buffer("FID", torch.eye(NF))
            self.stats = {}

        def graph(self, x, st, cmd2):
            """geometry in fp32 -> node features, edge (src, dst, features) per type"""
            B = len(x); o = x[:, :NO * 13].view(B, NO, 13); tg = x[:, NO * 13:NO * 13 + 3]; grip = x[:, NO * 13 + 3:NO * 13 + 4]
            hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]; C = self.C
            pos, R, lv, av = o[..., :3], _qmat(o[..., 3:7]), o[..., 7:10], o[..., 10:13]
            h, c, ex = st[..., 0:3].clamp(min=0.002), st[..., 3:6], st[..., 12] > 0.5
            pb = c[:, :, None] + h[:, :, None] * self.S                                        # (B, NO, NP, 3) body frame
            rw = torch.einsum("bnij,bnpj->bnpi", R, pb); pw = pos[:, :, None] + rw; vp = lv[:, :, None] + torch.cross(av[:, :, None].expand_as(rw), rw, -1)
            Rh = _qmat(hq); fl = _fingers(fg); fw = hp[:, None] + torch.einsum("bij,bfj->bfi", Rh, fl)
            dev = x.device; bi = torch.arange(B, device=dev)
            # node features
            Np = torch.cat([rw / 0.05, self.S.expand(B, NO, NP, 3), vp / 0.1, (pw[..., 2:3] - tz) / 0.02], -1).reshape(B * NO * NP, -1)
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            Nc = torch.cat([(pos - C) / 0.2, V.rot6(o[..., 3:7]), lv / 0.1, av / 2.0, stn], -1).reshape(B * NO, -1)
            Nf = torch.cat([fl / 0.05, (hv / 0.1)[:, None].expand(B, NF, 3), self.FID.expand(B, NF, NF)], -1).reshape(B * NF, -1)
            Nr = torch.cat([(tg - C) / 0.2, (hp - C) / 0.2, V.rot6(hq), hv / 0.1, fg / 0.04, grip, ((cmd2[..., :3] - tg[:, None]) / 0.04).flatten(1),
                            ((cmd2[..., :3] - hp[:, None]) / 0.04).flatten(1), cmd2[..., 3]], -1)
            E = {}
            # point <-> own centre (existing objects)
            pidx = torch.arange(B * NO * NP, device=dev).view(B, NO, NP); cidx = torch.arange(B * NO, device=dev).view(B, NO)
            m = ex[:, :, None].expand(B, NO, NP); ps, cs = pidx[m], cidx[:, :, None].expand(B, NO, NP)[m]
            f = torch.cat([rw / 0.05, self.S.expand(B, NO, NP, 3)], -1)[m]; E["pc"] = (ps, cs, f); E["cp"] = (cs, ps, f)

            def contact(pts, vel, valid):                                                  # pts (B, M, 3) vs every object's box
                xl = torch.einsum("bnji,bmnj->bmni", R, pts[:, :, None] - pos[:, None]) - c[:, None]   # (B, M, NO, 3) local, box-centred
                sd, nl = _box_sdf(xl, h[:, None]); nw = torch.einsum("bnij,bmnj->bmni", R, nl)
                rj = pts[:, :, None] - pos[:, None]; vj = lv[:, None] + torch.cross(av[:, None].expand_as(rj), rj, -1)
                ok = (sd[..., 0] < R_CONTACT) & valid & ex[:, None]
                b_, m_, n_ = ok.nonzero(as_tuple=True)
                ft = torch.cat([sd / 0.02, nw, rj / 0.05, (vel[:, :, None] - vj) / 0.1], -1)[b_, m_, n_]
                return b_, m_, n_, ft
            pf = pw.reshape(B, NO * NP, 3); vf = vp.reshape(B, NO * NP, 3)
            own = torch.arange(NO, device=dev).repeat_interleave(NP)                          # owner object of each point
            valid = ex[:, :, None].expand(B, NO, NP).reshape(B, NO * NP)[:, :, None] & (own[None, :, None] != torch.arange(NO, device=dev)[None, None])
            b_, m_, n_, ft = contact(pf, vf, valid); s_, d_ = b_ * NO * NP + m_, b_ * NO + n_
            E["pj"] = (s_, d_, ft); E["jp"] = (d_, s_, ft); self.stats["contacts"] = int(len(s_))
            b_, m_, n_, ft = contact(fw, hv[:, None].expand(B, NF, 3), torch.ones(B, NF, NO, dtype=torch.bool, device=dev))
            s_, d_ = b_ * NF + m_, b_ * NO + n_; E["fj"] = (s_, d_, ft); E["jf"] = (d_, s_, ft)
            # robot <-> object centres, robot <-> gripper points
            rel = ((cmd2[:, None, :, :3] - pos[:, :, None]) / 0.04).flatten(2)
            f = torch.cat([(pos - hp[:, None]) / 0.05, (pos - tg[:, None]) / 0.05, rel], -1)[ex]; rs = bi[:, None].expand(B, NO)[ex]; cs = cidx[ex]
            E["rc"] = (rs, cs, f); E["cr"] = (cs, rs, f)
            fs = torch.arange(B * NF, device=dev); rs = bi.repeat_interleave(NF); f = (fl / 0.05).reshape(B * NF, 3)
            E["fr"] = (fs, rs, f); E["rf"] = (rs, fs, f)
            return {"p": Np, "c": Nc, "f": Nf, "r": Nr}, E

        def forward(self, x, st, cmd2):
            B = len(x); N, E = self.graph(x.float(), st.float(), cmd2.float())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
                H = {k: self.en[k](v) for k, v in N.items()}; e = {k: self.ee[k](E[k][2]) for k in E}
                for r in range(ROUNDS):
                    agg = {k: torch.zeros_like(H[k]) for k in H}
                    for k, (s_, d_, _) in E.items():
                        e[k] = e[k] + self.pe[r][k](torch.cat([e[k], H[SRC[k]][s_], H[DST[k]][d_]], -1))
                        agg[DST[k]] = agg[DST[k]].index_add(0, d_, e[k].to(agg[DST[k]].dtype))
                    H = {k: H[k] + self.pn[r][k](torch.cat([H[k], agg[k]], -1)) for k in H}
                out, oh = self.ho(H["c"]).float().view(B, NO, 12), self.hh(H["r"]).float()
            return out, oh
    return Net()


_V3NET = W3.net                                   # wm_v3's own builder, kept before the patch below


def build():
    if ARCH == "v3":
        return _V3NET()
    if ARCH == "big":
        return _V3NET(d=256, layers=4)
    if ARCH == "pg":
        return pg_net()
    raise ValueError(ARCH)


W3.net = build                                    # wm_v3.train / fit / load / install now build the selected architecture


def probe(steps):
    """speed and memory of one training step at wm_v3's batch (256 play + 128 bundles, 4-step rollouts), on real windows"""
    import time
    import torch
    d = np.load(V.OUT / "trainsub3k.npz"); X, Uc, S_ = d["X"], d["U"], d["S"]; dev = "cuda"
    idx = np.random.default_rng(0).integers(len(X), size=384); t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
    x0, cm, tg, st = t(X[idx, 0]), t(Uc[idx, :8]), t(X[idx, 1:5]), t(S_[idx])
    nt = build().to(dev); m = W3.WMv3(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4)
    print(ARCH, "parameters", sum(p.numel() for p in nt.parameters()), flush=True); torch.cuda.reset_peak_memory_stats()
    for i in range(steps + 3):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.time()
        x = x0.clone(); loss = 0.0
        for u in range(4):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); loss = loss + V.state_err(x, tg[:, u], st[..., 12]).mean() + W3.hand_err(x, tg[:, u]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(ARCH, "s/step", round((time.time() - t0) / steps, 4), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 2),
          "contacts/sample (last step)", round(getattr(nt, "stats", {}).get("contacts", 0) / 384, 1), flush=True)


def train_ck(out, steps, bundles, init, every, min_gain=5.0, seed=1):
    """longer training (arch_race next step, user 2026-11-30 "continue running point graph here with the stop rule"): wm_v3.train's
    loop unchanged (batch, input noise, rollout, loss, AdamW 3e-4 wd 1e-4, clip 1, cosine over `steps`), warm-started from `init`,
    new sampling seed. Every `every` steps: save <out stem>_s<step>.pt and run the falls test (FD.damp, mean predicted tilt of real
    topplers) on trainsub3k (env WM_CK_DATA). Stop rule (fixed 2026-11-30 before running): from the 2nd checkpoint on, stop when the
    tilt gains < min_gain deg over the previous checkpoint; the 1st checkpoint is reported against `init` but cannot stop the run
    (it is taken at a high learning rate after the warm restart). `out` = the last checkpoint written."""
    import shutil
    import time
    import torch
    import wm_fitdiag as FD
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    data = os.environ.get("WM_CK_DATA", str(V.OUT / "trainsub3k.npz"))
    eps = [e for e in V.load_play() if e[0] < V.VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    if os.environ.get("WM_PLAY_MAX"):                                       # smoke test only
        eps = eps[:int(os.environ["WM_PLAY_MAX"])]
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = [to(v) for v in V.bundle_windows(bundles)]
    nt = build().to(dev); nt.load_state_dict(torch.load(init, map_location=dev)); m = W3.WMv3(nt)
    opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); B = V.B_PLAY + V.B_NEW
    print(ARCH, "continue from", init, "steps", steps, "checkpoint every", every, "play windows", len(P0[0]), "bundle windows", len(N0[0]), flush=True)
    t_init = FD.damp(init, data)["mean_pred_tilt_deg"]; print("CK 0 tilt", t_init, "(init)", flush=True)
    prev, k, last = None, 0, None
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=V.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=V.B_NEW), device=dev)
        x, cm, tg, st = (torch.cat([p[b0], n[b1]]) for p, n in zip(P0, N0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(V.U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
        loss = lo + lh
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss.detach()), 4), "objects", round(float(lo.detach()), 4), "hand", round(float(lh.detach()), 4),
                  "wall_s", round(time.time() - t0), flush=True)
        if (it + 1) % every == 0 or it == steps - 1:
            k += 1; last = str(Path(out).with_name(f"{Path(out).stem}_s{it + 1}.pt")); torch.save(nt.state_dict(), last)
            if dev == "cuda":
                torch.cuda.empty_cache()
            t = FD.damp(last, data)["mean_pred_tilt_deg"]; ref = t_init if prev is None else prev
            print("CK", k, "step", it + 1, "tilt", t, "gain", round(t - ref, 1), "vs", "init" if prev is None else "previous", "wall_s", round(time.time() - t0), flush=True)
            if prev is not None and t - prev < min_gain and it < steps - 1:
                print("STOP rule: gain", round(t - prev, 1), "<", min_gain, "deg at checkpoint", k, flush=True); break
            prev = t
    shutil.copy(last, out); print("saved", out, "=", last, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "train":
        W3.train(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif c == "train_ck":                                   # train_ck <out> <steps> <bundles> <init> <every>
        train_ck(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]))
    elif c == "fit":
        import json
        res = {Path(p).stem: W3.fit(sys.argv[2], p) for p in sys.argv[3:]}
        Path(V.OUT / f"fit_{Path(sys.argv[2]).stem}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)
    elif c == "damp":
        import json
        import wm_fitdiag as FD
        for p in sys.argv[3:]:
            print(ARCH, Path(sys.argv[2]).name, Path(p).name, json.dumps(FD.damp(sys.argv[2], p)), flush=True)
    elif c == "probe":
        probe(int(sys.argv[2]))
