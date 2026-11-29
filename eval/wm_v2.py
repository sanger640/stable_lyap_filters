"""World model v2 (pnp_protocol state_filter_v2 wm_gso): state v2 (state v1 + actual hand position, orientation, velocity, finger
opening; eval/wm_gso.py state2) and per-object physical descriptors from the MuJoCo model (wm_gso.static2) instead of the per-layout
table, so it runs on any scene (GSO meshes, the task layouts). One step = 2 commands (0.2 s), objects only: the robot part of the next
state comes from the simulator (inside imagination) or from the data (training), as before.
  train <out.pt> <steps> <bundles.npz>   batch 256 play v2 (c000-c009, seeds < 110180) + 128 bundle windows, 4-step rollouts
  fit <model.pt> <bundles.npz> [...]     10-step rollouts on bundle windows: new-failure agreement per window, ranking within mixed bundles
  install()                              C10g with v2 imagination (wm_imag.install's scheme; env WMI2_MODEL)
usage: PNP_NOBJ=8 python3 eval/wm_v2.py train|fit ..."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import wm_gso as G  # noqa: E402

OUT = G.OUT
NO = int(os.environ.get("PNP_NOBJ", 4)); D1 = NO * 13 + 4; D2 = D1 + G.NH
MODEL = Path(os.environ.get("WMI2_MODEL", OUT / "wm_v2.pt"))
U, B_PLAY, B_NEW, VAL_FROM = 4, 256, 128, 110180


def rot6(q):
    import torch
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], -1)
    c1 = torch.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], -1)
    return torch.cat([c0, c1], -1)


def net(d=128, layers=4):
    import torch
    from torch import nn
    TOK, ROB = 40, 31

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.eo = nn.Sequential(nn.Linear(TOK, d), nn.ReLU(), nn.Linear(d, d)); self.er = nn.Sequential(nn.Linear(ROB, d), nn.ReLU(), nn.Linear(d, d))
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers)
            self.ho = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 12))
            self.register_buffer("C", torch.tensor([0.56, 0.0, 0.4]))

        def forward(self, x, st, cmd2):
            """x (B, D2), st (B, NO, NS), cmd2 (B, 2, 4) -> per-object out (B, NO, 12)"""
            B = len(x); o = x[:, :NO * 13].view(B, NO, 13); tg = x[:, NO * 13:NO * 13 + 3]; grip = x[:, NO * 13 + 3:NO * 13 + 4]
            hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]; C = self.C
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).flatten(2)
            tok = torch.cat([(o[..., :3] - hp[:, None]) / 0.05, (o[..., :3] - tg[:, None]) / 0.05, (o[..., :3] - C) / 0.2, rot6(o[..., 3:7]),
                             o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, stn, rel], -1)
            rob = torch.cat([(tg - C) / 0.2, (hp - C) / 0.2, rot6(hq), hv / 0.1, fg / 0.04, grip, ((cmd2[..., :3] - tg[:, None]) / 0.04).flatten(1),
                             ((cmd2[..., :3] - hp[:, None]) / 0.04).flatten(1), cmd2[..., 3]], -1)
            h = torch.cat([self.er(rob)[:, None], self.eo(tok)], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 12] < 0.5], 1)
            return self.ho(self.tr(h, src_key_padding_mask=pad)[:, 1:])
    return Net()


class WMv2:
    def __init__(self, net):
        self.net = net

    def step(self, x, st, cmd2):
        """-> next state; objects predicted, target / gripper command from cmd2, the hand part copied (overwritten by the caller)"""
        import torch
        import pnp_sjf as J
        out = self.net(x, st, cmd2); B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        pos = o[..., :3] + out[..., 0:3] * 0.01; q = J.quat_mul(J.aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7]); q = q / q.norm(dim=-1, keepdim=True)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0; ex = st[..., 12:13]
        o2 = torch.cat([pos, q, lv, av], -1) * ex + o * (1 - ex)
        return torch.cat([o2.flatten(1), cmd2[:, -1, :3], cmd2[:, -1, 3:4], x[:, D1:]], 1)


def state_err(a, b, ex):
    import pnp_sjf as J
    Bn = len(a); oa, ob = a[:, :NO * 13].view(Bn, NO, 13), b[:, :NO * 13].view(Bn, NO, 13)
    e = ((oa[..., :3] - ob[..., :3]) / 0.002).pow(2).sum(-1) + (J.rot6(oa[..., 3:7]) - J.rot6(ob[..., 3:7])).pow(2).sum(-1) * 10 + \
        ((oa[..., 7:10] - ob[..., 7:10]) / 0.02).pow(2).sum(-1) * 0.1 + ((oa[..., 10:13] - ob[..., 10:13]) / 0.5).pow(2).sum(-1) * 0.1
    return (e * ex).sum(1) / ex.sum(1)


def load_play():
    """play v2 episodes: (seed, static (NO, NS), per-command states (n+1, D2), commands (n, 4))"""
    eps = []
    for f in sorted(G.PLAY.glob("c*.npz")):
        d = np.load(f); st = d["ep_start"]
        for e in range(len(st) - 1):
            eps.append((int(d["seed"][e]), d["static"], d["s"][st[e] + e:st[e + 1] + e + 1], d["a"][st[e]:st[e + 1]]))
    return eps


def play_windows(eps):
    """4-step windows at every even start: x0 (n, D2), cmds (n, 8, 4), targets (n, 4, D2), static (n, NO, NS)"""
    x0, cm, tg, st = [], [], [], []
    for _, s_, s, a in eps:
        for c in range(0, len(a) - 2 * U + 1, 2):
            x0.append(s[c]); cm.append(a[c:c + 2 * U]); tg.append(s[c + 2:c + 2 * U + 1:2]); st.append(s_)
    return np.stack(x0), np.stack(cm), np.stack(tg), np.stack(st)


def bundle_windows(path):
    """4-step windows inside each 10-step bundle window (starts 0..6 steps)"""
    d = np.load(path); X, Uc, S = d["X"], d["U"], d["S"]; x0, cm, tg, st = [], [], [], []
    for t in range(X.shape[1] - U):
        x0.append(X[:, t]); cm.append(Uc[:, 2 * t:2 * t + 2 * U]); tg.append(X[:, t + 1:t + 1 + U]); st.append(S)
    return np.concatenate(x0), np.concatenate(cm), np.concatenate(tg), np.concatenate(st)


def train(out, steps, bundles):
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
    eps = [e for e in load_play() if e[0] < VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    P0 = [to(v) for v in play_windows(eps)]; N0 = [to(v) for v in bundle_windows(bundles)]
    nt = net().to(dev); m = WMv2(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); B = B_PLAY + B_NEW
    print("play windows", len(P0[0]), "bundle windows", len(N0[0]), "from", bundles, "batch", B_PLAY, "+", B_NEW, flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=B_NEW), device=dev)
        x, cm, tg, st = (torch.cat([p[b0], n[b1]]) for p, n in zip(P0, N0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0
        for u in range(U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); loss = loss + state_err(x, tg[:, u], ex).mean() * (1.0 if u == 0 else 0.5)
            x = torch.cat([x[:, :D1], tg[:, u, D1:]], 1)                  # the robot's actual hand from the data (the simulator, in imagination)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def load(path=MODEL, dev="cpu"):
    import torch
    nt = net().to(dev); nt.load_state_dict(torch.load(path, map_location=dev)); nt.eval()
    for q in nt.parameters():
        q.requires_grad_(False)
    return WMv2(nt)


def _tilt(o):
    qx, qy = o[..., 4], o[..., 5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1)))


def fit(path, data):
    """10-step rollouts (true hand each step) on bundle windows -> per-window new-failure agreement + within mixed bundles"""
    import torch
    import pnp_task as P
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); bid = d["bundle"] * 100 + d["worker"]
    wm = load(path, "cuda"); n = len(X); pf = np.zeros(n, bool); score = np.zeros(n)
    for i0 in range(0, n, 2048):
        sl = slice(i0, min(n, i0 + 2048)); x = torch.as_tensor(X[sl, 0], device="cuda"); st = torch.as_tensor(S[sl], device="cuda")
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2], device="cuda")); x = torch.cat([x[:, :D1], torch.as_tensor(X[sl, t + 1, D1:], device="cuda")], 1)
        o0 = X[sl, 0, :NO * 13].reshape(-1, NO, 13); o1 = x[:, :NO * 13].cpu().numpy().reshape(-1, NO, 13); ex = S[sl, :, 12] > 0.5
        t0, t1 = _tilt(o0), _tilt(o1); new = (((t1 >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02))) & ex
        pf[sl] = new.any(1); score[sl] = np.where(ex, t1 - t0 + 200 * (o0[..., 2] - o1[..., 2]).clip(0), -1e9).max(1)
    res = {"windows": int(n), "true_fail_share": round(float(f.mean()), 4), "agreement": round(float((pf == f).mean()), 4),
           "recall_failures": round(float(pf[f].mean()), 4), "false_safe_of_predicted_safe": round(float(f[~pf].mean()), 4),
           "false_alarm_of_predicted_fail": round(float((~f[pf]).mean()), 4) if pf.any() else None}
    mx = d["mixed"].astype(bool); pairs = ok = exact = nb = 0
    for b in np.unique(bid[mx]):
        ii = np.flatnonzero((bid == b) & mx); ff, ss = f[ii], score[ii]; nb += 1; exact += int((pf[ii] == ff).all())
        for i in np.flatnonzero(ff):
            for j in np.flatnonzero(~ff):
                pairs += 1; ok += int(ss[i] > ss[j]) + 0.5 * int(ss[i] == ss[j])
    res.update(mixed_bundles=nb, mixed_exact=round(exact / max(nb, 1), 4), mixed_rank_auc=round(ok / max(pairs, 1), 4))
    return res


# ------------------------------------------------------------------------------------------------ inside C10g
def install():
    """wm_imag.install with world model v2: per scratch simulator the descriptors once, state v2 each 2-command pair"""
    import torch
    import pnp_rss as R
    P, I = R.P, R.I
    torch.set_num_threads(1); wm = load(MODEL, "cpu"); STAT = {"pairs": 0, "wm_ms": 0.0}

    def wrap(s):
        if getattr(s, "_wm", False):
            return s
        ex0 = type(s).execute; s._wm_buf = None; s._wm_st = torch.as_tensor(G.static2(s)[None])

        def ex(u, _s=s):
            if _s._wm_buf is None:
                _s._wm_buf = (G.state2(_s), [np.asarray(u, np.float32)[:4].copy()]); return ex0(_s, u)
            x0, us = _s._wm_buf; us.append(np.asarray(u, np.float32)[:4].copy()); r = ex0(_s, u); _s._wm_buf = None; t0 = time.time()
            with torch.no_grad():
                y = wm.step(torch.as_tensor(x0[None]), _s._wm_st, torch.as_tensor(np.stack(us)[None])).numpy()[0]
            o = y[:NO * 13].reshape(NO, 13); m, d = _s.model, _s.data
            for n, b in enumerate(_s.bodies[:NO]):
                a = P.adr(_s, b); dof = m.jnt_dofadr[m.body_jntadr[b]]
                d.qpos[a:a + 3] = o[n, :3]; d.qpos[a + 3:a + 7] = o[n, 3:7] / np.linalg.norm(o[n, 3:7]); d.qvel[dof:dof + 6] = o[n, 7:13]
            _s.mj.mj_forward(m, d); STAT["pairs"] += 1; STAT["wm_ms"] += 1000 * (time.time() - t0)
            return r
        s.execute = ex; s._wm = True
        return s

    _restore = P.restore

    def restore(sim, snap):
        _restore(sim, snap)
        if getattr(sim, "_wm", False):
            sim._wm_buf = None
    P.restore = restore

    class FilterWM(R.FilterDev):
        def _scratch(self, config):
            return wrap(super()._scratch(config))

        def imagine_cl(self, a):
            pool = self.__dict__.setdefault("_cl_sims", {}); cfg = self.cur_sim.config
            if cfg not in pool:
                ss = []
                for _ in range(I.COPIES):
                    q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); ss.append(wrap(q))
                pool[cfg] = ss
            return super().imagine_cl(a)

        def step(self, x, config, a):
            p0, w0 = STAT["pairs"], STAT["wm_ms"]
            out, info = super().step(x, config, a)
            return out, dict(info, wm_pairs=STAT["pairs"] - p0, wm_ms=round(STAT["wm_ms"] - w0, 1))
    R.J.Filter = FilterWM
    return R


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3])
    elif a[0] == "fit":
        r = {Path(p).stem: fit(a[1], p) for p in a[2:]}; print(json.dumps(r), flush=True)
        (OUT / f"fit_{Path(a[1]).stem}.json").write_text(json.dumps(r, indent=1))
