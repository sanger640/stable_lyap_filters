"""World model v3: the world model predicts the HAND too, and imagination runs with NO physics stepping (pnp_protocol state_filter_v2
wm_gso.hand_in_wm; user 2026-11-29: "why does the hand motion come from sim ... it should be from wm too", approved the full fix).

What changed vs eval/wm_v2.py (imported, unchanged), one change: the hand.
  v2: objects predicted; the hand's next state came from the data (training) or from a MuJoCo copy of the scene stepping the arm,
      including hand-object contact (imagination). So imagination still used the simulator for the robot and its contacts.
  v3: same network and inputs, plus a hand head on the robot token: change of hand position, orientation (axis-angle), new linear
      velocity, change of finger opening. Training rolls out fully on its own predictions (hand included, 4 steps = 0.8 s); the
      loss adds the hand error. Inside C10g each imagined copy is a MuJoCo model used only as a CONTAINER: commands update the
      controller state (target, gripper) as on the robot; every 2 commands the world model predicts objects + hand from its own
      previous state; objects are written as poses / velocities, the hand by inverse kinematics of the arm (the robot's own
      kinematic model, no dynamics) and the finger joints; positions come from mj_kinematics only (no collision detection, no
      mj_step). The world model's next input is its own predicted state (state2 is answered from it), not a re-read of MuJoCo.
      Between the two commands of a step the container shows the state at the step start (0.1 s stale; the policy re-plans
      every 8 commands).
Still privileged (stated, not hidden): the start state at each decision is the true state (privileged state, the state-first stage);
the per-object descriptors come from the MuJoCo model; the failure rule reads the predicted poses.
  train <out.pt> <steps> <bundles.npz>     as wm_v2 train (256 play + 128 bundle windows, 4-step rollouts, AdamW, cosine), hand predicted
  fit <model.pt> <bundles.npz> [...]       10-step rollouts, fully on its own predictions: object metrics as wm_v2 fit + hand drift
  ikcheck <config> <seed>                  container check: write TRUE states through the same path, compare what the policy / critic read
  install()                                C10g with v3 imagination (env WMI3_MODEL)
usage: PNP_NOBJ=8 python3 eval/wm_v3.py train|fit|ikcheck ..."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_v2 as V  # noqa: E402
import wm_gso as G  # noqa: E402

NO, D1, D2 = V.NO, V.D1, V.D2
MODEL = Path(os.environ.get("WMI3_MODEL", V.OUT / "wm_v3.pt"))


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
            self.hh = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 10))          # NEW: hand head
            self.register_buffer("C", torch.tensor([0.56, 0.0, 0.4]))

        def forward(self, x, st, cmd2):
            """x (B, D2), st (B, NO, NS), cmd2 (B, 2, 4) -> per-object out (B, NO, 12), hand out (B, 10); inputs exactly as wm_v2"""
            B = len(x); o = x[:, :NO * 13].view(B, NO, 13); tg = x[:, NO * 13:NO * 13 + 3]; grip = x[:, NO * 13 + 3:NO * 13 + 4]
            hp, hq, hv, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 7:D1 + 10], x[:, D1 + 10:D1 + 11]; C = self.C
            stn = torch.cat([st[..., 0:9] / 0.02, st[..., 9:10] / 0.05, st[..., 10:11] / 0.02, st[..., 11:13]], -1)
            rel = ((cmd2[:, None, :, :3] - o[:, :, None, :3]) / 0.04).flatten(2)
            tok = torch.cat([(o[..., :3] - hp[:, None]) / 0.05, (o[..., :3] - tg[:, None]) / 0.05, (o[..., :3] - C) / 0.2, V.rot6(o[..., 3:7]),
                             o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, stn, rel], -1)
            rob = torch.cat([(tg - C) / 0.2, (hp - C) / 0.2, V.rot6(hq), hv / 0.1, fg / 0.04, grip, ((cmd2[..., :3] - tg[:, None]) / 0.04).flatten(1),
                             ((cmd2[..., :3] - hp[:, None]) / 0.04).flatten(1), cmd2[..., 3]], -1)
            h = torch.cat([self.er(rob)[:, None], self.eo(tok)], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 12] < 0.5], 1)
            z = self.tr(h, src_key_padding_mask=pad)
            return self.ho(z[:, 1:]), self.hh(z[:, 0])
    return Net()


class WMv3:
    def __init__(self, net):
        self.net = net

    def step(self, x, st, cmd2):
        """-> next full state: objects AND hand predicted; target / gripper command from cmd2"""
        import torch
        import pnp_sjf as J
        out, oh = self.net(x, st, cmd2); B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        pos = o[..., :3] + out[..., 0:3] * 0.01; q = J.quat_mul(J.aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7]); q = q / q.norm(dim=-1, keepdim=True)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0; ex = st[..., 12:13]
        o2 = torch.cat([pos, q, lv, av], -1) * ex + o * (1 - ex)
        hp, hq, fg = x[:, D1:D1 + 3], x[:, D1 + 3:D1 + 7], x[:, D1 + 10:D1 + 11]
        hp2 = hp + oh[:, 0:3] * 0.01; hq2 = J.quat_mul(J.aa_to_quat(oh[:, 3:6] * 0.1), hq); hq2 = hq2 / hq2.norm(dim=-1, keepdim=True)
        hq2 = torch.where(hq2[:, :1] < 0, -hq2, hq2)                                          # w >= 0, as state2
        hv2 = oh[:, 6:9] * 0.1; fg2 = (fg + oh[:, 9:10] * 0.01).clamp(0.0, 0.085)
        return torch.cat([o2.flatten(1), cmd2[:, -1, :3], cmd2[:, -1, 3:4], hp2, hq2, hv2, fg2], 1)


def hand_err(a, b):
    import pnp_sjf as J
    pa, pb = a[:, D1:D1 + 3], b[:, D1:D1 + 3]
    return ((pa - pb) / 0.002).pow(2).sum(-1) + (J.rot6(a[:, D1 + 3:D1 + 7]) - J.rot6(b[:, D1 + 3:D1 + 7])).pow(2).sum(-1) * 10 + \
        ((a[:, D1 + 7:D1 + 10] - b[:, D1 + 7:D1 + 10]) / 0.02).pow(2).sum(-1) * 0.1 + ((a[:, D1 + 10] - b[:, D1 + 10]) / 0.002).pow(2)


def train(out, steps, bundles):
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    eps = [e for e in V.load_play() if e[0] < V.VAL_FROM]; to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    if os.environ.get("WM_PLAY_MAX"):                                       # smoke test only
        eps = eps[:int(os.environ["WM_PLAY_MAX"])]
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = [to(v) for v in V.bundle_windows(bundles)]
    nt = net().to(dev); m = WMv3(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); B = V.B_PLAY + V.B_NEW
    print("v3 (hand predicted): play windows", len(P0[0]), "bundle windows", len(N0[0]), "from", bundles, "batch", V.B_PLAY, "+", V.B_NEW, flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=V.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=V.B_NEW), device=dev)
        x, cm, tg, st = (torch.cat([p[b0], n[b1]]) for p, n in zip(P0, N0)); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(V.U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5               # fully on its own predictions (hand included)
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + hand_err(x, tg[:, u]).mean() * w
        loss = lo + lh
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(float(lo), 4), "hand", round(float(lh), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def load(path=MODEL, dev="cpu"):
    import torch
    nt = net().to(dev); nt.load_state_dict(torch.load(path, map_location=dev)); nt.eval()
    for q in nt.parameters():
        q.requires_grad_(False)
    return WMv3(nt)


def fit(path, data):
    """10-step rollouts fully on its own predictions: object metrics as wm_v2.fit; hand position error at 1 s / 2 s and finger error,
    split by whether an object is within 6 cm of the hand at the start (near) or not (free)"""
    import torch
    import pnp_task as P
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); bid = d["bundle"] * 100 + d["worker"]
    dev = os.environ.get("WM_DEV", "cuda"); wm = load(path, dev); n = len(X); pf = np.zeros(n, bool); score = np.zeros(n)
    e5 = np.zeros(n); e10 = np.zeros(n); ef = np.zeros(n); eq = np.zeros(n)
    for i0 in range(0, n, 2048):
        sl = slice(i0, min(n, i0 + 2048)); x = torch.as_tensor(X[sl, 0], device=dev); st = torch.as_tensor(S[sl], device=dev)
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2], device=dev))
                if t == 4:
                    e5[sl] = np.linalg.norm(x[:, D1:D1 + 3].cpu().numpy() - X[sl, 5, D1:D1 + 3], axis=1)
        xn = x.cpu().numpy(); e10[sl] = np.linalg.norm(xn[:, D1:D1 + 3] - X[sl, -1, D1:D1 + 3], axis=1); ef[sl] = np.abs(xn[:, D1 + 10] - X[sl, -1, D1 + 10])
        eq[sl] = np.degrees(2 * np.arccos(np.clip(np.abs((xn[:, D1 + 3:D1 + 7] * X[sl, -1, D1 + 3:D1 + 7]).sum(1)), 0, 1)))
        o0 = X[sl, 0, :NO * 13].reshape(-1, NO, 13); o1 = xn[:, :NO * 13].reshape(-1, NO, 13); ex = S[sl, :, 12] > 0.5
        t0, t1 = V._tilt(o0), V._tilt(o1); new = (((t1 >= P.TOPPLE_DEG) & (t0 < P.TOPPLE_DEG)) | ((o1[..., 2] < P.TABLE_Z - 0.02) & (o0[..., 2] >= P.TABLE_Z - 0.02))) & ex
        pf[sl] = new.any(1); score[sl] = np.where(ex, t1 - t0 + 200 * (o0[..., 2] - o1[..., 2]).clip(0), -1e9).max(1)
    o0 = X[:, 0, :NO * 13].reshape(n, NO, 13); near = ((np.linalg.norm(o0[..., :3] - X[:, 0, None, D1:D1 + 3], axis=-1) < 0.06) & (S[..., 12] > 0.5)).any(1)
    mm = lambda v, m_: round(float(np.median(v[m_])) * 1000, 2) if m_.any() else None
    res = {"windows": int(n), "true_fail_share": round(float(f.mean()), 4), "agreement": round(float((pf == f).mean()), 4),
           "recall_failures": round(float(pf[f].mean()), 4), "false_safe_of_predicted_safe": round(float(f[~pf].mean()), 4),
           "false_alarm_of_predicted_fail": round(float((~f[pf]).mean()), 4) if pf.any() else None,
           "hand_pos_err_mm_median": {"1s_free": mm(e5, ~near), "1s_near": mm(e5, near), "2s_free": mm(e10, ~near), "2s_near": mm(e10, near)},
           "hand_pos_err_mm_p90_2s": round(float(np.percentile(e10, 90)) * 1000, 2), "hand_rot_err_deg_median_2s": round(float(np.median(eq)), 2),
           "finger_err_mm_median_2s": round(float(np.median(ef)) * 1000, 2), "near_share": round(float(near.mean()), 3)}
    mx = d["mixed"].astype(bool); pairs = ok = exact = nb = 0
    for b in np.unique(bid[mx]):
        ii = np.flatnonzero((bid == b) & mx); ff, ss = f[ii], score[ii]; nb += 1; exact += int((pf[ii] == ff).all())
        for i in np.flatnonzero(ff):
            for j in np.flatnonzero(~ff):
                pairs += 1; ok += int(ss[i] > ss[j]) + 0.5 * int(ss[i] == ss[j])
    res.update(mixed_bundles=nb, mixed_exact=round(exact / max(nb, 1), 4), mixed_rank_auc=round(ok / max(pairs, 1), 4))
    return res


# ------------------------------------------------------------------------------------------------ container (no physics)
ARM = 7


def write_state(s, y):
    """write a full state v2 vector y into the MuJoCo container s: object poses / velocities, the hand by damped least-squares IK
    on the 7 arm joints (kinematics only), finger joints; then mj_kinematics + mj_comPos (no collision detection, no dynamics)"""
    import pnp_task as P
    m, d, mj = s.model, s.data, s.mj
    o = y[:NO * 13].reshape(NO, 13)
    for n, b in enumerate(s.bodies[:NO]):
        a = P.adr(s, b); dof = m.jnt_dofadr[m.body_jntadr[b]]
        d.qpos[a:a + 3] = o[n, :3]; d.qpos[a + 3:a + 7] = o[n, 3:7] / np.linalg.norm(o[n, 3:7]); d.qvel[dof:dof + 6] = o[n, 7:13]
    hp, hq, fg = y[D1:D1 + 3].astype(float), y[D1 + 3:D1 + 7].astype(float), float(y[D1 + 10])
    d.qpos[7] = d.qpos[8] = fg / 2; d.qvel[:9] = 0.0
    R = np.zeros(9); mj.mju_quat2Mat(R, hq); R = R.reshape(3, 3); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); err = 1.0
    for _ in range(30):
        mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
        ep = hp - d.site_xpos[s.site]; E = R @ d.site_xmat[s.site].reshape(3, 3).T
        er = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]); err = float(np.linalg.norm(ep))
        if err < 2e-5 and np.linalg.norm(er) < 1e-4:
            break
        mj.mj_jacSite(m, d, jp, jr, s.site); Jm = np.r_[jp[:, :ARM], jr[:, :ARM]]; e = np.r_[ep, er]
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + 1e-6 * np.eye(6), e); d.qpos[:ARM] += dq
        lo, hi = m.jnt_range[:ARM, 0], m.jnt_range[:ARM, 1]; lim = m.jnt_limited[:ARM].astype(bool); d.qpos[:ARM][lim] = np.clip(d.qpos[:ARM][lim], lo[lim], hi[lim])
    mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
    s._wm_ik_err = err
    return err


def container(s, wm, stat=None):
    """turn a MuJoCo scene copy into a world-model-only container (see module doc)"""
    import torch
    if getattr(s, "_wm3", False):
        return s
    s._wm_buf = None; s._wm_x = None; s._wm_st = torch.as_tensor(G.static2(s)[None]); dt = s.steps_per_action * s.model.opt.timestep

    def ex(action, trace=None, _s=s):
        a = np.asarray(action, np.float32)
        _s.target = a[:3].astype(float)                                       # the controller state the command sets (as DirectJengaSim.execute)
        if a[3] > 0.9:
            _s.gripper = 0.0
        elif a[3] < -0.9:
            _s.gripper = 110.0
        _s.data.time += dt
        if _s._wm_buf is None:
            _s._wm_buf = (G.state2(_s), [a[:4].copy()])
        else:
            x0, us = _s._wm_buf; us.append(a[:4].copy()); _s._wm_buf = None; t0 = time.time()
            with torch.no_grad():
                y = wm.step(torch.as_tensor(x0[None]), _s._wm_st, torch.as_tensor(np.stack(us)[None])).numpy()[0]
            write_state(_s, y); _s._wm_x = y
            if stat is not None:
                stat["pairs"] += 1; stat["wm_ms"] += 1000 * (time.time() - t0); stat["ik_max_mm"] = max(stat["ik_max_mm"], 1000 * _s._wm_ik_err)
        return _s.max_tilt()
    s.execute = ex; s._wm3 = True
    return s


def _state2_patch():
    """state2 of a container = the world model's own last predicted state (exact, no re-read of the IK'd arm)"""
    if getattr(G, "_v3_patched", False):
        return
    f0 = G.state2

    def state2(sim):
        y = getattr(sim, "_wm_x", None)
        return y.copy() if y is not None else f0(sim)
    G.state2 = state2; G._v3_patched = True


def ikcheck(config, seed, n=40):
    """container check: run the real simulator for n commands of the expert; write each TRUE state2 through write_state into a second
    copy; compare what the policy (site position), the critic (state v1) and the failure rule (tilts) read"""
    import pnp_task as P
    import pnp_sdata as SD
    a, b = P.PnpSim(config), P.PnpSim(config); a.reset(int(seed)); b.reset(int(seed)); ex = P.Expert(a, int(seed)); errs = []; k = 0
    while k < n:
        for u in ex.plan(a)[:8]:
            a.execute(u); k += 1
            b.target, b.gripper = a.target.copy(), a.gripper
            e = write_state(b, G.state2(a))
            errs.append((1000 * np.linalg.norm(a.data.site_xpos[a.site] - b.data.site_xpos[b.site]), float(np.abs(SD.state(a) - SD.state(b)).max()),
                         float(np.abs(P.tilts(a) - P.tilts(b)).max()), 1000 * e))
    E = np.array(errs)
    r = {"commands": len(E), "site_err_mm_max": round(float(E[:, 0].max()), 4), "state_v1_maxabs": round(float(E[:, 1].max()), 6),
         "tilt_err_deg_max": round(float(E[:, 2].max()), 4), "ik_err_mm_max": round(float(E[:, 3].max()), 4)}
    print(json.dumps(r), flush=True)
    return r


def install():
    """C10g with v3 imagination: every imagined copy (open-loop first look and the 8 closed-loop copies) is a world-model-only container"""
    import torch
    import pnp_rss as R
    P, I = R.P, R.I
    torch.set_num_threads(1); wm = load(MODEL, "cpu"); STAT = {"pairs": 0, "wm_ms": 0.0, "ik_max_mm": 0.0}; _state2_patch()
    _restore = P.restore

    def restore(sim, snap):
        _restore(sim, snap)
        if getattr(sim, "_wm3", False):
            sim._wm_buf = None; sim._wm_x = None                                  # a restore = the true state at the decision
    P.restore = restore

    class FilterWM3(R.FilterDev):
        def _scratch(self, config):
            return container(super()._scratch(config), wm, STAT)

        def imagine_cl(self, a):
            pool = self.__dict__.setdefault("_cl_sims", {}); cfg = self.cur_sim.config
            if cfg not in pool:
                ss = []
                for _ in range(I.COPIES):
                    q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); ss.append(container(q, wm, STAT))
                pool[cfg] = ss
            return super().imagine_cl(a)

        def step(self, x, config, a):
            p0, w0 = STAT["pairs"], STAT["wm_ms"]
            out, info = super().step(x, config, a)
            return out, dict(info, wm_pairs=STAT["pairs"] - p0, wm_ms=round(STAT["wm_ms"] - w0, 1), ik_max_mm=round(STAT["ik_max_mm"], 3))
    R.J.Filter = FilterWM3
    return R


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]), a[3])
    elif a[0] == "fit":
        r = {Path(p).stem: fit(a[1], p) for p in a[2:]}; print(json.dumps(r), flush=True)
        (V.OUT / f"fit_{Path(a[1]).stem}.json").write_text(json.dumps(r, indent=1))
    elif a[0] == "ikcheck":
        ikcheck(a[1], a[2])
