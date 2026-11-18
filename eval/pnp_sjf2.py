"""State-first filter, version 2 (user 2026-11-14): (1) the check is the learned critic at the POLICY'S move, Q(s, a_policy) (HJ
reachability's state-action safety: by the Bellman equation = min(margin of the move, V(next))), instead of V(next) = Q(next, actor);
(2) object-relative waypoints (Bapst et al. 2019): every object token also gets the move's waypoints relative to that object.
Everything else as eval/pnp_sjf.py (object-centric transformer world model, token margin, SAC as stage_sac, 8 noisy futures = perceived
state x execution snippets, gradient edit, unbounded, no fallback, gamma 0.1).
  check   Q_min = min over the 8 noisy perceived states of min(Q1, Q2)(s_i, d_policy)  >  (1 - gamma) V(s),  V(s) = Q(s, actor(s));
          d_policy = the policy's move in the actor's parametrisation (steps / 1 cm, clipped to [-1, 1]); option a: the next 2 commands,
          option b: the remaining commands of the chunk padded with holds to 8; edit = Adam on the move's xyz (10 steps), first passing
usage: PNP_VARY=1 JF_LABEL=a|b python3 eval/pnp_sjf2.py <wm | wgate | margin | sac | gates | run tag seed0 n [w] | compare p f name>"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_sjf as J  # noqa: E402

TAG = J.TAG.replace("sjf", "sjf2") + ("_switch" if os.environ.get("JF_MODE") == "switch" else "") + ("_c8" if os.environ.get("JF_CHECK") == "chunk" else "") + ("_q0" if os.environ.get("JF_THR") == "zero" else "") + {"minnorm": "_mn", "minnorm_ls": "_mnls"}.get(os.environ.get("JF_EDIT"), "") + ("h" if os.environ.get("JF_MN_GAP") == "hard" else "") + (("_tr" + ("s" if os.environ.get("JF_TR_CHECK", "sim") == "sim" else "")) if os.environ.get("JF_EDIT") == "tr" else "") + ("_sl" if "JF_SKIP_LOST" in os.environ else ""); J.TAG = TAG; J.RES = J.BASE / TAG; J.RES.mkdir(parents=True, exist_ok=True); J.W.RES = J.RES
J.WMF = J.SDIR / "wm_state_or.pt"; _T0 = TAG.replace("_switch", "").replace("_c8", "").replace("_q0", "").replace("_mnlsh", "").replace("_mnh", "").replace("_mnls", "").replace("_mn", "").replace("_trs", "").replace("_tr", "").replace("_sl", ""); J.MARGIN = J.SDIR / f"margin_sjf2{J.LABEL}.pt"; J.SACF = J.SDIR / f"value_{_T0}.pt"   # the switch baseline reuses the trained models
NO = J.NO
_orig_toknet = J.toknet


def toknet(act_dim, out_obj=0, out_robot=0, d=128, layers=4, lm=None):
    """J.toknet + object-relative waypoints: when the caller passes cmds, each object token gets (cmd xyz - object xyz) / 4 cm for every
    waypoint (lm waypoints, zero when no move is given)"""
    import torch
    from torch import nn
    lm = lm or (2 if act_dim == 8 else J.LM)
    base = _orig_toknet(act_dim, out_obj, out_robot, d, layers)
    base.eo = nn.Sequential(nn.Linear(26 + 3 * lm, d), nn.ReLU(), nn.Linear(d, d)); base.lm = lm
    orig_fwd = base.forward

    def forward(x, cfg, act=None, cmds=None):
        B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        if cmds is None and act is not None:        # the move from the action features: critic (act = d), margin (features + shift / D_SCALE)
            hand = x[:, NO * 13:NO * 13 + 3]; L = J.LM
            if act_dim == J.DD:
                cmds = J.move_from_d(x, act)
            elif act_dim == 4 * L + 3:
                cmds = torch.cat([hand[:, None] + act[:, :3 * L].view(-1, L, 3) * 0.04 + act[:, -3:][:, None] * J.D_SCALE, act[:, 3 * L:4 * L].view(-1, L, 1)], 2)
        rel = torch.zeros(B, NO, 3 * lm, device=x.device) if cmds is None else ((cmds[:, None, :lm, :3] - o[:, :, None, :3]) / 0.04).flatten(2)
        base._rel = rel
        return orig_fwd(x, cfg, act)
    eo_lin = base.eo

    class EO(nn.Module):                            # appends the relative waypoints to the object features inside the token embedding
        def __init__(s):
            super().__init__(); s.f = eo_lin

        def forward(s, tok):
            return s.f(torch.cat([tok, base._rel], -1))
    base.eo = EO(); base.forward = forward
    return base


J.toknet = toknet


class WM2(J.WM):
    def step(self, x, cfg, cmd2):
        import torch
        out, _ = self.net(x, cfg, J.act_feats(x, cmd2), cmds=cmd2); B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        pos = o[..., :3] + out[..., 0:3] * 0.01; q = J.quat_mul(J.aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7]); q = q / q.norm(dim=-1, keepdim=True)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0; ex = self.net.st[cfg][..., 5:6]
        o2 = torch.cat([pos, q, lv, av], -1) * ex + o * (1 - ex)
        return torch.cat([o2.flatten(1), cmd2[:, -1, :3], cmd2[:, -1, 3:4]], 1)


J.WM = WM2


def load_margin(dev="cuda"):
    import torch
    net = toknet(4 * J.LM + 3, out_robot=1).to(dev); net.load_state_dict(torch.load(J.MARGIN, map_location=dev)); net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return lambda x, cfg, mv, d: torch.tanh(net(x, cfg, torch.cat([J.act_feats(x, mv), d / J.D_SCALE], 1), cmds=mv)[1][:, 0])


J.load_margin = load_margin
def q_of(Qn, x, cfg, d):
    return Qn(x, cfg, d, cmds=J.move_from_d(x, d))[1][:, 0]


class Value2(J.Value):
    def __call__(self, x, cfg):
        import torch
        d = torch.tanh(self.a(x, cfg)[1].chunk(2, 1)[0]); return torch.minimum(q_of(self.q1, x, cfg, d), q_of(self.q2, x, cfg, d))

    def q(self, x, cfg, d):
        import torch
        return torch.minimum(q_of(self.q1, x, cfg, d), q_of(self.q2, x, cfg, d))


J.Value = Value2


def d_policy(x, cmds):
    """the policy's commands (B, n, 4) -> the actor's parametrisation (B, 3 LM): steps / 1 cm clipped, padded with holds"""
    import torch
    hand = x[:, NO * 13:NO * 13 + 3]; xyz = cmds[..., :3]
    if xyz.shape[1] < J.LM:
        xyz = torch.cat([xyz, xyz[:, -1:].expand(-1, J.LM - xyz.shape[1], 3)], 1)
    steps = torch.diff(torch.cat([hand[:, None], xyz[:, :J.LM]], 1), dim=1) / J.MAX_STEP
    steps = steps.clamp(-1, 1) if J.CLIP else steps      # JF_NOCLIP: unclipped (user 2026-11-15)
    if J.GRIP:                                           # JF_GRIP: + the policy's own gripper commands (+-1), padded with the last
        g = cmds[..., 3:4]
        if g.shape[1] < J.LM:
            g = torch.cat([g, g[:, -1:].expand(-1, J.LM - g.shape[1], 1)], 1)
        steps = torch.cat([steps, g[:, :J.LM]], 2)
    return steps.flatten(1)


MODE, EPS = os.environ.get("JF_MODE", "edit"), float(os.environ.get("JF_EPS", 0.0))
THR = os.environ.get("JF_THR", "cbf")             # cbf: Q > (1 - gamma) V(s); zero: Q > 0, the plain HJ boundary (user 2026-11-15, option b)
EDIT = os.environ.get("JF_EDIT", "adam")          # adam: 10 x 1 mm (inherited from Jenga); minnorm: smallest edit to the bar, CBF-QP closed form, iterated (user 2026-11-15); minnorm_ls: + halve the step until Q improves (<= 5 halvings)
def _play_step_median():
    """the trust region's start radius, from the data (no hand-set mm): median per-command step of the moving commands in the play data"""
    f = np.load(J.SDIR / "train.npz"); a = f["actions"][..., :3]; S0 = f["s0k"]; h = S0[:, :, S0.shape[-1] - 4:S0.shape[-1] - 1]   # hand target: the stored state's own layout (any PNP_NOBJ)
    st = np.linalg.norm(np.diff(np.concatenate([h[:, :, None], a], 2), axis=2), axis=-1)
    return float(np.median(st[st > 5e-4]))


TR_D0, TR_ITERS = (_play_step_median() if EDIT == "tr" else 0.0085), 5   # tr: start radius from the play data (8.5 mm on this data); <= 5 iterations
TR_CHECK = os.environ.get("JF_TR_CHECK", "sim")     # tr check: sim = the real simulator (user 2026-11-16, default); wm = learned world model + margin network (needs JF_USE_WM=1)
TR_SETTLE = 10                                      # sim check: hold still 1 s after the move before reading the unsafe events (as simulator training)
MN_GAP = os.environ.get("JF_MN_GAP", "soft")   # soft: as registered first; hard: amendment (gap of the hard min)
MN_ITERS, REACH = 5, 0.17                          # minnorm: <= 5 linearisations; per-command edit <= the Franka Panda's Cartesian speed limit 1.7 m/s x 0.1 s
SKIP_LOST = "JF_SKIP_LOST" in os.environ
CHECK = os.environ.get("JF_CHECK", "step")          # step: every 2 commands (0.2 s); chunk: once per chunk (0.8 s), option b only (user 2026-11-15: test both)      # switch: the original least-restrictive switch baseline


class Filter2(J.Filter):
    """check = min over the 8 noisy perceived states of Q(s_i, d_policy) > (1 - gamma) V(s); edit through Q.
    JF_MODE=switch (baseline, user 2026-11-14): no edit; if min over the 8 of Q(s_i, d_policy) <= JF_EPS (0 = the failure boundary),
    the safety actor's move (its mean, from the real state) replaces the policy's commands"""

    def step(self, x, config, a):
        if MODE == "switch":
            return self.switch(x, config, a)
        return self._edit(x, config, a)

    def switch(self, x, config, a):
        t = self.t; X = t.as_tensor(np.asarray(x, np.float32)[None], device=self.dev); cfg = t.full((J.NOISE_N,), int(config), device=self.dev)
        A0 = t.as_tensor(np.asarray(a, np.float32), device=self.dev)
        with t.no_grad():
            xs = J.perceive(X.repeat(J.NOISE_N, 1), self.rng); q0 = float(self.V.q(xs, cfg, d_policy(xs, A0[None].expand(J.NOISE_N, -1, -1))).min())
            vnow = float(self.V(X, cfg[:1]))
            if q0 > EPS:
                return a, {"vnow": round(vnow, 4), "thr": EPS, "v0": round(q0, 4), "edited": False, "edit_mm": 0.0}
            d = t.tanh(self.V.a(X, cfg[:1])[1].chunk(2, 1)[0]); mv = J.move_from_d(X, d)[0].cpu().numpy()
        out = mv[:len(a)].astype(np.float32); out[:, 3] = np.asarray(a)[:, 3] if J.LABEL == "b" else out[:, 3]
        return out, {"vnow": round(vnow, 4), "thr": EPS, "v0": round(q0, 4), "edited": True, "switched": True, "edit_mm": round(float(np.linalg.norm(out[:, :3] - np.asarray(a)[:, :3], axis=1).max()) * 1000, 2)}

    def _edit(self, x, config, a):
        t = self.t; X = t.as_tensor(np.asarray(x, np.float32)[None], device=self.dev); cfg = t.full((J.NOISE_N,), int(config), device=self.dev)
        with t.no_grad():
            vnow = float(self.V(X, cfg[:1])); xs = J.perceive(X.repeat(J.NOISE_N, 1), self.rng)
        thr = 0.0 if THR == "zero" else (1 - J.GAMMA_CBF) * vnow; A0 = t.as_tensor(np.asarray(a, np.float32), device=self.dev)
        if SKIP_LOST and vnow < 0:                       # JF_SKIP_LOST (user 2026-11-15, fix A): the critic says the state is already lost -> nothing left to protect, no edit
            return a, {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": float("nan"), "edited": False, "edit_mm": 0.0, "lost": True}

        def qmin(Ax, soft=False):
            q = self.V.q(xs, cfg, d_policy(xs, Ax[None].expand(J.NOISE_N, -1, -1)))
            return -0.05 * (t.logsumexp(-q / 0.05, 0) - np.log(J.NOISE_N)) if soft else q.min()
        with t.no_grad():
            v0 = float(qmin(A0))
        info = {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": round(v0, 4)}
        if v0 > thr:
            return a, dict(info, edited=False, edit_mm=0.0)
        if EDIT in ("minnorm", "minnorm_ls"):
            return self._minnorm(a, A0, qmin, v0, thr, info)
        if EDIT == "tr":
            return self._tr(a, A0, qmin, v0, thr, info, xs, cfg)
        n = len(a); xv = t.zeros(n, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([xv], lr=1e-3); best = (v0, np.zeros((n, 3), np.float32))
        for _ in range(10):
            Ax = t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)
            with t.no_grad():
                vm = float(qmin(Ax))
            if vm > best[0]:
                best = (vm, xv.detach().cpu().numpy().copy())
            if vm > thr:
                break
            loss = -qmin(Ax, soft=True); opt.zero_grad(); loss.backward(); opt.step()
        if best[0] <= v0:
            return a, dict(info, edited=False, edit_mm=0.0)
        out = np.asarray(a, np.float32).copy(); out[:, :3] += best[1]
        return out, dict(info, edited=True, v1=round(best[0], 4), passed=bool(best[0] > thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2))


    def _minnorm(self, a, A0, qmin, v0, thr, info):
        """smallest change d of the commands' xyz with Q(s, a + d) >= bar: linearise the soft-min Q at the current d, jump to the bar along
        its gradient (d += (bar - Q) g / |g|^2, the CBF-QP closed form), repeat <= MN_ITERS times; each command's change capped at REACH;
        first iterate whose hard min passes, else the best"""
        t = self.t; n = len(a); xv = t.zeros(n, 3, device=self.dev); best = (v0, np.zeros((n, 3), np.float32)); it = 0
        for it in range(MN_ITERS):
            x = xv.clone().requires_grad_(True); Ax = t.cat([A0[:, :3] + x, A0[:, 3:]], 1); qs = qmin(Ax, soft=True); g, = t.autograd.grad(qs, x)
            gn = float((g ** 2).sum())
            if gn < 1e-12:
                break
            cap = lambda v: v * t.clamp(REACH / v.norm(dim=1, keepdim=True).clamp_min(1e-12), max=1.0)
            with t.no_grad():
                vcur = float(qmin(t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)))
            # gap of the HARD min (what the check uses) along the soft-min gradient; the first version used the soft-min gap, which is
            # smaller (soft >= hard) and turns negative when soft passes but hard does not -> steps too short or backwards (amendment 2026-11-15)
            step = ((thr + 1e-3 - (vcur if MN_GAP == "hard" else float(qs))) / gn * g).detach()
            with t.no_grad():
                for h in range(6 if EDIT == "minnorm_ls" else 1):       # minnorm_ls: full step, then halve until the hard-min Q improves
                    cand = cap(xv + step * 0.5 ** h); vm = float(qmin(t.cat([A0[:, :3] + cand, A0[:, 3:]], 1)))
                    if EDIT == "minnorm" or vm > vcur:
                        break
                if EDIT == "minnorm_ls" and vm <= vcur:
                    break
                xv = cand
            if vm > best[0]:
                best = (vm, xv.cpu().numpy().copy())
            if vm > thr:
                break
        if best[0] <= v0:
            return a, dict(info, edited=False, edit_mm=0.0, iters=it + 1)
        out = np.asarray(a, np.float32).copy(); out[:, :3] += best[1]
        return out, dict(info, edited=True, v1=round(best[0], 4), passed=bool(best[0] > thr), iters=it + 1, edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2))


    def _tr(self, a, A0, qmin, v0, thr, info, xs, cfg):
        """trust-region edit checked by the world model (user 2026-11-15, option B):
        Y(a) = min_i [(1 - g_d) l(s_i, a) + g_d min(l(s_i, a), V(f(s_i, a - e_i)))]  (the critic's own target, one simulated step, 8 noisy copies)
        step: d = (bar - Q_min(a)) g / |g|^2 (g = grad of the soft-min Q), cut to radius D per command; rho = (Y(a') - Y(a)) / (Q_min(a') - Q_min(a));
        accept if rho > 0; D x2 if rho > 0.75, /4 if rho < 0.25; stop when Y(a) >= bar; else best Y if it beats the policy's; no fallback"""
        import time
        t = self.t; t0 = time.time(); gd = J.GAMMA_END
        if TR_CHECK == "wm" and not hasattr(self, "M"):
            assert self.m is not None, "the world-model check needs JF_USE_WM=1"
            self.M = J.load_margin(self.dev)
        i_ = t.as_tensor(self.rng.integers(len(self.snip), size=J.NOISE_N), device=self.dev); r_ = t.as_tensor(self.rng.integers(0, self.snip.shape[1] - 1, size=J.NOISE_N), device=self.dev)
        off = t.stack([self.snip[i_, r_], self.snip[i_, r_ + 1]], 1); z3 = t.zeros(J.NOISE_N, 3, device=self.dev)

        def Y(Ax):
            if TR_CHECK == "sim":
                return self._y_sim(Ax.detach().cpu().numpy(), off.cpu().numpy(), int(cfg[0]), gd)
            with t.no_grad():
                cm = Ax[None].repeat(J.NOISE_N, 1, 1); ex = cm.clone(); ex[..., :3] = ex[..., :3] - off
                x2 = self.m.step(xs, cfg, ex); l = self.M(xs, cfg, cm, z3); v2 = self.V(x2, cfg)
                return float(((1 - gd) * l + gd * t.minimum(l, v2)).min())
        cmdA = lambda xv: t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)
        xv = t.zeros(len(a), 3, device=self.dev); q_a = v0; y_p = Y(A0); y_a = y_p; D = TR_D0; best = (y_p, xv.clone()); rhos = []; it = 0; done = y_a >= thr
        for it in range(TR_ITERS):
            if done:
                break
            x_ = xv.clone().requires_grad_(True); g, = t.autograd.grad(qmin(cmdA(x_), soft=True), x_); gn = float((g ** 2).sum())
            if gn < 1e-12:
                break
            dl = (thr + 1e-3 - q_a) / gn * g; dl = dl * min(1.0, D / float(dl.norm(dim=1).max().clamp_min(1e-12)))
            xn = xv + dl
            with t.no_grad():
                q_n = float(qmin(cmdA(xn)))
            y_n = Y(cmdA(xn)); pred = q_n - q_a; rho = (y_n - y_a) / pred if pred > 0 else -1.0; rhos.append(round(rho, 3))
            if rho > 0:
                xv, q_a, y_a = xn, q_n, y_n
                if y_a > best[0]:
                    best = (y_a, xv.clone())
            D = D * 2 if rho > 0.75 else D / 4 if rho < 0.25 else D
            done = y_a >= thr
        ms = round(1000 * (time.time() - t0), 1); extra = {"iters": it + 1, "rhos": rhos, "y_policy": round(y_p, 4), "ms": ms}
        if done:
            out_x = xv
        elif best[0] > y_p:
            out_x = best[1]
        else:
            return a, dict(info, edited=False, edit_mm=0.0, passed=False, **extra)
        out = np.asarray(a, np.float32).copy(); out[:, :3] += out_x.cpu().numpy()
        with t.no_grad():
            v1 = float(qmin(cmdA(out_x)))
        return out, dict(info, edited=bool(float(out_x.abs().max()) > 0), v1=round(v1, 4), y1=round(max(y_a, best[0]) if not done else y_a, 4), passed=bool(done), edit_mm=round(float(np.linalg.norm(out_x.cpu().numpy(), axis=1).max()) * 1000, 2), **extra)


    def _y_sim(self, A, off, ci, gd):
        """the trust region's check in the REAL simulator (user 2026-11-16): from the exact current state, 8 copies run the 2 commands with their
        execution noise, then hold still TR_SETTLE commands; l_i = -1 if a taxonomy event (topple not carried / fall / drop, against the state before
        the move; any object) happened in copy i, else +1; V_i = the critic's V at copy i's state right after the move (perceived);
        Y = min_i [(1 - g_d) l_i + g_d min(l_i, V_i)]  (the simulator critic's own training target)"""
        sys.path.insert(0, str(Path(__file__).resolve().parent / "warp_label"))
        import state_fields as SF
        import torch as t
        P, SD = J.P, J.SD
        config = P.CONFIGS[ci]; snap = self.cur_snap if getattr(self, "cur_snap", None) is not None else P.snapshot(self.cur_sim)
        sims = self.__dict__.setdefault("_scratch", {})
        if config not in sims:
            sim = P.PnpSim(config); sim.renderer.close(); sim.segment_renderer.close(); sims[config] = (sim, SF.roles(sim.model, sim.bodies))
        sim, (geom_role, _) = sims[config]

        def fields():
            d = sim.data; n = d.ncon; p = P.poses(sim)
            sup = SF.support(geom_role, 1, len(sim.bodies), np.zeros(n, int), d.contact.geom[:n], d.contact.dist[:n], p[None, :, 2], P.TABLE_Z)[0].astype(int)
            return SF.face(p[:, 3:]), sup
        P.restore(sim, snap); f0, s0 = fields(); X2, L = [], []
        for i in range(len(off)):
            P.restore(sim, snap)
            for j in range(len(A)):
                c = A[j].copy(); c[:3] -= off[i, j]; sim.execute(c)
            X2.append(SD.state(sim))
            for _ in range(TR_SETTLE):
                sim.execute(P.hold_action(sim))
            f, s_ = fields(); carried = lambda x: ((x & 2) > 0) & ((x & 1) == 0)
            on_obj_only = ((s0 & 4) > 0) & ((s0 & 1) == 0) & ((s0 & 2) == 0)
            ev = ((f != f0) & ~carried(s_)) | (((s_ & 8) > 0) & ((s0 & 8) == 0)) | (on_obj_only & ((s_ & 4) == 0) & ((s_ & 2) == 0)) | (carried(s0) & ((s_ & 2) == 0))
            L.append(-1.0 if ev.any() else 1.0)
        with t.no_grad():
            X = t.as_tensor(np.stack(X2), dtype=t.float32, device=self.dev); v = self.V(J.perceive(X, self.rng), t.full((len(X),), ci, device=self.dev)).cpu().numpy()
        l = np.array(L); return float(((1 - gd) * l + gd * np.minimum(l, v)).min())


J.Filter = Filter2


def episode(config, seed, M=None, settle=20):
    """as J.episode; the move checked every 2 commands is the next 2 (a) or the rest of the chunk (b)"""
    import time
    import uncertainty_monitor_dev as um
    P, W, SD = J.P, J.W, J.SD
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    if M is not None:
        M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)]); M.F.cur_sim = sim; M.F.cur_snap = None
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if M is not None and (j % 2 == 0 if CHECK == "step" else j == 0):
                seg = chunk[j:j + 2] if J.LABEL == "a" else chunk[j:]
                a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), seg); row["checks"].append(info)
                if info["edited"]:
                    chunk[j:j + len(seg)] = a2.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"StateJF2:{TAG}", "log": log}


J.episode = episode; J.C1.episode = episode; J.C1.Monitor = J.Monitor
_orig_gates = J.gates


def gates():
    """J.gates with the check's score for the policy's move (a: next 2 commands, b: the chunk)"""
    from scipy.stats import spearmanr
    import json
    D = J.table("gatev"); Dt = J.W.decisions("gatev"); F = J.Filter(); s = []
    for i in range(len(D["ep"])):
        _, info = F.step(D["x"][i], D["config"][i], D["plan"][i][:2] if J.LABEL == "a" else D["plan"][i]); s.append(info["v0"] - info["thr"])
    s = np.array(s); live = ~Dt["fail0"]; lw = (Dt["phase"] == "lower") & live; bad = Dt["bad"] / 32; fork = Dt["fork"]; cfg = Dt["config"]
    out = {"tag": TAG, "all_decisions_auroc_forks": J.W.auroc(fork[live], -s[live]),
           "within_lowering": {"auroc_forks": J.W.auroc(fork[lw], -s[lw]), "spearman_with_true_failing_share": round(float(spearmanr(-s[lw], bad[lw]).correlation), 4),
                               "flagged_forks": round(float((s[lw & fork] <= 0).mean()), 4), "flagged_non_forks": round(float((s[lw & ~fork] <= 0).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(-s[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(J.P.CONFIGS)}},
           "flagged_by_phase": {p: round(float((s[(Dt["phase"] == p) & live] <= 0).mean()), 3) for p in J.P.PHASES if ((Dt["phase"] == p) & live).any()}}
    (J.RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"wm": J.wm, "wgate": J.wgate, "margin": J.margin, "sac": J.sac, "gates": gates,
     "run": lambda: J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: J.C1.compare(*a)}[sys.argv[1]]()
