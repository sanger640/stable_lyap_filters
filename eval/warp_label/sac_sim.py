"""SAC critic trained in the REAL simulator (MuJoCo Warp, GPU) instead of the world model (user 2026-11-15, option B failure signal).
Same as pnp_sjf.sac (option a: the actor's next 2 commands; twin critics, entropy, learned alpha; 15-step rollouts; 8 noisy executions
per step, the worst by the target critic continues; gamma 0.85 -> 0.99 within the run; no clip, actor range 2 cm) except:
  transition  the 2 commands run in 8 copies of the simulator, each with its own execution-noise snippet; the chosen copy's full simulator
              state is then copied into all 8 copies of that rollout
  margin l    ground truth, no learned margin: -1 if in ANY of the 8 copies an unsafe event of the user's taxonomy (pnp_tax.events) holds
              against the rollout's start state (topple: another face up and not carried; fall: below the table, or it stood on another
              object and no longer does; drop: carried at the start and the gripper no longer touches it), else +1
              ("not at rest after the settle" cannot be checked per step; a topple in progress shows up at a later step of the rollout)
  states      true simulator states are stored; the critic / actor always see a perceived copy (pnp_sjf.perceive, a fresh draw per use)
  starts      every recorded play decision (playv, episodes < VAL_FROM), restored exactly (sim_starts.npz)
Runs in the mujoco_warp venv with torch (PYTHONNOUSERSITE=1). Writes value_<TAG>.pt (TAG ends in _sim), loadable by pnp_sjf2 in dp_venv.
usage: env -u PYTHONPATH PYTHONNOUSERSITE=1 PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 \\
       <warp venv python> -B eval/warp_label/sac_sim.py starts | check | train"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "src")]
os.environ.setdefault("JF_SIMCRIT", "1")
import pnp_sjf2 as V2  # noqa: E402
import state_fields as SF  # noqa: E402
import warp_sim as WS  # noqa: E402

J = V2.J; P, W = J.P, J.W
PLAY_TAG = os.environ.get("PLAY_TAG", "playv")             # playg: generic play (user 2026-11-17) instead of the task policy's play
CACHE = J.SDIR / (("sim_starts.npz" if str(P.CONFIGS) == "ABCDE" else f"sim_starts_{P.CONFIGS}.npz").replace(".npz", ".npz" if PLAY_TAG == "playv" else f"_{PLAY_TAG}.npz")); KEYS = ("qpos", "qvel", "ctrl", "warm", "time", "target", "orientation", "gripper")
ENVS = int(os.environ.get("SIM_ENVS", 52)); COPIES = J.NOISE_N


def starts():
    """every recorded play decision of the training episodes, restored on this env's CPU MuJoCo exactly as warp_label.prep does"""
    xmls = WS.scene_xmls(); shims = {c: WS.cpu_shim(c, xmls[c]) for c in P.CONFIGS}; out = {f"{c}_{k}": [] for c in P.CONFIGS for k in KEYS + ("phase", "ep")}
    for e, c, p in W.episodes(PLAY_TAG):
        if e >= J.VAL_FROM or c not in P.CONFIGS:          # only the active layouts (PNP_LAYOUTS)
            continue
        S = dict(np.load(p)); sim = shims[c]
        for i in range(len(S["chunk_index"])):
            P.restore(sim, (S["state"][i], S["target"][i], float(S["gripper"][i]), S["orientation"][i], S["T"][i])); dd = sim.data
            for k, v in zip(KEYS + ("phase", "ep"), (dd.qpos.copy(), dd.qvel.copy(), dd.ctrl.copy(), dd.qacc_warmstart.copy(), dd.time, np.array(sim.target),
                                                    np.array(sim.orientation), float(sim.gripper), str(S["phase"][i]), e)):
                out[f"{c}_{k}"].append(v)
    np.savez(CACHE, **{k: np.array(v) for k, v in out.items()}); print({c: len(out[f"{c}_qpos"]) for c in P.CONFIGS}, flush=True)


class Env:
    """n rollouts x COPIES worlds of one layout"""

    def __init__(self, config, xml, n, S):
        import torch
        import warp as wp
        self.t, self.wp, self.config, self.n, self.ci = torch, wp, config, n, P.CONFIGS.index(config)
        self.sim = WS.WarpPnp(config, xml, n * COPIES); self.sim.warm(); self.nw = n * COPIES
        self.S = {k: S[f"{config}_{k}"] for k in KEYS + ("phase",)}; self.N = len(self.S["qpos"])
        self.roles = SF.roles(self.sim.mjm, self.sim.bodies); self.nb = len(self.sim.bodies)
        d = self.sim.d; tt = wp.to_torch
        self.T = {k: tt(getattr(d, k)) for k in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time")}
        self.T.update(target=tt(self.sim.target), rt=tt(self.sim.rt), grip=tt(self.sim.grip))
        self.xpos, self.xquat = tt(d.xpos), tt(d.xquat)
        self.bodies = torch.as_tensor(self.sim.bodies, device="cuda"); self.dofs = torch.as_tensor(self.roles[1][:, None] + np.arange(6), device="cuda")

    def load(self, idx):
        rep = lambda a: np.repeat(np.asarray(a)[idx], COPIES, axis=0)
        self.sim.load(*(rep(self.S[k]) for k in KEYS)); self.wp.synchronize(); self.ref = self._fields(); self.phase = self.S["phase"][idx]

    def obs(self):
        """(nw, 56) float32 cuda: pnp_sdata.state per world"""
        t = self.t; self.wp.synchronize(); o = t.zeros(self.nw, J.SD.NOBJ, 13, device="cuda"); o[..., 3] = 1.0
        o[:, :self.nb, :3] = self.xpos[:, self.bodies]; q = self.xquat[:, self.bodies]; o[:, :self.nb, 3:7] = q / q.norm(dim=-1, keepdim=True)
        o[:, :self.nb, 7:13] = self.T["qvel"][:, self.dofs]
        g = t.where(self.T["grip"] > 1.0, -1.0, 1.0)
        return t.cat([o.flatten(1), self.T["target"].float(), g[:, None]], 1)

    def _fields(self):
        _, face, sup, _, _ = self.sim.end_state(); return face, sup.astype(int)

    def step(self, cmds):
        """cmds (nw, 2, 4) numpy -> events (nw,) bool against the rollout start (pnp_tax.events' rules, any object)"""
        self.t.cuda.synchronize()
        for j in range(cmds.shape[1]):
            self.sim.execute(cmds[:, j])
        self.wp.synchronize(); f, s = self._fields(); f0, s0 = self.ref
        carried = lambda x: ((x & 2) > 0) & ((x & 1) == 0)
        on_obj_only = ((s0 & 4) > 0) & ((s0 & 1) == 0) & ((s0 & 2) == 0)
        topple = (f != f0) & ~carried(s); fall = (((s & 8) > 0) & ((s0 & 8) == 0)) | (on_obj_only & ((s & 4) == 0) & ((s & 2) == 0))
        drop = carried(s0) & ((s & 2) == 0)
        ev = topple | fall | drop
        return ev.any(1), {"topple": topple.any(1), "fall": fall.any(1), "drop": drop.any(1)}

    def copy_from(self, w):
        """w (n,) copy index per rollout: that copy's full state into all COPIES worlds of the rollout"""
        t = self.t; src = (t.arange(self.n, device="cuda") * COPIES + t.as_tensor(w, device="cuda")).repeat_interleave(COPIES)
        self.wp.synchronize()
        for v in self.T.values():
            v.copy_(v[src])
        t.cuda.synchronize(); self.sim._grip_host = self.T["grip"].cpu().numpy().copy()
        self.sim.mjw.forward(self.sim.m, self.sim.d); self.wp.synchronize()


def make_envs():
    S = dict(np.load(CACHE)); xmls = WS.scene_xmls()
    return [Env(c, xmls[c], ENVS, S) for c in P.CONFIGS]


def check():
    """sanity: (1) obs of a loaded start = pnp_sdata.state of the CPU restore; (2) events vs pnp_task.failure-style tilt on random
    large moves from lowering starts; (3) timing of one rollout step"""
    import torch
    xmls = WS.scene_xmls(); S = dict(np.load(CACHE)); out = {}
    for c in P.CONFIGS:
        env = Env(c, xmls[c], 16, S); rng = np.random.default_rng(0); low = np.flatnonzero(env.S["phase"] == "lower"); idx = rng.choice(low, 16, replace=False)
        env.load(idx); x = env.obs()
        shim = WS.cpu_shim(c, xmls[c]); import mujoco
        shim.data.qpos[:] = env.S["qpos"][idx[0]]; shim.data.qvel[:] = env.S["qvel"][idx[0]]; mujoco.mj_forward(shim.model, shim.data); shim.target = env.S["target"][idx[0]]; shim.gripper = env.S["gripper"][idx[0]]
        ref = J.SD.state(shim); err = float(np.abs(x[0].cpu().numpy() - ref).max())
        cm = np.repeat(x[:, -4:].cpu().numpy()[:, None], 2, 1).copy(); cm[:, :, :3] += rng.uniform(-0.04, 0.04, (env.nw, 1, 3)) * np.array([1, 1, 0.3])
        t0 = time.time(); evs = []
        for _ in range(10):
            ev, kinds = env.step(cm); evs.append(ev)
        dt = (time.time() - t0) / 10
        p = env.sim.poses(); R = p[:, :, 3:]; up = 1 - 2 * (R[..., 1] ** 2 + R[..., 2] ** 2); tilt = np.degrees(np.arccos(np.clip(up, -1, 1)))
        p0 = np.repeat(np.asarray(S[f"{c}_qpos"])[idx], COPIES, 0)
        fail_tilt = (tilt[:, 1:] >= P.TOPPLE_DEG).any(1)
        env.copy_from(np.zeros(16, int)); x2 = env.obs(); same = float((x2.view(16, COPIES, -1) - x2.view(16, COPIES, -1)[:, :1]).abs().max())
        out[c] = {"obs_vs_cpu_max_abs": round(err, 6), "event_share": round(float(evs[-1].mean()), 3), "neighbour_tilt_fail_share": round(float(fail_tilt.mean()), 3),
                  "event_vs_tilt_agree": round(float((evs[-1] == fail_tilt).mean()), 3), "step_s_per_layout(2 cmds, %d worlds)" % env.nw: round(dt, 3), "copy_spread_after_copy": same}
        print(c, out[c], flush=True); del env; torch.cuda.empty_cache()
    (J.BASE / "sim_check.json").write_text(json.dumps(out, indent=1))


def train():
    import copy
    import lookahead_check as la
    import torch
    import uncertainty_monitor_dev as um
    dev = "cuda"; torch.manual_seed(J.SEED); rng = np.random.default_rng(J.SEED); envs = make_envs(); E = ENVS * len(envs)
    DD, LM, H = J.DD, J.LM, J.HORIZON
    q1, q2 = J.toknet(DD, out_robot=1).to(dev), J.toknet(DD, out_robot=1).to(dev); A = J.toknet(0, out_robot=2 * DD).to(dev); q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    Q = lambda net, x, cfg, d: net(x, cfg, d)[1][:, 0]

    def a_dist(x, cfg):
        mu, ls = A(x, cfg)[1].chunk(2, 1); return mu, ls.clamp(-5, 2)

    def a_sample(x, cfg):
        mu, ls = a_dist(x, cfg); u = mu + ls.exp() * torch.randn_like(mu); d = torch.tanh(u)
        return d, (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.9189385).sum(1) - torch.log(1 - d.pow(2) + 1e-6).sum(1)
    nobj = J.NO * 13
    def perc(x):                                   # JF_BLIND: blind control, every object number zeroed (the robot's hand target / gripper stay)
        x = J.perceive(x, rng)
        if "JF_BLIND" in os.environ:
            x = x.clone(); x[:, :nobj] = 0.0
        return x
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4); oa = torch.optim.Adam(A.parameters(), lr=1e-4)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True); oal = torch.optim.Adam([log_alpha], lr=1e-4)
    snip = np.stack([la.noise_for(np.load(um.BENCH)["snippets"], j)[:LM] for j in range(64)]) * W.NOISE
    cap, batch = 400_000, 512; buf = {k: torch.zeros(cap, 56, device=dev) for k in ("x", "x2")}
    buf.update(c=torch.zeros(cap, dtype=torch.long, device=dev), d=torch.zeros(cap, DD, device=dev), l=torch.zeros(cap, device=dev), done=torch.zeros(cap, dtype=torch.bool, device=dev))
    cvec = torch.as_tensor(np.repeat([e.ci for e in envs], ENVS), device=dev); n, ptr, upd, log = 0, 0, 0, []; t0 = time.time(); sim_s = 0.0; ev_hist = []
    while upd < J.UPDATES:
        for e in envs:
            e.load(rng.integers(e.N, size=ENVS))
        x = torch.cat([e.obs().view(ENVS, COPIES, 56)[:, 0] for e in envs])
        for t in range(H):
            with torch.no_grad():
                d, _ = a_sample(perc(x), cvec); mv = J.move_from_d(x, d).cpu().numpy()
            cm = np.repeat(mv[:, None], COPIES, 1).copy(); cm[..., :3] -= snip[rng.integers(64, size=(E, COPIES))]
            ts = time.time(); X2, EV = [], []
            for k, e in enumerate(envs):
                ev, _ = e.step(cm[k * ENVS:(k + 1) * ENVS].reshape(-1, LM, 4)); X2.append(e.obs().view(ENVS, COPIES, 56)); EV.append(torch.as_tensor(ev.reshape(ENVS, COPIES), device=dev))
            sim_s += time.time() - ts; X2, EV = torch.cat(X2), torch.cat(EV); l = torch.where(EV.any(1), -1.0, 1.0); ev_hist.append(float(EV.any(1).float().mean()))
            with torch.no_grad():
                xx = perc(X2.flatten(0, 1)); cc = cvec.repeat_interleave(COPIES); da = torch.tanh(a_dist(xx, cc)[0])
                w = torch.minimum(Q(q1t, xx, cc, da), Q(q2t, xx, cc, da)).view(E, COPIES).argmin(1); x2 = X2[torch.arange(E, device=dev), w]
                kk = torch.arange(ptr, ptr + E, device=dev) % cap
                buf["x"][kk], buf["x2"][kk], buf["c"][kk], buf["d"][kk], buf["l"][kk] = x, x2, cvec, d, l; buf["done"][kk] = t == H - 1
                ptr = (ptr + E) % cap; n = min(n + E, cap)
            ts = time.time()
            for k, e in enumerate(envs):
                e.copy_from(w[k * ENVS:(k + 1) * ENVS].cpu().numpy())
            sim_s += time.time() - ts; x = x2
            for _ in range(4):
                gam = J.GAMMA_END - (J.GAMMA_END - 0.85) * 0.5 ** (upd // 2000); alpha = float(log_alpha.exp())
                j = torch.as_tensor(rng.integers(0, n, batch), device=dev); cb, db, lb, dn = (buf[q][j] for q in ("c", "d", "l", "done"))
                with torch.no_grad():
                    xb, x2b = perc(buf["x"][j]), perc(buf["x2"][j])
                    if J.DET_TARGET:                       # option C (user 2026-11-16): the value of the actor's best (mean) action, no entropy term
                        d2 = torch.tanh(a_dist(x2b, cb)[0]); vn = torch.minimum(Q(q1t, x2b, cb, d2), Q(q2t, x2b, cb, d2))
                    else:
                        d2, lp2 = a_sample(x2b, cb); vn = torch.minimum(Q(q1t, x2b, cb, d2), Q(q2t, x2b, cb, d2)) - alpha * lp2
                    y = torch.where(dn, lb, gam * torch.minimum(lb, vn) + (1 - gam) * lb)
                lq = ((Q(q1, xb, cb, db) - y) ** 2).mean() + ((Q(q2, xb, cb, db) - y) ** 2).mean(); oq.zero_grad(); lq.backward(); oq.step()
                dn_, lp = a_sample(xb, cb); la_ = (alpha * lp - torch.minimum(Q(q1, xb, cb, dn_), Q(q2, xb, cb, dn_))).mean(); oa.zero_grad(); la_.backward(); oa.step()
                lal = -(log_alpha * (lp.detach() - DD).mean()); oal.zero_grad(); lal.backward(); oal.step()
                with torch.no_grad():
                    for net, tgt in ((q1, q1t), (q2, q2t)):
                        for p_, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(0.995).add_(0.005 * p_)
                upd += 1
                if upd % 1000 == 0:
                    log.append({"update": upd, "gamma": round(gam, 4), "alpha": round(alpha, 4), "critic_loss": round(float(lq), 4), "l_fail_share_batch": round(float((lb < 0).float().mean()), 4),
                                "event_share_recent_steps": round(float(np.mean(ev_hist[-200:])), 4), "wall_s": round(time.time() - t0), "sim_s": round(sim_s)})
                    print(log[-1], flush=True)
    J.RES.mkdir(parents=True, exist_ok=True)
    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, J.SACF); (J.RES / "sac_log.json").write_text(json.dumps(log, indent=1)); print("saved", J.SACF, flush=True)


if __name__ == "__main__":
    {"starts": starts, "check": check, "train": train}[sys.argv[1]]()
