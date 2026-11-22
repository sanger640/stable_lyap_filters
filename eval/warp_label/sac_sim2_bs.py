"""Boundary restarts (user 2026-11-22, the in-training version of boundary-seeking play; JF_MULTI only): states where the 8 noisy copies
of a training step split (some but not all hit a scored failure) lie next to the separatrix between the safe and the failure basin. They
are found for free (the copies run anyway) and reused two ways:
  JF_BS_RESTART=f  at each rollout start, a share f of the rollout slots restarts from a stored split state of that slot (same layout)
                   instead of a play start (archive: the last JF_BS_ARCHIVE split states per slot, default 64, on the GPU)
  JF_BS_REPLAY=f   a share f of each SAC batch is drawn from replay rows whose step split the copies
With both at 0 this is sac_sim2.py exactly (same draws). Copied from sac_sim2.py so the running / queued sac_sim2 jobs are untouched.
Original doc: sac_sim.py with the two approved speedups (user 2026-11-16) and, behind JF_FRAG, the fragility failure signal (user 2026-11-16):
  speedup 1  unsafe events computed on the GPU (contact list -> support bits, quaternion -> face, in torch) instead of copying the contact
             list to the CPU every step; commands written straight into the simulator's GPU arrays (no numpy round trip)
  speedup 2  the 5 layouts run on their own CUDA streams, all launched before one synchronisation (they overlap on the GPU)
  JF_FRAG    per step: the 8 noisy copies run the move, then hold still for SETTLE commands (1 s); per object, the taxonomy events against
             the state before the move are counted over the copies: 1..7 of 8 -> fragile (unsafe, l = -1); 8 of 8 -> the move's intended
             effect (not unsafe); 0 -> safe. The rollout then continues from the chosen copy's state BEFORE the settle (the settle only labels)
Everything else exactly as sac_sim.train. `check` compares this environment with sac_sim.Env on the same starts and commands (states and
events must be identical) and times both.
usage: as sac_sim.py, with  check | train"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import sac_sim as S0  # noqa: E402

J, P, W, WS, SF = S0.J, S0.P, S0.W, S0.WS, S0.SF
COPIES, ENVS = S0.COPIES, S0.ENVS
FAILV2 = "JF_FAILV2" in os.environ                      # option A (user 2026-11-16): train on the scoring definition (failure v2), no drop rule
FRAG, SETTLE = "JF_FRAG" in os.environ, int(os.environ.get("SIM_SETTLE", 10))
UTD = int(os.environ.get("JF_UTD", 4))                 # SAC updates per simulated step (default 4 as before; user 2026-11-17: try 8 to halve simulation per update)
CKPTS = {int(u) for u in os.environ.get("JF_CKPT", "").split(",") if u}   # also save the critic at these update counts (as <file>_u<count>.pt)
MULTI = "JF_MULTI" in os.environ                       # user 2026-11-17: layouts with the same object shape share ONE GPU model (warp_sim.WarpPnpMulti)
TRAIN_GRAPH = "JF_TRAIN_GRAPH" in os.environ          # user 2026-11-17: each SAC update replayed as one recorded GPU call (CUDA graph). Same losses and
                                                        # update rules; NOT bit-identical (the graph's random draws and capturable Adam differ in the last bits)
BS_RESTART = float(os.environ.get("JF_BS_RESTART", 0)); BS_REPLAY = float(os.environ.get("JF_BS_REPLAY", 0)); BS_M = int(os.environ.get("JF_BS_ARCHIVE", 64))
FRAG_STATS = []                                         # per layout and step: share of rollouts fragile / with an all-8 (intended) event / with any event


class Env2(S0.Env):
    def __init__(self, config, xml, n, S):
        import torch
        import warp as wp
        wp.init()                                       # Warp must be up before a torch stream can be wrapped (first Env2 of a process)
        self.ts = torch.cuda.Stream(); self.ws = wp.stream_from_torch(self.ts)
        with wp.ScopedStream(self.ws):
            super().__init__(config, xml, n, S)                 # WarpPnp.warm() captures the command graph on this layout's stream
        geom_role, dof = self.roles; self.geom_role = torch.as_tensor(geom_role, device="cuda")
        d = self.sim.d; tt = wp.to_torch
        self.c_world, self.c_geom, self.c_dist, self.nacon = tt(d.contact.worldid), tt(d.contact.geom), tt(d.contact.dist), tt(d.nacon)

    # ---- fields on the GPU (state_fields.face / support, bit-identical rules)
    def fields_gpu(self):
        t = self.t; q = self.xquat[:, self.bodies].double(); q = q / q.norm(dim=-1, keepdim=True); w, x, y, z = q.unbind(-1)
        up = t.stack([2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1); j = up.abs().argmax(-1)
        face = 2 * j + (t.gather(up, -1, j[..., None])[..., 0] < 0).long()
        N = self.c_world.shape[0]; valid = t.arange(N, device="cuda") < self.nacon[0]
        r = self.geom_role[self.c_geom.long()]; act = valid & (self.c_dist < 0); wid = self.c_world.long()
        cnt = t.zeros(self.nw, self.nb, 3, device="cuda")
        for a, b in ((0, 1), (1, 0)):
            m = act & (r[:, a] >= 0)
            kind = t.where(r[m, b] == -2, 0, t.where(r[m, b] == -3, 1, t.where(r[m, b] >= 0, 2, -1)))
            k = kind >= 0
            cnt.index_put_((wid[m][k], r[m, a][k], kind[k]), t.ones(int(k.sum()), device="cuda"), accumulate=True)
        sup = (cnt[..., 0] > 0).long() * 1 + (cnt[..., 1] > 0).long() * 2 + (cnt[..., 2] > 0).long() * 4
        sup = sup | ((self.xpos[:, self.bodies, 2] < P.TABLE_Z - 0.02).long() * 8)
        return face, sup

    def load(self, idx):
        rep = lambda a: np.repeat(np.asarray(a)[idx], COPIES, axis=0)
        with self.wp.ScopedStream(self.ws):
            self.sim.load(*(rep(self.S[k]) for k in KEYS))
        self.wp.synchronize(); self.ref = self.fields_gpu(); self.ref2 = self.scored_gpu(); self.phase = self.S["phase"][idx]

    def launch(self, cmds):
        """cmds (nw, L, 4) torch cuda: launch the commands on this layout's stream, no synchronisation"""
        t = self.t
        with t.cuda.stream(self.ts):
            for j in range(cmds.shape[1]):
                a = cmds[:, j]; g = self.T["grip"]
                g.copy_(t.where(a[:, 3] > 0.9, t.zeros_like(g), t.where(a[:, 3] < -0.9, t.full_like(g, 110.0), g)))
                self.T["target"].copy_(a[:, :3].to(self.T["target"].dtype))
                self.wp.capture_launch(self.sim.graph, stream=self.ws)

    @staticmethod
    def events(f, s, f0, s0):
        carried = lambda x: ((x & 2) > 0) & ((x & 1) == 0)
        on_obj_only = ((s0 & 4) > 0) & ((s0 & 1) == 0) & ((s0 & 2) == 0)
        topple = (f != f0) & ~carried(s); fall = (((s & 8) > 0) & ((s0 & 8) == 0)) | (on_obj_only & ((s & 4) == 0) & ((s & 2) == 0))
        drop = carried(s0) & ((s & 2) == 0)
        return topple | fall | drop                         # (nw, nb) bool

    def scored_gpu(self):
        """failure definition v2 per world: (neighbour toppled, neighbour off table, object off table, object tipped), as pnp_task.failure + tilt"""
        t = self.t; q = self.xquat[:, self.bodies].double(); q = q / q.norm(dim=-1, keepdim=True)
        tilt = t.rad2deg(t.arccos((1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)).clamp(-1, 1)))
        off = self.xpos[:, self.bodies, 2] < P.TABLE_Z - 0.02
        nb_top = ((tilt[:, 1:] >= P.TOPPLE_DEG) & ~off[:, 1:]).any(1)
        return t.stack([nb_top, off[:, 1:].any(1), off[:, 0], tilt[:, 0] >= P.TOPPLE_DEG], 1)

    def snapshot_T(self):
        return {k: v.clone() for k, v in self.T.items()}

    def restore_T(self, snap):
        with self.t.cuda.stream(self.ts):
            for k, v in self.T.items():
                v.copy_(snap[k])
        self.ts.synchronize(); self.sim.mjw.forward(self.sim.m, self.sim.d); self.wp.synchronize()

    def copy_from(self, w):
        t = self.t; src = (t.arange(self.n, device="cuda") * COPIES + t.as_tensor(w, device="cuda")).repeat_interleave(COPIES)
        self.wp.synchronize()
        for v in self.T.values():
            v.copy_(v[src])
        t.cuda.synchronize(); self.sim.mjw.forward(self.sim.m, self.sim.d); self.wp.synchronize()


KEYS = S0.KEYS
BAD = [0]                                               # non-finite transitions dropped so far


class EnvMulti:
    """JF_MULTI: n rollouts x COPIES worlds for EACH of several layouts in one GPU model (padded scenes: obj + 3 neighbour slots, unused
    slots parked); the same interface the training loop uses on Env2 (n rollouts, cvec, load_random, obs, launch, scored_gpu, copy_from)"""

    def __init__(self, configs, xmls, n, S):
        import torch
        import warp as wp
        wp.init(); self.t, self.wp = torch, wp
        self.ts = torch.cuda.Stream(); self.ws = wp.stream_from_torch(self.ts)
        with wp.ScopedStream(self.ws):
            self.sim = WS.WarpPnpMulti(configs, xmls, n * COPIES); self.sim.warm()
        self.configs, self.per = list(configs), n; self.n = n * len(configs); self.nw = self.n * COPIES; self.nb = NO = J.SD.NOBJ; NS = NO - 1
        self.cvec_np = np.repeat([P.ALL_CONFIGS.index(c) for c in configs], n)
        self.S = {c: {k: np.asarray(S[f"{c}_{k}"]) for k in KEYS} for c in configs}; self.N = {c: len(self.S[c]["qpos"]) for c in configs}
        k = np.array([len(P.CFG[c]["nb"]) for c in configs]); act = np.ones((len(configs), NO), bool); act[:, 1:] = np.arange(NS)[None] < k[:, None]
        self.active = torch.as_tensor(np.repeat(act, n * COPIES, 0), device="cuda")
        d = self.sim.d; tt = wp.to_torch
        self.T = {q: tt(getattr(d, q)) for q in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time")}
        self.T.update(target=tt(self.sim.target), rt=tt(self.sim.rt), grip=tt(self.sim.grip))
        self.xpos, self.xquat = tt(d.xpos), tt(d.xquat); m = self.sim.mjm
        self.bodies = torch.as_tensor(self.sim.bodies, device="cuda")
        self.dofs = torch.as_tensor(np.array([m.jnt_dofadr[m.body_jntadr[b]] for b in self.sim.bodies])[:, None] + np.arange(6), device="cuda")

    def _pad(self, c, st):
        k = len(P.CFG[c]["nb"]); q, v, ctrl, w, tm, tg, o, g = st; L = len(q); NS = J.SD.NOBJ - 1
        park = np.concatenate([[P.PARK[0] + i, P.PARK[1], P.PARK[2], 1, 0, 0, 0] for i in range(k, NS)]) if k < NS else np.zeros(0)
        return (np.concatenate([q, np.repeat(park[None], L, 0)], 1), np.concatenate([v, np.zeros((L, 6 * (NS - k)))], 1), ctrl,
                np.concatenate([w, np.zeros((L, 6 * (NS - k)))], 1), tm, tg, o, g)

    def load_random(self, rng):
        parts = []
        for c in self.configs:
            idx = rng.integers(self.N[c], size=self.per)
            parts.append(self._pad(c, [np.repeat(self.S[c][k][idx], COPIES, axis=0) for k in KEYS]))
        with self.wp.ScopedStream(self.ws):
            self.sim.load(*(np.concatenate([p_[i] for p_ in parts]) for i in range(8)))
        self.wp.synchronize(); self.ref2 = self.scored_gpu()

    def obs(self):
        t = self.t; self.wp.synchronize(); o = t.zeros(self.nw, J.SD.NOBJ, 13, device="cuda"); o[..., 3] = 1.0
        q = self.xquat[:, self.bodies]; v = t.cat([self.xpos[:, self.bodies], q / q.norm(dim=-1, keepdim=True), self.T["qvel"][:, self.dofs]], -1)
        o[:, :self.nb] = t.where(self.active[..., None], v.to(o.dtype), o[:, :self.nb])
        g = t.where(self.T["grip"] > 1.0, -1.0, 1.0)
        return t.cat([o.flatten(1), self.T["target"].float(), g[:, None]], 1)

    launch = Env2.launch

    def scored_gpu(self):
        t = self.t; q = self.xquat[:, self.bodies].double(); q = q / q.norm(dim=-1, keepdim=True)
        tilt = t.rad2deg(t.arccos((1 - 2 * (q[..., 1] ** 2 + q[..., 2] ** 2)).clamp(-1, 1)))
        off = (self.xpos[:, self.bodies, 2] < P.TABLE_Z - 0.02) & self.active; a = self.active[:, 1:]
        nb_top = ((tilt[:, 1:] >= P.TOPPLE_DEG) & ~off[:, 1:] & a).any(1)
        return t.stack([nb_top, off[:, 1:].any(1), off[:, 0], tilt[:, 0] >= P.TOPPLE_DEG], 1)

    def copy_from(self, w):
        t = self.t; src = (t.arange(self.n, device="cuda") * COPIES + t.as_tensor(w, device="cuda")).repeat_interleave(COPIES)
        self.wp.synchronize()
        for v in self.T.values():
            v.copy_(v[src])
        t.cuda.synchronize(); self.sim._grip_host = self.T["grip"].cpu().numpy().copy()
        self.sim.mjw.forward(self.sim.m, self.sim.d); self.wp.synchronize()

    def snap_rows(self):
        """the simulator state of each rollout slot (its copies are identical at a step start: after load or copy_from)"""
        self.wp.synchronize(); return {k: v[::COPIES].clone() for k, v in self.T.items()}

    def add_split(self, mask, snap):
        """store the slots' step-start states where the copies split, in a per-slot ring of BS_M (a slot always keeps its layout)"""
        t = self.t
        if not hasattr(self, "arch"):
            self.arch = {k: t.zeros((self.n, BS_M) + v.shape[1:], dtype=v.dtype, device="cuda") for k, v in snap.items()}
            self.acnt = t.zeros(self.n, dtype=t.long, device="cuda")
        i = t.nonzero(mask).flatten()
        if len(i):
            slot = self.acnt[i] % BS_M
            for k, v in snap.items():
                self.arch[k][i, slot] = v[i]
            self.acnt[i] += 1

    def restart_from_archive(self, rng, frac):
        """after load_random: a share frac of the slots (with a non-empty archive) restarts from a random stored split state"""
        t = self.t
        if frac <= 0 or not hasattr(self, "arch"):
            return 0
        pick = rng.random(self.n) < frac; cnt = self.acnt.cpu().numpy(); pick &= cnt > 0
        i = np.nonzero(pick)[0]
        if not len(i):
            return 0
        e = (rng.random(len(i)) * np.minimum(cnt[i], BS_M)).astype(np.int64)
        it, et = t.as_tensor(i, device="cuda"), t.as_tensor(e, device="cuda")
        rows = (it[:, None] * COPIES + t.arange(COPIES, device="cuda")[None]).flatten()
        self.wp.synchronize()
        for k, v in self.T.items():
            v[rows] = self.arch[k][it, et].repeat_interleave(COPIES, 0)
        t.cuda.synchronize(); self.sim._grip_host = self.T["grip"].cpu().numpy().copy()
        self.sim.mjw.forward(self.sim.m, self.sim.d); self.wp.synchronize(); self.ref2 = self.scored_gpu()
        return len(i)


def make_envs_multi(n=ENVS):
    """one EnvMulti per object shape (box layouts together, cylinder layouts together)"""
    cfgs = [c for c in P.CONFIGS if c != os.environ.get("JF_HOLDOUT")]
    dual = J.SD.NOBJ > 4 or any(n["shape"] != "box" for c in cfgs for n in P.nbs(c))     # mixed neighbour shapes: box + cylinder geom per slot
    S = dict(np.load(S0.CACHE)); xmls = WS.scene_xmls(J.SD.NOBJ - 1, dual)
    groups = {}
    for c in cfgs:
        groups.setdefault(P.CFG[c]["shape"], []).append(c)
    return [EnvMulti(g, xmls, n, S) for g in groups.values()]


def make_envs2(n=ENVS):
    S = dict(np.load(S0.CACHE)); xmls = WS.scene_xmls()
    return [Env2(c, xmls[c], n, S) for c in P.CONFIGS if c != os.environ.get("JF_HOLDOUT")]       # JF_HOLDOUT (user 2026-11-17, roadmap step 2): train without this layout


def step_all(envs, cm):
    """cm (E, COPIES, L, 4) torch: launch every layout, one sync; -> next obs (E, COPIES, 56), events vs the rollout start (E, COPIES, nb_max)"""
    import torch
    off = np.cumsum([0] + [e.n for e in envs])
    for k, e in enumerate(envs):
        e.launch(cm[off[k]:off[k + 1]].reshape(-1, cm.shape[2], 4))
    torch.cuda.synchronize()
    for e in envs:                                      # guard (user 2026-11-18): a full constraint buffer silently drops contacts -> stop
        mx = int(e.sim.d.nefc.numpy().max())
        if mx >= e.sim.njmax:
            raise FloatingPointError(f"constraint buffer full in {getattr(e, 'configs', getattr(e, 'config', '?'))}: nefc {mx} >= njmax {e.sim.njmax}; raise WARP_NJMAX")
    X2, EV = [], []
    for e in envs:
        if FAILV2:                                   # option A: a scored failure present now that was not at the rollout start
            ev = e.scored_gpu() & ~e.ref2
        else:
            f, s = e.fields_gpu(); ev = Env2.events(f, s, *e.ref)
        X2.append(e.obs().view(e.n, COPIES, J.SD.DIM))
        pad = torch.zeros(e.nw, 4 - ev.shape[1], dtype=torch.bool, device="cuda"); EV.append(torch.cat([ev, pad], 1).view(e.n, COPIES, 4))   # (4 kinds under FAILV2, else per object)
    return torch.cat(X2), torch.cat(EV)


def frag_label(envs, cm_move):
    """JF_FRAG: (call right after step_all) snapshot, hold still SETTLE commands, events against the pre-move state, restore -> l (E,)"""
    import torch
    n = envs[0].n; snaps = [e.snapshot_T() for e in envs]; L = []
    for e in envs:
        hold = torch.cat([e.T["target"].float(), torch.where(e.T["grip"] > 1.0, -1.0, 1.0)[:, None]], 1)[:, None].expand(-1, SETTLE, 4).contiguous()
        e.launch(hold)
    torch.cuda.synchronize()
    for e, sn in zip(envs, snaps):
        f, s = e.fields_gpu(); ev = Env2.events(f, s, *e.pre)        # against the state before this step's move
        cnt = ev.view(n, COPIES, e.nb).sum(1); fragile = ((cnt > 0) & (cnt < COPIES)).any(1)
        FRAG_STATS.append((float(fragile.float().mean()), float((cnt == COPIES).any(1).float().mean()), float((cnt > 0).any(1).float().mean())))
        L.append(torch.where(fragile, -1.0, 1.0)); e.restore_T(sn)
    return torch.cat(L)


def check():
    """same starts, same commands: sac_sim.Env vs Env2 (states and events identical), then the time per step of each"""
    import torch
    S = dict(np.load(S0.CACHE)); xmls = WS.scene_xmls(); rng = np.random.default_rng(1); out = {}
    old = [S0.Env(c, xmls[c], ENVS, S) for c in P.CONFIGS]; new = make_envs2()
    idx = [rng.integers(e.N, size=ENVS) for e in old]
    for e, i in zip(old, idx):
        e.load(i)
    for e, i in zip(new, idx):
        e.load(i)
    worst = {"obs": 0.0, "events_differ": 0}; t_old = t_new = 0.0
    for step in range(6):
        cm = []
        for e in old:
            x = e.obs(); c = np.repeat(x[:, -4:].cpu().numpy()[:, None], 2, 1).copy(); c[:, :, :3] += rng.uniform(-0.02, 0.02, (e.nw, 1, 3)); cm.append(c)
        ts = time.time(); ev_old = []
        for e, c in zip(old, cm):
            ev, _ = e.step(c); ev_old.append(ev)
        torch.cuda.synchronize(); t_old += time.time() - ts
        ts = time.time(); X2, EV = step_all(new, torch.as_tensor(np.concatenate(cm), device="cuda").view(-1, COPIES, 2, 4)); torch.cuda.synchronize(); t_new += time.time() - ts
        xo = torch.cat([e.obs() for e in old]).view(-1, COPIES, J.SD.DIM)
        worst["obs"] = max(worst["obs"], float((xo - X2).abs().max())); worst["events_differ"] += int((torch.as_tensor(np.concatenate(ev_old), device="cuda") != EV.any(2).flatten()).sum())
        w = rng.integers(COPIES, size=ENVS)
        for e in old:
            e.copy_from(w)
        for e in new:
            e.copy_from(w)
    out = {"max_abs_state_difference": worst["obs"], "event_flags_differing": worst["events_differ"], "seconds_per_step_old": round(t_old / 6, 3), "seconds_per_step_new": round(t_new / 6, 3)}
    print(json.dumps(out), flush=True); (J.BASE / "sim_check2.json").write_text(json.dumps(out, indent=1))


def train():
    import copy
    import lookahead_check as la
    import torch
    import uncertainty_monitor_dev as um
    dev = "cuda"; torch.manual_seed(J.SEED); rng = np.random.default_rng(J.SEED); envs = make_envs_multi() if MULTI else make_envs2(); E = sum(e.n for e in envs)
    assert not (MULTI and (FRAG or not FAILV2)), "JF_MULTI supports the scoring failure label only"
    DD, LM, H = J.DD, J.LM, J.HORIZON
    q1, q2 = J.toknet(DD, out_robot=1).to(dev), J.toknet(DD, out_robot=1).to(dev); A = J.toknet(0, out_robot=2 * DD).to(dev); q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    Q = lambda net, x, cfg, d: net(x, cfg, d)[1][:, 0]

    def a_dist(x, cfg):
        mu, ls = A(x, cfg)[1].chunk(2, 1); return mu, ls.clamp(-5, 2)

    def a_sample(x, cfg):
        mu, ls = a_dist(x, cfg); u = mu + ls.exp() * torch.randn_like(mu); d = torch.tanh(u)
        return d, (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.9189385).sum(1) - torch.log(1 - d.pow(2) + 1e-6).sum(1)
    nobj = J.NO * 13

    def perc(x):
        x = J.perceive(x, rng)
        if "JF_BLIND" in os.environ:
            x = x.clone(); x[:, :nobj] = 0.0
        return x
    cap_ = {"capturable": True} if TRAIN_GRAPH else {}
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4, **cap_); oa = torch.optim.Adam(A.parameters(), lr=1e-4, **cap_)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True); oal = torch.optim.Adam([log_alpha], lr=1e-4, **cap_)
    G = {}

    def graph_step():
        """one SAC update on the static batch G['in'] (same maths as the eager update below)"""
        xb, x2b, cb, db, lb, dn, gam_t = G["in"]; alpha_t = log_alpha.exp().detach()
        with torch.no_grad():
            if J.DET_TARGET:
                d2 = torch.tanh(a_dist(x2b, cb)[0]); vn = torch.minimum(Q(q1t, x2b, cb, d2), Q(q2t, x2b, cb, d2))
            else:
                d2, lp2 = a_sample(x2b, cb); vn = torch.minimum(Q(q1t, x2b, cb, d2), Q(q2t, x2b, cb, d2)) - alpha_t * lp2
            y = torch.where(dn, lb, gam_t * torch.minimum(lb, vn) + (1 - gam_t) * lb)
        lq = ((Q(q1, xb, cb, db) - y) ** 2).mean() + ((Q(q2, xb, cb, db) - y) ** 2).mean(); oq.zero_grad(set_to_none=False); lq.backward(); oq.step()
        dn_, lp = a_sample(xb, cb); la_ = (alpha_t * lp - torch.minimum(Q(q1, xb, cb, dn_), Q(q2, xb, cb, dn_))).mean(); oa.zero_grad(set_to_none=False); la_.backward(); oa.step()
        lal = -(log_alpha * (lp.detach() - DD).mean()); oal.zero_grad(set_to_none=False); lal.backward(); oal.step()
        with torch.no_grad():
            for net, tgt in ((q1, q1t), (q2, q2t)):
                for p_, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(0.995).add_(0.005 * p_)
        G["lq"] = lq

    def graph_build(inputs):
        """record graph_step once; the warm-up updates are undone (weights, Adam moments and steps reset) so training starts as eager"""
        G["in"] = [v.clone() for v in inputs]
        mods = (q1, q2, A, q1t, q2t); saved = [{k: v.clone() for k, v in m.state_dict().items()} for m in mods]; la0 = log_alpha.detach().clone()
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                graph_step()
        torch.cuda.current_stream().wait_stream(st)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_step()
        with torch.no_grad():
            for m, sv in zip(mods, saved):
                for k, v in m.state_dict().items():
                    v.copy_(sv[k])
            log_alpha.copy_(la0)
            for o in (oq, oa, oal):
                for stt in o.state.values():
                    for v in stt.values():
                        if torch.is_tensor(v):
                            v.zero_()
        G["g"] = g
    snip = torch.as_tensor(np.stack([la.noise_for(np.load(um.BENCH)["snippets"], j)[:LM] for j in range(64)]) * W.NOISE, dtype=torch.float32, device=dev)
    # JF_BUFFER (user 2026-11-21, full E test): replay size, default 400k as before
    cap, batch = int(os.environ.get("JF_BUFFER", 400_000)), 512; buf = {k: torch.zeros(cap, J.SD.DIM, device=dev) for k in ("x", "x2")}
    buf["s"] = torch.zeros(cap, dtype=torch.bool, device=dev); scap = cap // 4; sidx = torch.zeros(scap, dtype=torch.long, device=dev); sptr, scnt, n_restart, n_starts, sp_hist = 0, 0, 0, 0, []
    buf.update(c=torch.zeros(cap, dtype=torch.long, device=dev), d=torch.zeros(cap, DD, device=dev), l=torch.zeros(cap, device=dev), done=torch.zeros(cap, dtype=torch.bool, device=dev))
    cvec = torch.as_tensor(np.concatenate([e.cvec_np if MULTI else np.full(ENVS, e.ci) for e in envs]), device=dev); n, ptr, upd, log = 0, 0, 0, []; t0 = time.time(); sim_s = 0.0; ev_hist = []
    while upd < J.UPDATES:
        for e in envs:
            if MULTI:
                e.load_random(rng)
                n_restart += e.restart_from_archive(rng, BS_RESTART); n_starts += e.n
            else:
                e.load(rng.integers(e.N, size=ENVS))
        x = torch.cat([e.obs().view(e.n, COPIES, J.SD.DIM)[:, 0] for e in envs])
        for t in range(H):
            with torch.no_grad():
                d, _ = a_sample(perc(x), cvec); mv = J.move_from_d(x, d)
                cm = mv[:, None].repeat(1, COPIES, 1, 1); cm[..., :3] = cm[..., :3] - snip[torch.as_tensor(rng.integers(64, size=(E, COPIES)), device=dev)]
                ts = time.time()
                if FRAG:
                    for e in envs:
                        e.pre = e.fields_gpu()
                snaps = [e.snap_rows() for e in envs] if BS_RESTART > 0 else None
                X2, EV = step_all(envs, cm)
                kk_any = EV.any(2).sum(1); split = (kk_any > 0) & (kk_any < COPIES); sp_hist.append(float(split.float().mean()))
                if snaps is not None:
                    off_s = np.cumsum([0] + [e.n for e in envs])
                    for k_, e in enumerate(envs):
                        e.add_split(split[off_s[k_]:off_s[k_ + 1]], snaps[k_])
                l = frag_label(envs, cm) if FRAG else torch.where(EV.any(2).any(1), -1.0, 1.0)
                sim_s += time.time() - ts; ev_hist.append(float((l < 0).float().mean()))
                xx = perc(X2.flatten(0, 1)); cc = cvec.repeat_interleave(COPIES); da = torch.tanh(a_dist(xx, cc)[0])
                w = torch.minimum(Q(q1t, xx, cc, da), Q(q2t, xx, cc, da)).view(E, COPIES).argmin(1); x2 = X2[torch.arange(E, device=dev), w]
                ok = torch.isfinite(x).all(1) & torch.isfinite(x2).all(1) & torch.isfinite(d).all(1)   # guard (user 2026-11-18): drop transitions with
                if not bool(ok.all()):                                                                 # non-finite numbers (a simulator blow-up); a no-op otherwise
                    BAD[0] += int((~ok).sum()); print("dropped non-finite transitions:", int((~ok).sum()), "total", BAD[0], "update", upd, flush=True)
                Ek = int(ok.sum()); kk = torch.arange(ptr, ptr + Ek, device=dev) % cap
                buf["x"][kk], buf["x2"][kk], buf["c"][kk], buf["d"][kk], buf["l"][kk] = x[ok], x2[ok], cvec[ok], d[ok], l[ok]; buf["done"][kk] = t == H - 1
                buf["s"][kk] = split[ok]; ks = kk[split[ok]]
                if len(ks):
                    sidx[(torch.arange(len(ks), device=dev) + sptr) % scap] = ks; sptr = (sptr + len(ks)) % scap; scnt = min(scnt + len(ks), scap)
                ptr = (ptr + Ek) % cap; n = min(n + Ek, cap)
                ts = time.time()
                off = np.cumsum([0] + [e.n for e in envs])
                for k, e in enumerate(envs):
                    e.copy_from(w[off[k]:off[k + 1]])
                sim_s += time.time() - ts; x = x2
            for _ in range(UTD):
                gam = J.GAMMA_END - (J.GAMMA_END - 0.85) * 0.5 ** (upd // 2000)
                j = torch.as_tensor(rng.integers(0, n, batch), device=dev)
                if BS_REPLAY > 0 and scnt > 0:
                    nbs = int(round(batch * BS_REPLAY)); js = sidx[torch.as_tensor(rng.integers(0, scnt, nbs), device=dev)]
                    j[:nbs] = torch.where(buf["s"][js], js, j[:nbs])
                cb, db, lb, dn = (buf[q][j] for q in ("c", "d", "l", "done"))
                if TRAIN_GRAPH:                                 # same batch draws and perception draws as eager, then the recorded update
                    with torch.no_grad():
                        xb, x2b = perc(buf["x"][j]), perc(buf["x2"][j])
                    ins = (xb, x2b, cb, db, lb, dn, torch.full((), gam, device=dev))
                    if "g" not in G:
                        graph_build(ins)
                    for sv, v in zip(G["in"], ins):
                        sv.copy_(v)
                    G["g"].replay(); upd += 1
                    if upd % 100 == 0 and not bool(torch.isfinite(G["lq"])):
                        raise FloatingPointError(f"critic loss not finite at update {upd} (guard, user 2026-11-18)")
                    if upd in CKPTS:
                        torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, J.SACF.with_name(J.SACF.stem + f"_u{upd}.pt")); print("checkpoint", upd, flush=True)
                    if upd % 1000 == 0:
                        alpha = float(log_alpha.exp()); lq = G["lq"]
                        log.append({"update": upd, "gamma": round(gam, 4), "alpha": round(alpha, 4), "critic_loss": round(float(lq), 4), "l_fail_share_batch": round(float((lb < 0).float().mean()), 4),
                                    "unsafe_share_recent_steps": round(float(np.mean(ev_hist[-200:])), 4), "wall_s": round(time.time() - t0), "sim_s": round(sim_s), "graph": True,
                                    "split_share_recent_steps": round(float(np.mean(sp_hist[-200:])), 4), "restart_share": round(n_restart / max(n_starts, 1), 4), "split_rows_in_buffer": int(buf["s"][:n].sum())})
                        print(log[-1], flush=True)
                    continue
                alpha = float(log_alpha.exp())
                with torch.no_grad():
                    xb, x2b = perc(buf["x"][j]), perc(buf["x2"][j])
                    if J.DET_TARGET:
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
                if upd in CKPTS:
                    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, J.SACF.with_name(J.SACF.stem + f"_u{upd}.pt")); print("checkpoint", upd, flush=True)
                if upd % 1000 == 0:
                    log.append({"update": upd, "gamma": round(gam, 4), "alpha": round(alpha, 4), "critic_loss": round(float(lq), 4), "l_fail_share_batch": round(float((lb < 0).float().mean()), 4),
                                "unsafe_share_recent_steps": round(float(np.mean(ev_hist[-200:])), 4), "wall_s": round(time.time() - t0), "sim_s": round(sim_s),
                                "frag_fragile_any_all8": [round(float(np.mean([f[i] for f in FRAG_STATS[-200:]])), 4) for i in range(3)] if FRAG_STATS else None})
                    print(log[-1], flush=True)
    J.RES.mkdir(parents=True, exist_ok=True)
    if not all(bool(torch.isfinite(p_).all()) for m_ in (q1, q2, A) for p_ in m_.parameters()):
        raise FloatingPointError("critic has non-finite weights: not saved (guard, user 2026-11-18)")
    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, J.SACF); (J.RES / "sac_log.json").write_text(json.dumps(log, indent=1)); print("saved", J.SACF, flush=True)


if __name__ == "__main__":
    {"check": check, "train": train}[sys.argv[1]]()
