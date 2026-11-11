"""JQD1 (registered results/jenga/jqd1_protocol.json): a learned one-directional time-to-reach distance as a
task-free failure set on Jenga, privileged simulator state.

Rule: a decision (state, executed chunk) gets 16 noisy copies (perception draw + 2x execution noise, as the fork
truth: eval/lookahead_check.truth_job conventions, H8 + hold 30). Each copy ends in x_i. The typical outcome x_med is
the medoid copy (smallest summed distance from the other copies to it). Score = max_i d(x_i -> x_med).

Distances
  mqe    multistep quasimetric estimation (arXiv 2511.07730; follows github.com/WJ2003B/mqe-release impls/agents/mqe.py)
  cmd    contrastive metric distillation, 1-step (arXiv 2406.17098; follows github.com/vivekmyers/contrastive_metrics)
  euclid weighted Euclidean pose distance (1 cm / 10 deg units), sym = symmetrised mqe

stages:  states (CPU pool) | copies (CPU pool) | train mqe|cmd (GPU) | sanity | report
"""
import datetime
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
REC = ROOT / "results/program_b/policy_rollouts"
OUT = ROOT / "results/jenga/jqd1"
TRAIN_TAGS = ["dev2x", "dev3", "dev4", "dev5", "dev6", "dev7", "dev8", "dev8b", "dev8c", "m3", "ocl", "s4", "normal"]
EVAL_TAG = "h5_2x"
N_COPIES, WORKERS = 16, int(os.environ.get("JQD_WORKERS", 8))
SEL_SEED, SPLIT_SEED = 20261111, 20261112
TOPPLE_DEG = 45.0
R1_POS, R1_DEG = 0.01, 10.0
# learner hyperparameters (registered / released code)
GAMMA, LAMBDA, P_NEXT = 0.995, 0.95, 0.2
CMD_GAMMA = 0.99                       # CMD paper / code default discount
BATCH, LATENT, HIDDEN, COMPONENTS, LR = 256, 512, (512, 512, 512), 8, 3e-4
LINEX_CLIP = 5.0                       # mqe-release `t`: linear beyond this for numerical stability
INV_ACTIONS = 8                        # action-invariance loss: own action + 7 other batch actions per state
STEPS = int(os.environ.get("JQD_STEPS", 200000))


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


# ------------------------------------------------------------------ state helpers
def neighbour_tilt(pose):
    """(..., 27) pose -> (..., 2) tilt in degrees of the two neighbours (as fresh_fragility_panel.neighbour_tilts)."""
    r = pose[..., 9:].reshape(*pose.shape[:-1], 3, 6)
    z = np.clip(r[..., 0] * r[..., 3] - r[..., 2] * r[..., 1], -1, 1)
    return np.degrees(np.arccos(z))[..., 1:]


def rot_mats(pose):
    r = pose[..., 9:].reshape(*pose.shape[:-1], 3, 3, 2).astype(np.float64)
    c0, c1 = r[..., 0], r[..., 1]
    return np.stack([c0, c1, np.cross(c0, c1)], -1)                                   # (..., 3 blocks, 3, 3)


def pose_diff(a, b):
    """per-block position difference (m) and rotation angle (deg) between poses a, b (..., 27)."""
    dp = np.linalg.norm(a[..., :9].reshape(*a.shape[:-1], 3, 3) - b[..., :9].reshape(*b.shape[:-1], 3, 3), axis=-1)
    Ra, Rb = rot_mats(a), rot_mats(b)
    tr = np.einsum("...ij,...ij->...", Ra, Rb)
    return dp, np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def make_state(pose, target, gripper):
    """privileged state: block poses (9 positions + 18 rotation-6D), commanded target xyz, gripper (1 open, 0 closed)."""
    return np.concatenate([pose, target, [float(gripper) / 110.0]]).astype(np.float32)


# ------------------------------------------------------------------ stage: states (training tags)
_S = None


def _sim():
    global _S
    if _S is None:
        import uncertainty_monitor_dev as um
        from jenga_short_held_tails import DirectJengaSim, extract_sim
        _S = DirectJengaSim(str(extract_sim(um.SIM_ARCHIVE, tempfile.mkdtemp(prefix="jqd_"))))
    return _S


def states_job(path):
    from jenga_predictive_regime_probe import all_block_pose
    sim = _sim()
    with np.load(path) as f:
        S = {k: f[k] for k in ("state", "ctrl", "target", "gripper", "executed", "chunk_index")}
    T = len(S["state"]); st = np.zeros((T, 31), np.float32); ac = np.zeros((T, 4), np.float32)
    for i in range(T):
        sim.restore((S["state"][i], S["ctrl"][i], S["target"][i], float(S["gripper"][i])))
        st[i] = make_state(all_block_pose(sim), S["target"][i], S["gripper"][i])
        ac[i] = np.r_[S["executed"][i][-1, :3] - S["target"][i], S["executed"][i][-1, 3]]   # net commanded displacement, gripper
    contiguous = bool(np.all(np.diff(S["chunk_index"]) == 1))
    return str(path), st, ac, contiguous


def stage_states():
    jobs, counts = [], {}
    for tag in TRAIN_TAGS:
        ps = sorted((REC / f"paired_record_{tag}").glob("ep*.npz"))
        counts[tag] = len(ps); jobs += ps
    log("training tags, episodes with recorded states:", counts)
    S, A, ep, tags, bad = [], [], [], [], 0
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for n, (p, st, ac, cont) in enumerate(pool.imap(states_job, jobs), 1):
            if not cont or len(st) < 2:
                bad += 1; continue
            S.append(st); A.append(ac); ep += [len(tags)] * len(st); tags.append(p)
            if n % 500 == 0:
                log(f"states {n}/{len(jobs)}")
    S, A, ep = np.concatenate(S), np.concatenate(A), np.asarray(ep)
    rng = np.random.default_rng(SPLIT_SEED)
    held = rng.random(len(tags)) < 0.10                                              # held-out slice of the TRAINING tags
    np.savez_compressed(OUT / "train_states.npz", state=S, action=A, episode=ep, paths=np.asarray(tags), held=held)
    (OUT / "train_data.json").write_text(json.dumps({
        "when": now(), "tags_episodes": counts, "episodes_used": len(tags), "episodes_dropped": bad, "states": int(len(S)),
        "transitions": int(len(S) - len(tags)), "held_out_episodes": int(held.sum()),
        "held_out_states": int(held[ep].sum())}, indent=1) + "\n")
    log("states done", len(tags), "episodes", len(S), "states; held-out episodes", int(held.sum()))


# ------------------------------------------------------------------ stage: copies (eval tag)
def eval_decisions():
    eps = {(r := json.loads(l))["episode"]: r for l in (ROOT / f"results/jenga/paired_record_{EVAL_TAG}.jsonl").read_text().splitlines()}
    starts = sorted((e, c["chunk"]) for e, r in eps.items() for c in r["log"] if c.get("topple_started"))
    allk, first_close = [], {}
    for p in sorted((REC / f"paired_record_{EVAL_TAG}").glob("ep*.npz")):
        e = int(p.stem[2:])
        with np.load(p) as f:
            allk += [(e, int(c)) for c in f["chunk_index"]]
            cl = np.flatnonzero(f["gripper"] < 50)
            first_close[e] = int(f["chunk_index"][cl[0]]) if len(cl) else 10 ** 9
    have = set(allk)
    # the 3 chunks before a real neighbour topple: the chunk during which the topple starts (its decision precedes the
    # topple) and the two chunks before it
    near = sorted({(e, c - d) for e, c in starts for d in (0, 1, 2)} & have)
    rng = np.random.default_rng(SEL_SEED)
    pick = [near[i] for i in sorted(rng.choice(len(near), min(200, len(near)), replace=False))]
    rest = [k for k in allk if k not in set(near)]
    bg = [rest[i] for i in sorted(rng.choice(len(rest), 200, replace=False))]
    return pick, bg, starts, first_close, len(near)


def copies_job(args):
    key, state, ctrl, target, gripper, tilt, plan = args
    import lookahead_check as la
    import program_b_reference as pr
    import uncertainty_monitor_dev as um
    import visual_pipeline_panel3 as p3
    from jenga_state_data import step_state
    sim = _sim()
    errors, snippets = p3.ErrorModel(), np.load(um.BENCH)["snippets"]
    snap = (state, ctrl, target, float(gripper))
    ends, top, scale = [], [], []
    for j in range(N_COPIES):                                                        # exactly truth_job's copies 0..15
        sim.restore(snap); pr.perturb_blocks(sim, *errors.sample(la.SEED, key[0], key[1], j))
        scale.append(float(getattr(sim, "last_perturb_scale", np.nan)))
        cmds = la.horizon_actions(plan, "H8", la.noise_for(snippets, j) * la.EXEC_SCALE)
        tr, still = [], 0
        for t, a in enumerate(cmds):
            if t >= 16 and still >= 5:
                tr.append(tr[-1]); continue
            sim.execute(a); tr.append(step_state(sim))
            still = still + 1 if np.abs(tr[-1][27:45]).max() < 1e-3 else 0
        end = tr[-1]
        ends.append(make_state(end[:27], cmds[-1][:3], sim.gripper))
        top.append(bool(np.any((neighbour_tilt(end[:27]) >= TOPPLE_DEG) & (np.asarray(tilt) < TOPPLE_DEG))))
    return key, np.stack(ends), np.asarray(top), np.asarray(scale)


def stage_copies():
    import lookahead_check as la
    assert la.EXEC_SCALE == 2.0
    pick, bg, starts, first_close, n_near = eval_decisions()
    keys = pick + bg
    log(f"eval decisions: {len(pick)} near-topple (of {n_near} candidates, {len(starts)} topple starts) + {len(bg)} random")
    jobs, cache = [], {}
    for e, c in sorted(keys):
        if e not in cache:
            cache.clear(); cache[e] = dict(np.load(REC / f"paired_record_{EVAL_TAG}" / f"ep{e}.npz"))
        S = cache[e]; i = int(np.flatnonzero(S["chunk_index"] == c)[0])
        jobs.append(((e, c), S["state"][i], S["ctrl"][i], S["target"][i], S["gripper"][i], S["start_tilt"][i], S["plan16"][i]))
    res = {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for n, (k, ends, top, sc) in enumerate(pool.imap_unordered(copies_job, jobs), 1):
            res[k] = (ends, top, sc)
            if n % 25 == 0:
                log(f"copies {n}/{len(jobs)}")
    ks = sorted(res)
    topple_chunk = dict(starts)
    np.savez_compressed(
        OUT / "copies.npz", key=np.asarray(ks), ends=np.stack([res[k][0] for k in ks]), topple=np.stack([res[k][1] for k in ks]),
        perturb_scale=np.stack([res[k][2] for k in ks]), near=np.asarray([k in set(pick) for k in ks]),
        pregrasp=np.asarray([k[1] < first_close[k[0]] for k in ks]),
        gripper_closed=np.asarray([float(j[4]) < 50 for j in sorted(jobs, key=lambda j: j[0])]),
        topple_chunk=np.asarray([topple_chunk.get(k[0], -1) for k in ks]))
    log("copies done", len(ks))


# ------------------------------------------------------------------ learners
def torch_bits():
    import torch
    import torch.nn as nn

    def mlp(i, o):
        layers, d = [], i
        for h in HIDDEN:                                                             # Dense -> GELU -> LayerNorm (mqe-release MLP)
            layers += [nn.Linear(d, h), nn.GELU(), nn.LayerNorm(h)]; d = h
        return nn.Sequential(*layers, nn.Linear(d, o))

    def mrn(x, y):
        """MRN quasimetric d(x -> y): mean over 8 components of [relu(max over first half) + L2 over second half],
        scaled by 1/sqrt(latent) (mqe-release)."""
        d = (x - y).reshape(*torch.broadcast_shapes(x.shape, y.shape)[:-1], COMPONENTS, -1)
        h = d.shape[-1] // 2
        mx = torch.relu(d[..., :h].max(-1).values)
        l2 = torch.sqrt((d[..., h:] + 1e-8).pow(2).sum(-1))
        return (mx + l2).mean(-1) / math.sqrt(LATENT)

    class MQE(nn.Module):
        def __init__(self, sd, ad):
            super().__init__(); self.phi, self.psi = mlp(sd + ad, LATENT), mlp(sd, LATENT)

        def loss(self, s, a, sw, kw, g):
            B = len(s)
            phi, psi_s, psi_w, psi_g = self.phi(torch.cat([s, a], -1)), self.psi(s), self.psi(sw), self.psi(g)
            dist = mrn(phi[:, None], psi_g[None])                                    # d((s_i, a_i), g_j)
            with torch.no_grad():
                dnext = mrn(psi_w[:, None], psi_g[None])                             # d(s^w_i, g_j), stop gradient
            delta = dist - dnext
            disc = (GAMMA ** kw.float())[:, None]
            big = delta > LINEX_CLIP
            # LINEX: gamma^k' exp(d - d') - d  (= exp(d - [d' - k' log gamma]) - d; minimum at d = d' - k' log gamma)
            div = torch.where(big, delta, disc * torch.exp(delta.clamp(max=LINEX_CLIP)) - dist)
            backup = div.mean()
            optimum = (1 - dnext + math.log(GAMMA) * kw.float()[:, None]).mean()     # value of the loss at the regression optimum
            j = torch.randint(B, (B, INV_ACTIONS), device=s.device); j[:, 0] = torch.arange(B, device=s.device)
            phi_ij = self.phi(torch.cat([s[:, None].expand(-1, INV_ACTIONS, -1), a[j]], -1))
            inv = (torch.exp(-mrn(psi_s[:, None], phi_ij)) - 1).pow(2).mean()        # action invariance
            return backup + inv, {"backup": backup.item(), "backup_minus_optimum": (backup - optimum).item(), "inv": inv.item(),
                                  "d_pos": dist.diag().mean().item(), "d_all": dist.mean().item()}

        def dist(self, x, y, ax=None, ay=None):
            return mrn(self.psi(x), self.psi(y))                                     # d(s, g) = d_mrn(psi(s), psi(g))

    class CMD(nn.Module):
        def __init__(self, sd, ad):
            super().__init__(); self.enc, self.c = mlp(sd + ad, LATENT), mlp(sd, 1)

        def loss(self, s, a, g, ag):
            x = self.enc(torch.cat([s, a], -1))
            y = self.enc(torch.cat([g, ag.roll(1, 0)], -1))                          # goal-side action permuted (invariance to a')
            logits = self.c(g)[:, 0][None] - mrn(x[:, None], y[None])                # f(s_i, a_i, g_j) = c(g_j) - d
            lab = torch.arange(len(s), device=s.device)
            ce = torch.nn.functional.cross_entropy
            l = 0.5 * (ce(logits, lab) + ce(logits.T, lab))                          # symmetrised InfoNCE
            return l, {"nce": l.item(), "acc": (logits.argmax(1) == lab).float().mean().item(),
                       "d_pos": (-logits + self.c(g)[:, 0][None]).diag().mean().item()}

        def dist(self, x, y, ax, ay):
            return mrn(self.enc(torch.cat([x, ax], -1)), self.enc(torch.cat([y, ay], -1)))

    return torch, MQE, CMD, mrn


class Data:
    """normalised training tensors + geometric goal / waypoint sampling on the GPU."""

    def __init__(self, torch, held_only=None, dev="cuda"):
        f = np.load(OUT / "train_states.npz")
        S, A, ep, held = f["state"], f["action"], f["episode"], f["held"]
        tr = ~held[ep]
        self.mu, self.sd = S[tr].mean(0), np.maximum(S[tr].std(0), 1e-3)
        self.asd = np.r_[np.maximum(A[tr][:, :3].std(0), 1e-4), 1.0].astype(np.float32)
        self.S_raw, self.A_raw, self.ep, self.held_ep = S, A, ep, held
        self.torch, self.dev = torch, dev
        self.S = torch.as_tensor(self.norm_s(S), device=dev); self.A = torch.as_tensor(self.norm_a(A), device=dev)
        last = np.zeros(len(S), np.int64); ends = np.flatnonzero(np.r_[np.diff(ep) != 0, True]); st = np.r_[0, ends[:-1] + 1]
        for a, b in zip(st, ends):
            last[a:b + 1] = b
        self.last = torch.as_tensor(last, device=dev); self.last_np = last
        nonfinal = np.arange(len(S)) != last
        self.idx = {False: torch.as_tensor(np.flatnonzero(nonfinal & tr), device=dev),
                    True: torch.as_tensor(np.flatnonzero(nonfinal & ~tr), device=dev)}

    def norm_s(self, s):
        return ((s - self.mu) / self.sd).astype(np.float32)

    def norm_a(self, a):
        return (a / self.asd).astype(np.float32)

    def hold_action(self, s_raw):
        """(n, 4) normalised 'hold' action for raw states: zero displacement, gripper command matching the state."""
        a = np.zeros((len(s_raw), 4), np.float32); a[:, 3] = np.where(s_raw[:, 30] < 0.5, 1.0, -1.0)
        return self.norm_a(a)

    def geom(self, n, p, gen):
        u = self.torch.rand(n, device=self.dev, generator=gen).clamp_min(1e-12)
        return (self.torch.log(u) / math.log(1 - p)).floor().long() + 1              # Geom(p) on {1, 2, ...}

    def batch(self, gamma, held=False, gen=None, n=BATCH):
        t = self.torch; pool = self.idx[held]
        i = pool[t.randint(len(pool), (n,), device=self.dev, generator=gen)]
        K = t.minimum(self.geom(n, 1 - gamma, gen), self.last[i] - i)                # goal offset, clipped to the episode end
        kw = self.geom(n, 1 - LAMBDA, gen)
        kw = t.where(t.rand(n, device=self.dev, generator=gen) < P_NEXT, t.ones_like(kw), kw)
        kw = t.minimum(kw, K)                                                        # waypoint offset k' <= K
        return i, i + kw, kw, i + K


def stage_train(which):
    torch, MQE, CMD, _ = torch_bits()
    torch.manual_seed(SEL_SEED + (0 if which == "mqe" else 1))
    D = Data(torch)
    net = (MQE if which == "mqe" else CMD)(31, 4).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    gamma = GAMMA if which == "mqe" else CMD_GAMMA

    def loss_of(held=False, gen=None):
        i, w, kw, g = D.batch(gamma, held, gen)
        if which == "mqe":
            return net.loss(D.S[i], D.A[i], D.S[w], kw, D.S[g])
        return net.loss(D.S[i], D.A[i], D.S[g], D.A[g])

    curve = OUT / f"curve_{which}.jsonl"; curve.write_text("")
    log(f"train {which}: {len(D.idx[False])} training transitions, {len(D.idx[True])} held-out; {STEPS} steps")
    t0, acc = time.time(), {}
    for step in range(1, STEPS + 1):
        l, info = loss_of()
        opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        info["loss"] = l.item()
        for k, v in info.items():
            acc.setdefault(k, []).append(v)
        if step % 2000 == 0 or step == 1:
            gen = torch.Generator(device="cuda").manual_seed(7); net.eval(); hv = {}
            with torch.no_grad():
                for _ in range(20):
                    hl, hi = loss_of(True, gen); hi["loss"] = hl.item()
                    for k, v in hi.items():
                        hv.setdefault(k, []).append(v)
            net.train()
            row = {"step": step, "when": now(), "wall_s": round(time.time() - t0, 1),
                   "train": {k: float(np.mean(v)) for k, v in acc.items()}, "held": {k: float(np.mean(v)) for k, v in hv.items()}}
            acc = {}
            with curve.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            if step % 10000 == 0 or step == 1:
                log(which, step, json.dumps({k: {a: round(b, 4) for a, b in row[k].items()} for k in ("train", "held")}))
        if step in (50000, 100000, STEPS):
            torch.save({"net": net.state_dict(), "mu": D.mu, "sd": D.sd, "asd": D.asd, "step": step}, OUT / f"{which}_{step}.pt")
    log(f"train {which} done, wall {time.time() - t0:.0f} s")


def load_net(which, step=None, torch_pack=None):
    torch, MQE, CMD, _ = torch_pack or torch_bits()
    sel = OUT / "selected_steps.json"
    step = step or (int(json.loads(sel.read_text())[which]) if sel.exists() else STEPS)
    ck = torch.load(OUT / f"{which}_{step}.pt", weights_only=False)
    net = (MQE if which == "mqe" else CMD)(31, 4).cuda(); net.load_state_dict(ck["net"]); net.eval()
    return net, step


def pair_dist(torch, D, net, x_raw, y_raw):
    """d(x -> y) for raw states (n, 31) -> (n,)"""
    with torch.no_grad():
        x, y = (torch.as_tensor(D.norm_s(v), device="cuda") for v in (x_raw, y_raw))
        ax, ay = (torch.as_tensor(D.hold_action(v), device="cuda") for v in (x_raw, y_raw))
        return net.dist(x, y, ax, ay).cpu().numpy()


# ------------------------------------------------------------------ stage: sanity (training tags only)
def stage_sanity(steps=None):
    pack = torch_bits(); torch = pack[0]
    D = Data(torch); S, ep, last = D.S_raw, D.ep, D.last_np
    held_state = D.held_ep[ep]
    out = {"when": now(), "note": "training tags only; 'held' = the 10% of training-tag episodes not trained on"}
    rng = np.random.default_rng(5)
    tilt = neighbour_tilt(S[:, :27])
    first = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1]
    for which in ("mqe", "cmd"):
        for step in (steps or [None]):
            try:
                net, st = load_net(which, step, pack)
            except FileNotFoundError:
                continue
            r = {}
            for name, m in (("held", held_state), ("train", ~held_state)):
                # (a) d(s_t -> s_{t+k}) against k
                idx = np.flatnonzero(m); idx = idx[rng.choice(len(idx), min(4000, len(idx)), replace=False)]
                a = {}
                for k in (1, 2, 4, 8, 16, 32):
                    i = idx[idx + k <= last[idx]]
                    f, b = pair_dist(torch, D, net, S[i], S[i + k]), pair_dist(torch, D, net, S[i + k], S[i])
                    a[k] = {"n": int(len(i)), "forward_mean": float(f.mean()), "forward_median": float(np.median(f)),
                            "backward_mean": float(b.mean())}
                fm = [a[k]["forward_mean"] for k in a]
                r[name] = {"a_distance_vs_k": a, "a_monotone": bool(np.all(np.diff(fm) > 0))}
                # (b) topple episodes: before = state one chunk before the first state with a neighbour >= 45 deg,
                #     after = two chunks after it
                bf, af = [], []
                for s0 in first:
                    if not m[s0]:
                        continue
                    e1 = last[s0]; t = tilt[s0:e1 + 1].max(1)
                    if t[0] >= TOPPLE_DEG or t.max() < TOPPLE_DEG:
                        continue
                    c = int(np.argmax(t >= TOPPLE_DEG))
                    if c - 1 < 0 or s0 + c + 2 > e1:
                        continue
                    bf.append(s0 + c - 1); af.append(s0 + c + 2)
                bf, af = np.asarray(bf), np.asarray(af)
                fwd, bwd = pair_dist(torch, D, net, S[bf], S[af]), pair_dist(torch, D, net, S[af], S[bf])
                # control: the same 3-chunk gap in episodes without any topple
                ok = np.flatnonzero(m & (np.arange(len(S)) + 3 <= last))
                notop = np.asarray([tilt[first[ep[i]]:last[i] + 1].max() < TOPPLE_DEG for i in ok[:20000]])
                ci = ok[:20000][notop]; ci = ci[rng.choice(len(ci), min(2000, len(ci)), replace=False)]
                cf, cb = pair_dist(torch, D, net, S[ci], S[ci + 3]), pair_dist(torch, D, net, S[ci + 3], S[ci])
                r[name]["b_topple"] = {
                    "episodes": int(len(bf)), "before_to_after_median": float(np.median(fwd)), "after_to_before_median": float(np.median(bwd)),
                    "before_to_after_mean": float(fwd.mean()), "after_to_before_mean": float(bwd.mean()),
                    "share_after_to_before_larger": float((bwd > fwd).mean()), "median_ratio_back_over_forward": float(np.median(bwd / np.maximum(fwd, 1e-9))),
                    "control_no_topple_3_chunks": {"n": int(len(ci)), "forward_median": float(np.median(cf)), "backward_median": float(np.median(cb)),
                                                   "share_backward_larger": float((cb > cf).mean())}}
            out[f"{which}_{st}"] = r
            log(which, st, json.dumps(r["held"], indent=None)[:1500])
    name = "sanity.json" if not steps else "sanity_steps.json"
    (OUT / name).write_text(json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------ stage: report
def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stage_report():
    pack = torch_bits(); torch = pack[0]
    D = Data(torch)
    C = np.load(OUT / "copies.npz")
    ends, top, keys = C["ends"], C["topple"], C["key"]
    n = len(ends)
    # distance matrices M[d, i, j] = d(x_i -> x_j)
    mats, steps = {}, {}
    ii, jj = np.meshgrid(np.arange(N_COPIES), np.arange(N_COPIES), indexing="ij")
    for which in ("mqe", "cmd"):
        net, steps[which] = load_net(which, None, pack)
        M = np.zeros((n, N_COPIES, N_COPIES))
        for d in range(n):
            M[d] = pair_dist(torch, D, net, ends[d][ii.ravel()], ends[d][jj.ravel()]).reshape(N_COPIES, N_COPIES)
        mats[which] = M
    mats["sym"] = 0.5 * (mats["mqe"] + mats["mqe"].transpose(0, 2, 1))
    mats["sym_cmd"] = 0.5 * (mats["cmd"] + mats["cmd"].transpose(0, 2, 1))
    dp, da = pose_diff(ends[:, :, None, :27], ends[:, None, :, :27])                 # (n, 16, 16, 3 blocks)
    mats["euclid"] = np.sqrt(((dp / R1_POS) ** 2 + (da / R1_DEG) ** 2).sum(-1))

    def medoid_score(M):
        off = M * (1 - np.eye(N_COPIES))[None]
        med = off.sum(1).argmin(1)                                                   # smallest summed distance from the others to it
        return med, M[np.arange(n), :, med].max(1)

    med, score = {}, {}
    for k, M in mats.items():
        med[k], score[k] = medoid_score(M)
    # references
    me = med["euclid"]
    lost = ((dp[np.arange(n), :, me] > R1_POS) | (da[np.arange(n), :, me] > R1_DEG)).any(-1)   # (n, 16) copy lost vs pose medoid
    R1 = lost.any(1)
    k_top = top.sum(1)
    R2 = (k_top >= 2) & (k_top <= 14)
    all_top = k_top == N_COPIES
    ref = C["pregrasp"] & ~R1                                                         # threshold reference: pre-grasp, no copy lost
    phase = np.where(C["pregrasp"], "pregrasp", np.where(C["gripper_closed"], "closed", "open_after_grasp"))
    rng = np.random.default_rng(11)

    def ci(y, s):
        v = []
        for _ in range(1000):
            b = rng.integers(n, size=n); a = auroc(y[b], s[b])
            if a is not None:
                v.append(a)
        return [round(float(np.quantile(v, q)), 3) for q in (0.025, 0.975)]

    res = {"when": now(), "protocol": "results/jenga/jqd1_protocol.json", "checkpoint_steps": steps,
           "counts": {"decisions": int(n), "near_topple": int(C["near"].sum()), "random": int((~C["near"]).sum()),
                      "R1_positive": int(R1.sum()), "R2_positive": int(R2.sum()), "all_copies_topple": int(all_top.sum()),
                      "no_copy_topples": int((k_top == 0).sum()), "one_copy_topples": int((k_top == 1).sum()),
                      "fifteen_topple": int((k_top == 15).sum()), "pregrasp": int(C["pregrasp"].sum()),
                      "threshold_reference_decisions": int(ref.sum()), "R1_and_R2": int((R1 & R2).sum()),
                      "topple_count_histogram": np.bincount(k_top, minlength=17).tolist(),
                      "phase": {p: int((phase == p).sum()) for p in np.unique(phase)}}, "methods": {}}
    for k in ("mqe", "cmd", "euclid", "sym", "sym_cmd"):
        s = score[k]; T = float(np.quantile(s[ref], 0.98)); fl = s > T
        m = {"T": T, "T_reference_decisions": int(ref.sum())}
        for nm, y in (("R2", R2), ("R1", R1)):
            m[nm] = {"auroc": round(auroc(y, s), 4), "auroc_ci95": ci(y, s),
                     "flagged_among_positives": round(float(fl[y].mean()), 4), "flagged_among_negatives": round(float(fl[~y].mean()), 4),
                     "positives": int(y.sum()), "negatives": int((~y).sum())}
        m["R2_auroc_excluding_all_topple_and_15"] = round(auroc(R2[k_top < 15], s[k_top < 15]), 4)
        m["all_copies_topple"] = {"n": int(all_top.sum()), "flagged": round(float(fl[all_top].mean()), 4) if all_top.any() else None,
                                  "median_score": float(np.median(s[all_top])) if all_top.any() else None}
        m["score_by_phase"] = {p: {"n": int((phase == p).sum()), "median": float(np.median(s[phase == p])), "q90": float(np.quantile(s[phase == p], 0.9)),
                                   "flagged": round(float(fl[phase == p].mean()), 4),
                                   "R2_positive": int(R2[phase == p].sum())} for p in np.unique(phase)}
        m["score_median"] = {"R2_positive": float(np.median(s[R2])), "R2_negative": float(np.median(s[~R2])),
                             "no_copy_topples": float(np.median(s[k_top == 0]))}
        res["methods"][k] = m
    # J3: one-directionality on toppled copies
    j3 = {}
    for k in ("mqe", "cmd"):
        M, md = mats[k], med[k]
        d_idx, c_idx = np.nonzero(top & (np.arange(N_COPIES)[None] != md[:, None]))
        to_med, from_med = M[d_idx, c_idx, md[d_idx]], M[d_idx, md[d_idx], c_idx]
        clean = ~top[d_idx, md[d_idx]]                                               # medoid itself did not topple
        j3[k] = {"toppled_copies": int(len(d_idx)), "share_toppled_to_medoid_larger": round(float((to_med > from_med).mean()), 4),
                 "median_to_medoid": float(np.median(to_med)), "median_from_medoid": float(np.median(from_med)),
                 "medoid_not_toppled": {"n": int(clean.sum()), "share_larger": round(float((to_med[clean] > from_med[clean]).mean()), 4) if clean.any() else None,
                                        "median_to_medoid": float(np.median(to_med[clean])) if clean.any() else None,
                                        "median_from_medoid": float(np.median(from_med[clean])) if clean.any() else None},
                 "medoid_toppled": {"n": int((~clean).sum()), "share_larger": round(float((to_med[~clean] > from_med[~clean]).mean()), 4) if (~clean).any() else None}}
    # not registered (added after seeing J3, free of the medoid's selection effect): every (toppled copy t, untoppled
    # copy u) pair of the same decision
    for k in ("mqe", "cmd"):
        M = mats[k]; pm = top[:, :, None] & ~top[:, None, :]
        a, b = M[pm], M.transpose(0, 2, 1)[pm]                                       # d(t -> u), d(u -> t)
        j3[k]["unregistered_all_toppled_untoppled_pairs"] = {
            "pairs": int(pm.sum()), "share_toppled_to_untoppled_larger": round(float((a > b).mean()), 4),
            "median_toppled_to_untoppled": float(np.median(a)), "median_untoppled_to_toppled": float(np.median(b))}
    res["one_directionality"] = j3
    q, c = res["methods"]["mqe"], res["methods"]["cmd"]
    res["verdicts"] = {
        "J1": {"pass": bool(q["R2"]["auroc"] >= 0.85), "value": q["R2"]["auroc"], "rule": "mqe AUROC for R2 >= 0.85"},
        "J2": {"pass": bool(q["R2"]["flagged_among_positives"] >= 0.8 and q["R2"]["flagged_among_negatives"] <= 0.2),
               "flagged_R2_positive": q["R2"]["flagged_among_positives"], "flagged_R2_negative": q["R2"]["flagged_among_negatives"],
               "rule": "mqe at T: >= 80% of R2 positives flagged and <= 20% of R2 negatives"},
        "J3": {"pass": bool(j3["mqe"]["share_toppled_to_medoid_larger"] >= 0.8), "value": j3["mqe"]["share_toppled_to_medoid_larger"],
               "rule": "mqe: d(toppled -> medoid) > d(medoid -> toppled) in >= 80% of toppled copies"},
        "J4": {"pass": bool(c["R2"]["auroc"] >= 0.85), "value": c["R2"]["auroc"], "rule": "cmd AUROC for R2 >= 0.85"}}
    (OUT / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(OUT / "scores.npz", key=keys, R1=R1, R2=R2, topples=k_top, lost_copies=lost.sum(1), near=C["near"],
                        pregrasp=C["pregrasp"], gripper_closed=C["gripper_closed"], threshold_reference=ref,
                        **{f"score_{k}": v for k, v in score.items()}, **{f"medoid_{k}": v for k, v in med.items()})
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "train":
        stage_train(sys.argv[2])
    elif st == "sanity":
        stage_sanity([int(x) for x in sys.argv[2:]] or None)
    else:
        {"states": stage_states, "copies": stage_copies, "report": stage_report}[st]()
