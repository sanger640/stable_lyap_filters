"""The Jenga filter (lfc000-style always-on gradient edit through the world model + value) on the varied pick-and-place scenes
(results/pnp/pnp_protocol.json jenga_filter_vary; user 2026-11-14: run it, no 1 cm limit).
  world model  model_PNP retrained on the varied play data (results/program_b/pnp_vary/model)
  margin       the varied-scene chunk margin m(z, g, chunk, shift) (Warp re-plan labels, taxonomy v1; the 5 cm one when JF_WIDE=1)
  value        V(z, g) by fitted value iteration through the world model on the varied play decisions:
               V = max over 8 chunk shifts (none + 7 random within the margin's range) of [(1 - 0.8) m + 0.8 min(m, V(z', g'))]
               JF_BLIND=1: the value's image features zeroed (blind control; margin and world model unchanged)
  filter       every 0.4 s (each world-model step) inside the chunk: z = latent of the current image; the remaining planned commands R;
               imagine R + delta through the world model under 8 noisy executions; Q = soft-min over them of V at the chunk's end;
               pass if Q >= (1 - gamma) V(z, g); else gradient ascent on Q - 1e-3 |delta / 1 cm|^2 over delta (xyz of every remaining
               command, NO bound), first passing iterate or the best; no fallback. gamma: the check fails on 7.4% of the driver's own
               chunks on the held-out play episodes (label-free).
usage: PNP_VARY=1 PNP_VIEWS=current [JF_WIDE=1] [JF_BLIND=1] python3 eval/pnp_jf.py <value | calib | gates | run tag seed0 n [w] | compare p f name>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_vary as PV  # noqa: E402  (sets the varied-scene margin file and pnp_views' filter)
import pnp_views as PVW  # noqa: E402
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402
import pnp_tax as T_  # noqa: E402

WIDE, BLIND = os.environ.get("JF_WIDE") == "1", os.environ.get("JF_BLIND") == "1"
if WIDE:                                           # the 5 cm margin: its shift input is scaled by 5 cm
    C1.MARGIN, C1.D_SCALE = W.V1 / "lsf" / "margin_vary_current_wide.pt", 0.05
CAND = 0.05 if WIDE else 0.015
WM_FILE = ROOT / "results/program_b/pnp_vary/model/model_PNP.pt"
TAG = "jf" + ("_wide" if WIDE else "") + ("_blindV" if BLIND else "") + ("_fit" if os.environ.get("JF_VALUE", "sac") == "fit" else "")
VALUE = W.V1 / "lsf" / f"value_{TAG}.pt"
GV, NOISE_N, TARGET_SHARE, SEED, VAL_FROM = 0.8, 8, 0.074, 20261114, 110180
W.RES = PVW.BASE_RES / "jf" / TAG; W.RES.mkdir(parents=True, exist_ok=True)


def world_model():
    import step3_world_model as wm
    mdl = wm.WorldModel.load(WM_FILE); mdl.net.eval()
    for q in mdl.net.parameters():
        q.requires_grad_(False)
    return mdl


def roll(mdl, z, cmds):
    """z (B, 28, 28, 8), cmds (B, 2n, 4) absolute commands -> latent after n deterministic world-model steps"""
    import torch
    for j in range(cmds.shape[1] // 2):
        a = mdl._act(cmds[:, 2 * j:2 * j + 2].reshape(len(z), 8))
        z = z + mdl.net(z, torch.zeros_like(z), a, torch.zeros(len(z), device=z.device)) * mdl.stats.res_std
    return z


def vnet():
    import torch
    from torch import nn

    class V(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())
            self.m = nn.Sequential(nn.Linear(1024 + 4, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def forward(self, z, g):
            h = self.c(z.float().permute(0, 3, 1, 2)) * (0.0 if BLIND else 1.0)
            return torch.tanh(self.m(torch.cat([h, g], 1))).squeeze(1)
    return V()


def load_margin(dev="cuda"):
    import torch
    m = PVW.net(1).to(dev); m.load_state_dict(torch.load(C1.MARGIN, map_location=dev)["state"]); m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def value(sweeps=40, steps=200):
    import copy
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(SEED); mdl = world_model(); M = load_margin(); D = PV.table("playv"); n = len(D["ep"])
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    Z, G, CH = T(D["z"]), T(D["g"]), T(D["chunk"])
    Dl = rng.uniform(-CAND, CAND, (n, 8, 3)).astype(np.float32); Dl[:, 0] = 0; Dl = T(Dl)
    Mm = torch.zeros(n, 8, device=dev); Zn = torch.zeros(n, 8, 28, 28, 8, device=dev, dtype=torch.float16); Gn = torch.zeros(n, 8, 4, device=dev)
    with torch.no_grad():
        for b in range(0, n, 250):
            s = slice(b, b + 250)
            for c in range(8):
                ch = torch.cat([CH[s][:, :, :3] + Dl[s, c][:, None], CH[s][:, :, 3:]], 2)
                Mm[s, c] = M([Z[s]], G[s], CH[s], Dl[s, c]); Zn[s, c] = roll(mdl, Z[s], ch).half(); Gn[s, c] = ch[:, -1]
    val = D["ep"] >= VAL_FROM; tr = torch.as_tensor(np.flatnonzero(~val), device=dev); Vn = vnet().to(dev); opt = torch.optim.AdamW(Vn.parameters(), 3e-4, weight_decay=1e-4); Vt = None

    def targets(Vt):
        with torch.no_grad():
            vn = torch.ones(n, 8, device=dev) if Vt is None else torch.cat([Vt(Zn[b:b + 500].flatten(0, 1).float(), Gn[b:b + 500].flatten(0, 1)).view(-1, 8) for b in range(0, n, 500)])
            return ((1 - GV) * Mm + GV * torch.minimum(Mm, vn)).max(1).values
    for sw in range(sweeps):
        y = targets(Vt); Vn.train()
        for _ in range(steps):
            i = tr[torch.randint(len(tr), (512,), device=dev)]; loss = ((Vn(Z[i], G[i]) - y[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        Vn.eval(); Vt = copy.deepcopy(Vn)
    with torch.no_grad():
        pv = torch.cat([Vn(Z[b:b + 1000], G[b:b + 1000]) for b in range(0, n, 1000)]).cpu().numpy()
    y = targets(Vt).cpu().numpy(); ph = D["phase"]
    out = {"time": W.now(), "tag": TAG, "decisions": n, "candidate_range_m": CAND, "val_mse": round(float(((pv - y)[val] ** 2).mean()), 4), "share_V_below0": round(float((pv < 0).mean()), 4),
           "V_below0_by_phase": {p: round(float((pv[ph == p] < 0).mean()), 3) for p in P.PHASES if (ph == p).any()}}
    torch.save({"state": {k: v.cpu() for k, v in Vn.state_dict().items()}}, VALUE); (W.RES / "value.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


class FilterJF:
    def __init__(self, dev="cuda", gamma=None):
        import torch
        import uncertainty_monitor_dev as um
        self.t, self.dev = torch, dev; self.mdl = world_model(); self.V = vnet().to(dev); self.V.load_state_dict(torch.load(VALUE, map_location=dev)["state"]); self.V.eval()
        for q in self.V.parameters():
            q.requires_grad_(False)
        self.snip = np.load(um.BENCH)["snippets"]; self.rng = np.random.default_rng(SEED)
        cf = W.RES / "calib.json"; self.gamma = gamma if gamma is not None else (json.loads(cf.read_text())["gamma"] if cf.exists() else 0.5)

    def noise(self, n):
        import lookahead_check as la
        return self.t.as_tensor(np.stack([la.noise_for(self.snip, int(self.rng.integers(64)))[:n] * W.NOISE for _ in range(NOISE_N)]), dtype=self.t.float32, device=self.dev)

    def q(self, z, R, delta, nz):
        """z (1, 28, 28, 8), R (n, 4) remaining commands (n even), delta (n, 3), nz (NOISE_N, n, 3) -> soft-min over noise of V at the end"""
        t = self.t; cmd = t.cat([R[:, :3] + delta, R[:, 3:]], 1); ex = cmd[None].repeat(NOISE_N, 1, 1).clone(); ex[:, :, :3] = ex[:, :, :3] - nz
        ze = roll(self.mdl, z.expand(NOISE_N, -1, -1, -1), ex); v = self.V(ze, cmd[-1][None].expand(NOISE_N, -1))
        return -0.05 * (t.logsumexp(-v / 0.05, 0) - np.log(NOISE_N))

    def step(self, z, g, R, iters=30):
        """one check: z latent now, g (4,) target + gripper now, R (n, 4) remaining planned commands -> (R to execute, info)"""
        t = self.t; z = t.as_tensor(np.asarray(z)[None], dtype=t.float32, device=self.dev); Rt = t.as_tensor(np.asarray(R, np.float32), device=self.dev)
        nz = self.noise(len(R))
        with t.no_grad():
            vnow = float(self.V(z, t.as_tensor(np.asarray(g, np.float32)[None], device=self.dev))); thr = (1 - self.gamma) * vnow
            q0 = float(self.q(z, Rt, t.zeros(len(R), 3, device=self.dev), nz))
        info = {"vnow": round(vnow, 4), "q0": round(q0, 4), "thr": round(thr, 4)}
        if q0 >= thr:
            return R, dict(info, edited=False, q1=round(q0, 4), edit_mm=0.0)
        x = t.zeros(len(R), 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=2e-3); best = (q0, np.zeros((len(R), 3), np.float32))
        for _ in range(iters):
            q = self.q(z, Rt, x, nz); v = float(q)
            if v > best[0]:
                best = (v, x.detach().cpu().numpy().copy())
            if v >= thr:
                break
            loss = -q + 1e-3 * ((x / 0.01) ** 2).sum(); opt.zero_grad(); loss.backward(); opt.step()
        if best[0] <= q0:
            return R, dict(info, edited=False, q1=round(q0, 4), edit_mm=0.0)
        out = np.asarray(R, np.float32).copy(); out[:, :3] += best[1]
        return out, dict(info, edited=True, q1=round(best[0], 4), passed=bool(best[0] >= thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2))


class Monitor:
    def __init__(self):
        self.lat = W.Latent(); self.F = FilterJF(); self.rend = {}

    def z(self, sim):
        import mujoco
        if sim.config not in self.rend:
            self.rend[sim.config] = mujoco.Renderer(sim.model, height=384, width=384); self.cam = P.camera(mujoco)
        r = self.rend[sim.config]; r.update_scene(sim.data, camera=self.cam); return np.asarray(self.lat(r.render().copy()[None])[0], np.float32)


def episode(config, seed, M=None, settle=20):
    """pnp_task.run_episode's loop and noise stream; with M a check every world-model step (2 commands) on the remaining chunk"""
    import time
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    if M is not None:
        M.F.rng = np.random.default_rng([SEED, P.CONFIGS.index(config), int(seed)])
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if M is not None and j % 2 == 0:
                R, info = M.F.step(M.z(sim), P.hold_action(sim), chunk[j:]); row["checks"].append(info)
                if info["edited"]:
                    chunk[j:] = R.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"FilterJF:{TAG}", "log": log}


# ------------------------------------------------------------------------------------------------ SAC value, as Jenga (2026-11-14, user)
RAND = W.V1 / "labels_vary_play_rand"
MARGIN_SAC = W.V1 / "lsf" / "margin_jf_sac.pt"
SAC_FILE = W.V1 / "lsf" / f"value_{TAG}_sac.pt"
DD, MAX_STEP, HORIZON, ALEA, UPDATES = 24, 0.01, 8, 8, int(os.environ.get("JF_UPDATES", 60000))


def margin_sac(epochs=40):
    """the failure margin for SAC: m(z, g, chunk, shift) trained on the driver's chunk + 5 shifts (5 cm labels), 3 random chunks per
    state (random-move labels), and hold; target tanh(1.5 - 16 r), taxonomy v1, re-plan error model"""
    import torch
    D = PV.table("playv"); zi, G, C, Dd, R, E = [], [], [], [], [], []
    for n in range(len(D["ep"])):
        key = (int(D["ep"][n]), P.CONFIGS[D["config"][n]], int(D["k"][n])); g = D["g"][n].astype(np.float32)
        Lw = np.load(W.V1 / "labels_vary_play_wide" / C1.label_file(key).name); ch = Lw["chunk"].astype(np.float32)
        for d, rr in zip(Lw["d"], T_.unsafe_share(Lw)):
            zi.append(n); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(key[0])
        Lr = np.load(RAND / C1.label_file(key).name); rr = T_.unsafe_share(Lr)
        for j, mv in enumerate(Lr["moves"]):
            zi.append(n); G.append(g); C.append(mv.astype(np.float32)); Dd.append(np.zeros(3, np.float32)); R.append(rr[1 + j]); E.append(key[0])
        zi.append(n); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(key[0])
    zi, R, E = np.array(zi), np.array(R, np.float32), np.array(E); tgt = np.tanh(1.5 - 16 * R); val = E >= VAL_FROM
    dev = "cuda"; torch.manual_seed(0); m = PVW.net(1).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    Tt_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); Zt = torch.as_tensor(D["z"], device=dev); zit = torch.as_tensor(zi, device=dev)
    Gt, Ct, Dt, Tt = Tt_(np.stack(G)), Tt_(np.stack(C)), Tt_(np.stack(Dd)), Tt_(tgt); tr, va = np.flatnonzero(~val), np.flatnonzero(val); f = lambda i: m([Zt[zit[i]]], Gt[i], Ct[i], Dt[i])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 256 + 1)); best = (1e9, None, None)
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 256):
            i = torch.as_tensor(perm[b:b + 256], device=dev); loss = ((f(i) - Tt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            pv = torch.cat([f(i) for i in torch.as_tensor(va, device=dev).split(1024)]).cpu().numpy()
        mse = float(((pv - tgt[va]) ** 2).mean())
        if mse < best[0]:
            best = (mse, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, pv)
    out = {"time": W.now(), "rows": int(len(R)), "unsafe_share": round(float((R >= 2 / 16).mean()), 4), "val_auroc_unsafe": W.auroc(R[va] >= 2 / 16, -best[2]), "best_val_mse": round(best[0], 4)}
    torch.save({"state": best[1]}, MARGIN_SAC); (W.RES / "margin_sac.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def sac_nets():
    """Jenga's UNISafe-style SAC nets (lsf.sac_nets) with a chunk action: 8 commands x xyz (24 numbers), each step <= MAX_STEP"""
    import torch
    from torch import nn

    def mlp(i, o, h=512, n=3):
        layers, d = [], i
        for _ in range(n):
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        return nn.Sequential(*layers, nn.Linear(d, o))

    def Trunk():
        return nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())

    def feat(t, z):
        return t(z.float().permute(0, 3, 1, 2)) * (0.0 if BLIND else 1.0)

    class QNet(nn.Module):
        def __init__(self):
            super().__init__(); self.t = Trunk(); self.m = mlp(1024 + 4 + DD, 1)

        def forward(self, z, g, d):
            return self.m(torch.cat([feat(self.t, z), g, d], 1)).squeeze(1)

    class SACActor(nn.Module):
        def __init__(self):
            super().__init__(); self.t = Trunk(); self.m = mlp(1024 + 4, 2 * DD)

        def dist(self, z, g):
            mu, ls = self.m(torch.cat([feat(self.t, z), g], 1)).chunk(2, 1); return mu, ls.clamp(-5, 2)

        def sample(self, z, g):
            mu, ls = self.dist(z, g); u = mu + ls.exp() * torch.randn_like(mu); d = torch.tanh(u)
            return d, (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.9189385).sum(1) - torch.log(1 - d.pow(2) + 1e-6).sum(1)

        def mean(self, z, g):
            return torch.tanh(self.dist(z, g)[0])
    return QNet, SACActor


def chunk_from_d(g, d):
    """normalised action (B, 24) from the current target g (B, 4) -> absolute chunk (B, 8, 4), gripper held"""
    import torch
    xyz = g[:, None, :3] + torch.cumsum(d.view(-1, 8, 3) * MAX_STEP, 1)
    return torch.cat([xyz, g[:, None, 3:].expand(-1, 8, 1)], 2)


def d_from_chunk(g, ch):
    """inverse of chunk_from_d (clipped to the actor's range): absolute chunk (B, 8, 4) -> (B, 24)"""
    import torch
    steps = torch.diff(torch.cat([g[:, None, :3], ch[:, :, :3]], 1), dim=1) / MAX_STEP
    return steps.clamp(-1, 1).reshape(len(g), DD)


def sac():
    """Jenga's stage_sac recipe (eval/lsf.py) in the retrained world model's imagination, chunk actions: margin l = the failure
    margin of THIS transition's action (LSF_MARGIN_MODE=irr, no uncertainty term), ALEA = 8 noisy executions per imagined step,
    keep the worst (lowest target value), twin critics, entropy term, learned alpha (target entropy -24), gamma 0.85 -> 0.9999
    (period 4000 updates, decay 0.95), episodes of 8 chunks truncated as terminal, lr 1e-4, tau 0.005, 4 updates per step"""
    import copy
    import lookahead_check as la
    import torch
    import uncertainty_monitor_dev as um
    dev = "cuda"; torch.manual_seed(SEED); rng = np.random.default_rng(SEED); mdl = world_model(); QNet, SACActor = sac_nets()
    M = PVW.net(1).to(dev); M.load_state_dict(torch.load(MARGIN_SAC, map_location=dev)["state"]); M.eval()
    for q in M.parameters():
        q.requires_grad_(False)
    q1, q2, A = QNet().to(dev), QNet().to(dev), SACActor().to(dev); q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4); oa = torch.optim.Adam(A.parameters(), lr=1e-4)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True); oal = torch.optim.Adam([log_alpha], lr=1e-4)
    D = PV.table("playv"); tr = np.flatnonzero(D["ep"] < VAL_FROM); R_z, R_g = D["z"][tr], D["g"][tr].astype(np.float32)
    snip = torch.as_tensor(np.stack([la.noise_for(np.load(um.BENCH)["snippets"], j)[:8] for j in range(64)]) * W.NOISE, dtype=torch.float32, device=dev)
    cap, envs, batch = 300_000, 256, 512
    buf = {"z": torch.zeros(cap, 28, 28, 8, dtype=torch.float16, device=dev), "g": torch.zeros(cap, 4, device=dev), "d": torch.zeros(cap, DD, device=dev),
           "z2": torch.zeros(cap, 28, 28, 8, dtype=torch.float16, device=dev), "g2": torch.zeros(cap, 4, device=dev), "l": torch.zeros(cap, device=dev), "done": torch.zeros(cap, dtype=torch.bool, device=dev)}
    n, ptr, upd, log = 0, 0, 0, []
    zero3 = torch.zeros(envs, 3, device=dev)
    while upd < UPDATES:
        i = rng.choice(len(R_z), envs); z = torch.as_tensor(R_z[i], device=dev).float(); g = torch.as_tensor(R_g[i], device=dev)
        for t in range(HORIZON):
            with torch.no_grad():
                d, _ = A.sample(z, g); ch = chunk_from_d(g, d); l = M([z], g, ch, zero3); g2 = ch[:, -1]
                nz = snip[torch.as_tensor(rng.integers(64, size=(ALEA, envs)), device=dev)]                    # (ALEA, envs, 8, 3)
                ex = ch[None].repeat(ALEA, 1, 1, 1).clone(); ex[..., :3] = ex[..., :3] - nz
                zz = roll(mdl, z.repeat(ALEA, 1, 1, 1), ex.flatten(0, 1)).view(ALEA, envs, 28, 28, 8)
                da = A.mean(zz.flatten(0, 1), g2.repeat(ALEA, 1)); vv = torch.minimum(q1t(zz.flatten(0, 1), g2.repeat(ALEA, 1), da), q2t(zz.flatten(0, 1), g2.repeat(ALEA, 1), da)).view(ALEA, envs)
                z2 = zz[vv.argmin(0), torch.arange(envs, device=dev)]                                           # the worst noisy execution
                k = torch.arange(ptr, ptr + envs, device=dev) % cap
                buf["z"][k], buf["g"][k], buf["d"][k], buf["z2"][k], buf["g2"][k], buf["l"][k] = z.half(), g, d, z2.half(), g2, l
                buf["done"][k] = t == HORIZON - 1; ptr = (ptr + envs) % cap; n = min(n + envs, cap); z, g = z2, g2
            for _ in range(4):
                gam = 0.9999 - (0.9999 - 0.85) * 0.95 ** (upd // 4000); alpha = float(log_alpha.exp())
                j = torch.as_tensor(rng.integers(0, n, batch), device=dev); zb, gb, db, z2b, g2b, lb, dn = (buf[x][j] for x in ("z", "g", "d", "z2", "g2", "l", "done"))
                with torch.no_grad():
                    d2, lp2 = A.sample(z2b, g2b); vn = torch.minimum(q1t(z2b, g2b, d2), q2t(z2b, g2b, d2)) - alpha * lp2
                    y = torch.where(dn, lb, gam * torch.minimum(lb, vn) + (1 - gam) * lb)
                lq = ((q1(zb, gb, db) - y) ** 2).mean() + ((q2(zb, gb, db) - y) ** 2).mean(); oq.zero_grad(); lq.backward(); oq.step()
                dn_, lp = A.sample(zb, gb); la_ = (alpha * lp - torch.minimum(q1(zb, gb, dn_), q2(zb, gb, dn_))).mean(); oa.zero_grad(); la_.backward(); oa.step()
                lal = -(log_alpha * (lp.detach() - DD).mean()); oal.zero_grad(); lal.backward(); oal.step()
                with torch.no_grad():
                    for net, tgt in ((q1, q1t), (q2, q2t)):
                        for p_, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(0.995).add_(0.005 * p_)
                upd += 1
                if upd % 2000 == 0:
                    log.append({"update": upd, "gamma": round(gam, 4), "alpha": round(alpha, 4), "critic_loss": round(float(lq), 4), "l_mean": round(float(lb.mean()), 4), "l_fail_share": round(float((lb < 0).float().mean()), 4)})
                    print(log[-1], flush=True)
    torch.save({"algo": "sac", "q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict(), "blind": BLIND}, SAC_FILE)
    (W.RES / "sac_log.json").write_text(json.dumps(log, indent=1))


class SACValue:
    """V(z, g) = min of the twin critics at the actor's mean action (lsf.ValueFn), as an nn-like callable"""

    def __init__(self, dev="cuda"):
        import torch
        QNet, SACActor = sac_nets(); w = torch.load(SAC_FILE, map_location=dev)
        self.q1, self.q2, self.a = QNet().to(dev).eval(), QNet().to(dev).eval(), SACActor().to(dev).eval()
        self.q1.load_state_dict(w["q1"]); self.q2.load_state_dict(w["q2"]); self.a.load_state_dict(w["actor"])
        for net in (self.q1, self.q2, self.a):
            for q in net.parameters():
                q.requires_grad_(False)

    def __call__(self, z, g):
        import torch
        d = self.a.mean(z, g); return torch.minimum(self.q1(z, g, d), self.q2(z, g, d))


if os.environ.get("JF_VALUE", "sac") == "sac":     # the filter reads the SAC value (the fitted-iteration value stays as a comparison: JF_VALUE=fit)
    _orig_init = FilterJF.__init__

    def _sac_init(self, dev="cuda", gamma=None):
        import torch
        import uncertainty_monitor_dev as um
        self.t, self.dev = torch, dev; self.mdl = world_model(); self.V = SACValue(dev)
        self.snip = np.load(um.BENCH)["snippets"]; self.rng = np.random.default_rng(SEED)
        cf = W.RES / "calib.json"; self.gamma = gamma if gamma is not None else (json.loads(cf.read_text())["gamma"] if cf.exists() else 0.5)
    FilterJF.__init__ = _sac_init


# closed loop through pnp_chunk.run / compare (set at import time so spawned workers use this filter)
C1.episode, C1.Monitor = episode, Monitor


def calib():
    """gamma such that the check fails on 7.4% of the driver's own chunks at the held-out play decisions (not yet failed)"""
    D = PV.table("playv"); k = np.flatnonzero((D["ep"] >= VAL_FROM) & ~D["fail0"]); F = FilterJF(gamma=0.0); vn, q0 = [], []
    for i in k:
        _, info = F.step(D["z"][i], D["g"][i], D["chunk"][i], iters=0); vn.append(info["vnow"]); q0.append(info["q0"])
    vn, q0 = np.array(vn), np.array(q0); gs = np.linspace(0, 1, 201); share = np.array([(q0 < (1 - g) * vn).mean() for g in gs])
    g = float(gs[np.argmin(np.abs(share - TARGET_SHARE))]); ph = D["phase"][k]
    out = {"time": W.now(), "tag": TAG, "decisions": int(len(k)), "gamma": g, "share_at_gamma": round(float((q0 < (1 - g) * vn).mean()), 4),
           "share_at_gamma_by_phase": {p: round(float((q0[ph == p] < (1 - g) * vn[ph == p]).mean()), 3) for p in P.PHASES if (ph == p).any()}}
    (W.RES / "calib.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def gates():
    """gatev decisions, within the lowering phase: the check's score (q0 - thr at the chunk start) against the truth; then the edit:
    driver's chunk vs the filter's edited chunk (one check at the chunk start), 16 copies each in the simulator"""
    from scipy.stats import spearmanr, wilcoxon
    D = PV.gate_table(); F = FilterJF(); live = ~D["fail0"]; lw = (D["phase"] == "lower") & live; bad = D["bad"] / 32; cfg = D["config"]; fork = D["fork"]; s, E = [], []
    for i in range(len(D["ep"])):
        R, info = F.step(D["z"][i], D["g"][i], D["chunk"][i]); s.append(info["q0"] - info["thr"]); E.append(R if info["edited"] else None)
    s = np.array(s)
    out = {"time": W.now(), "tag": TAG, "gamma": F.gamma, "all_decisions_auroc_forks": W.auroc(fork[live], -s[live]),
           "within_lowering": {"decisions": int(lw.sum()), "auroc_forks": W.auroc(fork[lw], -s[lw]), "spearman_with_true_failing_share": round(float(spearmanr(-s[lw], bad[lw]).correlation), 4),
                               "flagged_forks": round(float((s[lw & fork] < 0).mean()), 4), "flagged_non_forks": round(float((s[lw & ~fork] < 0).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(-s[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}},
           "flagged_by_phase": {p: round(float((s[(D["phase"] == p) & live] < 0).mean()), 3) for p in P.PHASES if ((D["phase"] == p) & live).any()}}
    k = np.array([i for i in range(len(E)) if E[i] is not None and live[i]]); k = np.sort(np.random.default_rng(SEED).permutation(k)[:300]); del F
    res = np.array(W.pool_map(PV._eg, [(int(D["ep"][i]), P.CONFIGS[cfg[i]], int(D["i"][i]), D["chunk"][i], E[i], j) for j, i in enumerate(k)], 30, 100, "editgate"))
    res = res[np.argsort(res[:, 0])][:, 1:]; kc = cfg[k]
    out["edit_gate"] = {"tested": int(len(k)), "fail_share_original": round(float(res[:, 0].mean()), 4), "fail_share_edited": round(float(res[:, 1].mean()), 4),
                        "p_edited_lower": float(wilcoxon(res[:, 0], res[:, 1], alternative="greater", zero_method="zsplit").pvalue) if len(k) > 5 else None,
                        "edit_mm_median": round(float(np.median([np.linalg.norm(E[i][:, :3] - D["chunk"][i][:, :3], axis=1).max() * 1000 for i in k])), 1) if len(k) else None,
                        "per_layout (n, original, edited)": {c: (int((kc == n).sum()), round(float(res[kc == n, 0].mean()), 4), round(float(res[kc == n, 1].mean()), 4)) for n, c in enumerate(P.CONFIGS) if (kc == n).any()}}
    (W.RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"value": value, "margin_sac": margin_sac, "sac": sac, "calib": calib, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
