"""The Jenga filter, FAITHFUL port (user 2026-11-14), on the varied pick-and-place scenes.
As lfc000 (results/jenga/acal1_protocol.json, abl2_protocol.json, lcbfj1_protocol.json; FINDINGS TO2x / N1M):
  every world-model step (2 commands, 0.4 s): z = latent(s) of the current image(s); a = the policy's next 2 commands;
  8 noisy futures: perceived start (the world model's start-noise operator, Gauss_TE, per view) x executed commands (a minus 2 rows
  of a measured execution snippet); z' = one world-model step; check  min over the 8 of V(z', g')  >  (1 - gamma) V(z, g),  gamma 0.1
  (CBF-style decay rate, ours90's value); if it fails: gradient ascent (Adam, lr 1 mm, 10 iterations) on the soft-min over the 8 of V
  w.r.t. the 2 commands' xyz, the first iterate that passes, else the best iterate; NO bound on the edit (user); no fallback.
  Value: SAC in the world model's imagination (eval/lsf.py stage_sac recipe): twin critics, entropy, learned alpha, gamma 0.85 ->
  0.9999, perceived starts, 8 noisy executions per imagined step keeping the worst, margin of the transition's own action (mode irr,
  no uncertainty term). V(z, g) = min of the critics at the actor's mean.
Changes the user made: the failure label = taxonomy v1 from the simulator (Warp, re-plan error model); no bound on the edit.
Options (user: try both):
  JF_LABEL=a  the label and SAC's action are 2-command moves (the driver's next 2 commands + 3 random 2-command moves + hold)
  JF_LABEL=b  the label and SAC's action are whole chunks (8 commands: the driver's chunk + 5 shifts within 5 cm + 3 random chunks + hold);
              the filter still acts every 2 commands, reading the chunk-trained value one world-model step ahead
Views (user): JF_VIEWS=steep | steep,side (one world model per view, separate branches in the margin and the value).
usage: PNP_VARY=1 JF_LABEL=a|b JF_VIEWS=... python3 eval/pnp_jf2.py <margin | sac | labelcheck | gates | run tag seed0 n [w] | compare p f name>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_chunk as C1  # noqa: E402
import pnp_tax as T_  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

assert P.VARY, "run with PNP_VARY=1"
LABEL = os.environ.get("JF_LABEL", "a"); VIEWS = [v for v in os.environ.get("JF_VIEWS", "steep").split(",") if v]
LM = 2 if LABEL == "a" else 8                      # commands per action / label move
DD = 3 * LM; MAX_STEP = 0.01; GAMMA_CBF = float(os.environ.get("JF_GAMMA", 0.1)); NOISE_N = 8; SEED = 20261114; VAL_FROM = 110180
D_SCALE = 0.015 if LABEL == "a" else 0.05
HORIZON = 15 if LABEL == "a" else 4                # imagined episode: 15 model steps (as Jenga) or 4 chunks (= 16 model steps)
UPDATES = int(os.environ.get("JF_UPDATES", 20000))
TAG = f"jf2{LABEL}_{'+'.join(VIEWS)}" + ("_g" + os.environ["JF_GAMMA"] if "JF_GAMMA" in os.environ else "")
VD = {v: ROOT / f"results/program_b/pnp_vary_{v}" for v in VIEWS}
MARGIN = W.V1 / "lsf" / f"margin_jf2{LABEL}_{'+'.join(VIEWS)}.pt"; SAC = W.V1 / "lsf" / f"value_jf2{LABEL}_{'+'.join(VIEWS)}.pt"
BASE = ROOT / "results/pnp/vary/jf2"; RES = BASE / TAG; RES.mkdir(parents=True, exist_ok=True)
C1.ROLL = BASE / "rollouts"; W.RES = RES
LAB = {"a": [W.V1 / "labels_vary_play_m2"], "b": [W.V1 / "labels_vary_play_wide", W.V1 / "labels_vary_play_rand"]}[LABEL]
GATE_LAB = W.V1 / "labels_vary_gate_m2" if LABEL == "a" else W.V1 / "labels_vary_gate32"


def table(tag):
    """per decision of a tag: per-view latents, g, recorded commands, phase, fail0, keys"""
    D = {k: [] for k in ("ep", "config", "i", "k", "g", "plan", "phase", "fail0")}
    for e, c, p in W.episodes(tag):
        S = dict(np.load(p))
        for i in range(len(S["chunk_index"])):
            for key, v in (("ep", e), ("config", P.CONFIGS.index(c)), ("i", i), ("k", int(S["chunk_index"][i])), ("g", S["plan16"][i][0]), ("plan", S["plan16"][i][1:9]),
                           ("phase", str(S["phase"][i])), ("fail0", bool(S["fail0"][i]))):
                D[key].append(v)
    D = {k: np.array(v) for k, v in D.items()}; D["z"] = []
    for v in VIEWS:
        enc = np.load(VD[v] / "enc" / f"{tag}.npz"); assert np.array_equal(enc["meta"], np.c_[D["ep"], D["config"], D["i"]]); D["z"].append(enc["z"])
    return D


def mnet():
    import torch
    from torch import nn

    class Margin(nn.Module):                       # pnp_views.net with LM-command moves: one conv branch per view, concatenated
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList([nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten()) for _ in VIEWS])
            self.m = nn.Sequential(nn.Linear(1024 * len(VIEWS) + 4 + 4 * LM + 3, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def forward(self, zs, g, mv, d):
            h = [c(z.float().permute(0, 3, 1, 2)) for c, z in zip(self.c, zs)]
            f = torch.cat([((mv[:, :, :3] - g[:, None, :3]) / 0.04).flatten(1), mv[:, :, 3], d / D_SCALE], 1)
            return torch.tanh(self.m(torch.cat(h + [g, f], 1))).squeeze(1)
    return Margin()


def margin(epochs=40):
    import torch
    D = table("playv"); zi, G, Mv, Dd, R, E = [], [], [], [], [], []
    for n in range(len(D["ep"])):
        key = (int(D["ep"][n]), P.CONFIGS[D["config"][n]], int(D["k"][n])); g = D["g"][n].astype(np.float32)
        for lab in LAB:
            L = np.load(lab / C1.label_file(key).name); r = T_.unsafe_share(L); ch = L["chunk"].astype(np.float32)
            mv = [ch] * len(L["d"]) if "moves" not in L.files else [ch] + list(L["moves"].astype(np.float32))
            dd = L["d"] if "moves" not in L.files else np.zeros((len(mv), 3), np.float32)
            for j, (m_, d_) in enumerate(zip(mv, dd)):
                if lab != LAB[0] and j == 0:
                    continue                       # the driver's chunk is already in the first label set
                zi.append(n); G.append(g); Mv.append(m_); Dd.append(d_); R.append(r[j]); E.append(key[0])
        zi.append(n); G.append(g); Mv.append(np.tile(g[None], (LM, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(key[0])
    zi, R, E = np.array(zi), np.array(R, np.float32), np.array(E); tgt = np.tanh(1.5 - 16 * R); val = E >= VAL_FROM
    dev = "cuda"; torch.manual_seed(0); m = mnet().to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    Tt_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); Zs = [torch.as_tensor(z, device=dev) for z in D["z"]]; zit = torch.as_tensor(zi, device=dev)
    Gt, Mt, Dt, Tt = Tt_(np.stack(G)), Tt_(np.stack(Mv)), Tt_(np.stack(Dd)), Tt_(tgt); tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    f = lambda i: m([z[zit[i]] for z in Zs], Gt[i], Mt[i], Dt[i])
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
    out = {"time": W.now(), "tag": TAG, "rows": int(len(R)), "unsafe_share": round(float((R >= 2 / 16).mean()), 4), "val_auroc_unsafe": W.auroc(R[va] >= 2 / 16, -best[2]), "best_val_mse": round(best[0], 4)}
    torch.save({"state": best[1]}, MARGIN); (RES / "margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def world_models():
    import pour_wm as PW
    import step3_world_model as wm
    out = []
    for v in VIEWS:
        mdl = wm.WorldModel.load(VD[v] / "model" / "model_PNP.pt"); mdl.net.eval()
        for q in mdl.net.parameters():
            q.requires_grad_(False)
        PW.V1 = VD[v]; te = PW.gauss_te(); out.append((mdl, te))
    return out


def step_wm(mdl, z, cmds):
    """z (B, 28, 28, 8), cmds (B, LM, 4) -> latent after LM / 2 deterministic world-model steps"""
    import torch
    for j in range(cmds.shape[1] // 2):
        a = mdl._act(cmds[:, 2 * j:2 * j + 2].reshape(len(z), 8))
        z = z + mdl.net(z, torch.zeros_like(z), a, torch.zeros(len(z), device=z.device)) * mdl.stats.res_std
    return z


def sac_nets():
    import torch
    from torch import nn

    def mlp(i, o, h=512, n=3):
        layers, d = [], i
        for _ in range(n):
            layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        return nn.Sequential(*layers, nn.Linear(d, o))

    def trunks():
        return nn.ModuleList([nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten()) for _ in VIEWS])

    def feat(ts, zs):
        return torch.cat([t(z.float().permute(0, 3, 1, 2)) for t, z in zip(ts, zs)], 1)

    class QNet(nn.Module):
        def __init__(self):
            super().__init__(); self.t = trunks(); self.m = mlp(1024 * len(VIEWS) + 4 + DD, 1)

        def forward(self, zs, g, d):
            return self.m(torch.cat([feat(self.t, zs), g, d], 1)).squeeze(1)

    class SACActor(nn.Module):
        def __init__(self):
            super().__init__(); self.t = trunks(); self.m = mlp(1024 * len(VIEWS) + 4, 2 * DD)

        def dist(self, zs, g):
            mu, ls = self.m(torch.cat([feat(self.t, zs), g], 1)).chunk(2, 1); return mu, ls.clamp(-5, 2)

        def sample(self, zs, g):
            mu, ls = self.dist(zs, g); u = mu + ls.exp() * torch.randn_like(mu); d = torch.tanh(u)
            return d, (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.9189385).sum(1) - torch.log(1 - d.pow(2) + 1e-6).sum(1)

        def mean(self, zs, g):
            return torch.tanh(self.dist(zs, g)[0])
    return QNet, SACActor


def move_from_d(g, d):
    import torch
    xyz = g[:, None, :3] + torch.cumsum(d.view(-1, LM, 3) * MAX_STEP, 1)
    return torch.cat([xyz, g[:, None, 3:].expand(-1, LM, 1)], 2)


def sac():
    """eval/lsf.py stage_sac with this task's pieces (see the module docstring)"""
    import copy
    import lookahead_check as la
    import torch
    import uncertainty_monitor_dev as um
    dev = "cuda"; torch.manual_seed(SEED); rng = np.random.default_rng(SEED); WMs = world_models(); QNet, SACActor = sac_nets()
    M = mnet().to(dev); M.load_state_dict(torch.load(MARGIN, map_location=dev)["state"]); M.eval()
    for q in M.parameters():
        q.requires_grad_(False)
    q1, q2, A = QNet().to(dev), QNet().to(dev), SACActor().to(dev); q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4); oa = torch.optim.Adam(A.parameters(), lr=1e-4)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True); oal = torch.optim.Adam([log_alpha], lr=1e-4)
    D = table("playv"); tr = np.flatnonzero(D["ep"] < VAL_FROM); R_z = [z[tr] for z in D["z"]]; R_g = D["g"][tr].astype(np.float32)
    snip = torch.as_tensor(np.stack([la.noise_for(np.load(um.BENCH)["snippets"], j)[:16] for j in range(64)]) * W.NOISE, dtype=torch.float32, device=dev)
    cap, envs, batch, nv = int(os.environ.get("JF_CAP", 300_000)) // len(VIEWS), 256, 512, len(VIEWS)
    buf = {"z": [torch.zeros(cap, 28, 28, 8, dtype=torch.float16, device=dev) for _ in VIEWS], "z2": [torch.zeros(cap, 28, 28, 8, dtype=torch.float16, device=dev) for _ in VIEWS],
           "g": torch.zeros(cap, 4, device=dev), "d": torch.zeros(cap, DD, device=dev), "g2": torch.zeros(cap, 4, device=dev), "l": torch.zeros(cap, device=dev), "done": torch.zeros(cap, dtype=torch.bool, device=dev)}
    n, ptr, upd, log = 0, 0, 0, []; zero3 = torch.zeros(envs, 3, device=dev)
    while upd < UPDATES:
        i = rng.choice(len(R_g), envs); g = torch.as_tensor(R_g[i], device=dev)
        with torch.no_grad():
            zs = [te(torch.as_tensor(z[i], device=dev).float()).float() for (mdl, te), z in zip(WMs, R_z)]          # perceived starts
        for t in range(HORIZON):
            with torch.no_grad():
                d, _ = A.sample(zs, g); mv = move_from_d(g, d); l = M(zs, g, mv, zero3); g2 = mv[:, -1]
                off = rng.integers(0, 16 - LM + 1, size=(NOISE_N, envs)); jj = rng.integers(64, size=(NOISE_N, envs))
                nz = torch.stack([snip[torch.as_tensor(jj[:, b], device=dev)][:, off[0, b]:off[0, b] + LM] for b in range(envs)], 1) if LM == 8 else \
                    snip[torch.as_tensor(jj, device=dev), :LM]                                                       # (NOISE_N, envs, LM, 3)
                ex = mv[None].repeat(NOISE_N, 1, 1, 1).clone(); ex[..., :3] = ex[..., :3] - nz
                zz = [step_wm(mdl, z.repeat(NOISE_N, 1, 1, 1), ex.flatten(0, 1)) for (mdl, te), z in zip(WMs, zs)]
                g2r = g2.repeat(NOISE_N, 1); da = A.mean(zz, g2r); vv = torch.minimum(q1t(zz, g2r, da), q2t(zz, g2r, da)).view(NOISE_N, envs)
                w = vv.argmin(0); idx = torch.arange(envs, device=dev); z2 = [x.view(NOISE_N, envs, 28, 28, 8)[w, idx] for x in zz]   # the worst noisy execution
                k = torch.arange(ptr, ptr + envs, device=dev) % cap
                for q_ in range(nv):
                    buf["z"][q_][k], buf["z2"][q_][k] = zs[q_].half(), z2[q_].half()
                buf["g"][k], buf["d"][k], buf["g2"][k], buf["l"][k] = g, d, g2, l; buf["done"][k] = t == HORIZON - 1
                ptr = (ptr + envs) % cap; n = min(n + envs, cap); zs, g = z2, g2
            for _ in range(4):
                gam = 0.9999 - (0.9999 - 0.85) * 0.95 ** (upd // 4000); alpha = float(log_alpha.exp())
                j = torch.as_tensor(rng.integers(0, n, batch), device=dev)
                zb, z2b = [b_[j] for b_ in buf["z"]], [b_[j] for b_ in buf["z2"]]; gb, db, g2b, lb, dn = (buf[x][j] for x in ("g", "d", "g2", "l", "done"))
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
    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, SAC); (RES / "sac_log.json").write_text(json.dumps(log, indent=1))


class Value:
    def __init__(self, dev="cuda"):
        import torch
        QNet, SACActor = sac_nets(); w = torch.load(SAC, map_location=dev)
        self.q1, self.q2, self.a = QNet().to(dev).eval(), QNet().to(dev).eval(), SACActor().to(dev).eval()
        self.q1.load_state_dict(w["q1"]); self.q2.load_state_dict(w["q2"]); self.a.load_state_dict(w["actor"])
        for net in (self.q1, self.q2, self.a):
            for q in net.parameters():
                q.requires_grad_(False)

    def __call__(self, zs, g):
        import torch
        d = self.a.mean(zs, g); return torch.minimum(self.q1(zs, g, d), self.q2(zs, g, d))


class FilterJF2:
    """lfc000's check and gradient edit (see the module docstring)"""

    def __init__(self, dev="cuda"):
        import torch
        import uncertainty_monitor_dev as um
        self.t, self.dev = torch, dev; self.WMs = world_models(); self.V = Value(dev)
        self.snip = torch.as_tensor(np.load(um.BENCH)["snippets"], dtype=torch.float32, device=dev) * W.NOISE; self.rng = np.random.default_rng(SEED)

    def check(self, zs, g, a):
        """zs list of (28, 28, 8), g (4,), a (2, 4) -> (V now, threshold, min V over the 8 futures, the futures' starts and noise)"""
        t = self.t; Z = [t.as_tensor(np.asarray(z)[None], dtype=t.float32, device=self.dev) for z in zs]; G = t.as_tensor(np.asarray(g, np.float32)[None], device=self.dev)
        with t.no_grad():
            vnow = float(self.V(Z, G)); starts = [te(z.expand(NOISE_N, -1, -1, -1).contiguous()).float() for (m, te), z in zip(self.WMs, Z)]
        i = t.as_tensor(self.rng.integers(64, size=NOISE_N), device=self.dev); r = t.as_tensor(self.rng.integers(0, 7, size=NOISE_N), device=self.dev)
        off = t.stack([self.snip[i, r], self.snip[i, r + 1]], 1)                                                   # (8, 2, 3)
        return vnow, (1 - GAMMA_CBF) * vnow, starts, off

    def vmin(self, starts, off, a, soft=False):
        t = self.t; ex = a[None].repeat(NOISE_N, 1, 1).clone(); ex[..., :3] = ex[..., :3] - off
        zz = [step_wm(m, s, ex) for (m, te), s in zip(self.WMs, starts)]; v = self.V(zz, ex[:, -1] + t.cat([off[:, -1], t.zeros(NOISE_N, 1, device=self.dev)], 1))
        return -0.05 * (t.logsumexp(-v / 0.05, 0) - np.log(NOISE_N)) if soft else v.min()

    def step(self, zs, g, a):
        t = self.t; vnow, thr, starts, off = self.check(zs, g, a); A0 = t.as_tensor(np.asarray(a, np.float32), device=self.dev)
        with t.no_grad():
            v0 = float(self.vmin(starts, off, A0))
        info = {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": round(v0, 4)}
        if v0 > thr:
            return a, dict(info, edited=False, edit_mm=0.0)
        x = t.zeros(2, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=1e-3); best = (v0, np.zeros((2, 3), np.float32))
        for _ in range(10):
            Ax = t.cat([A0[:, :3] + x, A0[:, 3:]], 1)
            with t.no_grad():
                vm = float(self.vmin(starts, off, Ax))
            if vm > best[0]:
                best = (vm, x.detach().cpu().numpy().copy())
            if vm > thr:
                break
            loss = -self.vmin(starts, off, Ax, soft=True); opt.zero_grad(); loss.backward(); opt.step()
        if best[0] <= v0:
            return a, dict(info, edited=False, edit_mm=0.0)
        out = np.asarray(a, np.float32).copy(); out[:, :3] += best[1]
        return out, dict(info, edited=True, v1=round(best[0], 4), passed=bool(best[0] > thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2))


class Monitor:
    def __init__(self):
        import mujoco
        import pnp_vdata as VDATA
        self.mj, self.VD, self.E = mujoco, VDATA, VDATA.Enc(VIEWS); self.F = FilterJF2(); self.rend = {}

    def z(self, sim):
        if sim.config not in self.rend:
            self.rend[sim.config] = self.mj.Renderer(sim.model, height=384, width=384)
        r = self.rend[sim.config]; out = []
        for v, cc in zip(VIEWS, self.VD.cams(sim, VIEWS)):
            r.update_scene(sim.data, camera=cc); out.append(self.E(r.render().copy()[None], v)[0].astype(np.float32))
        return out


def episode(config, seed, M=None, settle=20):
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
                a2, info = M.F.step(M.z(sim), P.hold_action(sim), chunk[j:j + 2]); row["checks"].append(info)
                if info["edited"]:
                    chunk[j:j + 2] = a2.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"FilterJF2:{TAG}", "log": log}


C1.episode, C1.Monitor = episode, Monitor          # at import time, for spawned workers


def labelcheck():
    """the label against the truth on the gatev lowerings (32-copy truth share)"""
    from scipy.stats import spearmanr
    D = W.decisions("gatev"); r = []
    for e, c, k in zip(D["ep"], D["config"], D["k"]):
        r.append(T_.unsafe_share(np.load(GATE_LAB / C1.label_file((int(e), P.CONFIGS[c], int(k))).name))[0])
    r = np.array(r); lw = (D["phase"] == "lower") & ~D["fail0"]; bad = D["bad"] / 32
    out = {"label": LABEL, "within_lowering": round(float(spearmanr(r[lw], bad[lw]).correlation), 4), "per_layout": {c: round(float(spearmanr(r[lw & (D["config"] == n)], bad[lw & (D["config"] == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}}
    (BASE / f"labelcheck_{LABEL}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def gates():
    """gatev, within lowering: the check's score (min V over the futures - threshold) for the driver's first 2 commands vs the truth"""
    from scipy.stats import spearmanr
    D = table("gatev"); Dt = W.decisions("gatev"); F = FilterJF2(); s = []
    for i in range(len(D["ep"])):
        _, info = F.step([z[i] for z in D["z"]], D["g"][i], D["plan"][i][:2]); s.append(info["v0"] - info["thr"])
    s = np.array(s); live = ~Dt["fail0"]; lw = (Dt["phase"] == "lower") & live; bad = Dt["bad"] / 32; fork = Dt["fork"]; cfg = Dt["config"]
    out = {"tag": TAG, "gamma": GAMMA_CBF, "all_decisions_auroc_forks": W.auroc(fork[live], -s[live]),
           "within_lowering": {"auroc_forks": W.auroc(fork[lw], -s[lw]), "spearman_with_true_failing_share": round(float(spearmanr(-s[lw], bad[lw]).correlation), 4),
                               "flagged_forks": round(float((s[lw & fork] <= 0).mean()), 4), "flagged_non_forks": round(float((s[lw & ~fork] <= 0).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(-s[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}},
           "flagged_by_phase": {p: round(float((s[(Dt["phase"] == p) & live] <= 0).mean()), 3) for p in P.PHASES if ((Dt["phase"] == p) & live).any()}}
    (RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"margin": margin, "sac": sac, "labelcheck": labelcheck, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6),
     "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
