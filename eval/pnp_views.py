"""Camera-view arms for the margin filter (user request 2026-11-13). Step `encode <view>`: the latent of every train state and gate
decision from one extra view (steep | side | wrist): DINOv2 tokens -> that view's own PCA to 8 numbers per patch (fitted on the train
states) -> standardised 28 x 28 x 8, as the pipeline does for the current view. Labels do not depend on the view.
The close views look at the layout's fixed place target (sim.T after reset), 0.30 m away."""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_view_probe as VP  # noqa: E402
import pnp_wm as W  # noqa: E402

DIR = W.V1 / "views"


class View:
    """renders one view of a simulator state and encodes it with that view's PCA"""

    def __init__(self, name, enc=None):
        import mujoco
        import torch
        self.name, self.mj, self.torch = name, mujoco, torch; self.enc = enc or W.Latent().encoder; self.rend, self.cam = {}, {}
        f = DIR / name / "pca.pt"; self.pca = torch.load(f, map_location="cuda") if f.exists() else None

    def frame(self, sim):
        c = sim.config
        if c not in self.rend:
            self.rend[c] = self.mj.Renderer(sim.model, height=384, width=384); s2 = P.PnpSim(c); s2.reset(0)
            self.cam[c] = VP.cams(self.mj, np.asarray(s2.T, float).copy())[self.name]; s2.renderer.close(); s2.segment_renderer.close()
        r = self.rend[c]; r.update_scene(sim.data, camera=self.cam[c]); return r.render().copy()

    def tokens(self, frames):
        from jenga_vjepa_encode import dino_tokens
        with self.torch.no_grad():
            return self.torch.cat([dino_tokens(self.enc, np.stack(frames[i:i + 64]), "cuda").float().reshape(-1, 784, 384) for i in range(0, len(frames), 64)])

    def z(self, tokens):
        p = self.pca; return (((tokens - p["mean"]) @ p["basis"] - p["z_mean"]) / p["z_std"]).reshape(len(tokens), 28, 28, 8)


def encode_raw(name):
    """all 384 numbers per patch for the train states and gate decisions of one view -> train_tok.npy, gate_tok.npy (float16)"""
    out = DIR / name; out.mkdir(parents=True, exist_ok=True); V = View(name)
    keys = sorted(k for k, v in W.load_selection().items() if v == "train"); fr = []
    for e, c, k in keys:
        sim = W.cpu_sim(c); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c))); W.restore_rec(sim, S, int(np.flatnonzero(S["chunk_index"] == k)[0])); fr.append(V.frame(sim))
    np.save(out / "train_tok.npy", V.tokens(fr).reshape(len(fr), 28, 28, 384).cpu().numpy().astype(np.float16)); (out / "train_keys.json").write_text(json.dumps([f"{e}:{c}:{k}" for e, c, k in keys]))
    fr = []
    for e, c, p in W.episodes("gate"):
        sim = W.cpu_sim(c); S = dict(np.load(p))
        for i in range(len(S["chunk_index"])):
            W.restore_rec(sim, S, i); fr.append(V.frame(sim))
    np.save(out / "gate_tok.npy", V.tokens(fr).reshape(len(fr), 28, 28, 384).cpu().numpy().astype(np.float16)); W.log("view", name, "raw tokens: train", len(keys), "gate", len(fr))


def encode(name):
    import torch
    out = DIR / name; out.mkdir(parents=True, exist_ok=True); V = View(name)
    keys = sorted(k for k, v in W.load_selection().items() if v == "train"); fr = []
    for e, c, k in keys:
        sim = W.cpu_sim(c); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c))); W.restore_rec(sim, S, int(np.flatnonzero(S["chunk_index"] == k)[0])); fr.append(V.frame(sim))
    T = V.tokens(fr); tok = T.reshape(-1, 384); tok = tok[torch.randperm(len(tok), generator=torch.Generator().manual_seed(0))[:400000].to(tok.device)]
    mean = tok.mean(0); _, _, Vh = torch.pca_lowrank(tok - mean, q=8, center=False, niter=6); basis = Vh[:, :8]; zz = (tok - mean) @ basis
    V.pca = {"mean": mean, "basis": basis, "z_mean": zz.mean(0), "z_std": zz.std(0)}; torch.save(V.pca, out / "pca.pt")
    np.save(out / "train_z.npy", V.z(T).cpu().numpy().astype(np.float16)); (out / "train_keys.json").write_text(json.dumps([f"{e}:{c}:{k}" for e, c, k in keys]))
    fr = []
    for e, c, p in W.episodes("gate"):
        sim = W.cpu_sim(c); S = dict(np.load(p))
        for i in range(len(S["chunk_index"])):
            W.restore_rec(sim, S, i); fr.append(V.frame(sim))
    np.save(out / "gate_z.npy", V.z(V.tokens(fr)).cpu().numpy().astype(np.float16)); W.log("view", name, "encoded train", len(keys), "gate", len(fr))


# ------------------------------------------------------------------------------------------------ margin filter per view arm
# PNP_VIEWS = comma list of views (current | steep | side | wrist); one conv branch per view, features concatenated (user 2026-11-13)
import pnp_chunk as C1  # noqa: E402
import pnp_undo as U  # noqa: E402

ARM = [v for v in os.environ.get("PNP_VIEWS", "current").split(",") if v]
NOPCA = os.environ.get("PNP_NOPCA") == "1"          # all 384 DINOv2 numbers per patch instead of the PCA to 8
CH = 384 if NOPCA else 8
BLIND = os.environ.get("PNP_BLIND") == "1"          # ablation: the image features are zeroed; only hand target, gripper, chunk and shift remain
TAG = "+".join(ARM) + ("_nopca" if NOPCA else "") + ("_blind" if BLIND else "")
BASE_RES = W.RES


def net(n_views):
    import torch
    from torch import nn

    class Margin(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleList([nn.Sequential(nn.Conv2d(CH, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten()) for _ in range(n_views)])
            self.m = nn.Sequential(nn.Linear(1024 * n_views + 4 + 35, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def forward(self, zs, g, chunk, d):
            h = [c(z.float().permute(0, 3, 1, 2)) * (0.0 if BLIND else 1.0) for c, z in zip(self.c, zs)]
            return torch.tanh(self.m(torch.cat(h + [g, C1.feat(g, chunk, d)], 1))).squeeze(1)
    return Margin()


def train_latents():
    keys = sorted(k for k, v in W.load_selection().items() if v == "train"); Z = []
    for v in ARM:
        if NOPCA:
            assert json.loads((DIR / v / "train_keys.json").read_text()) == [f"{e}:{c}:{k}" for e, c, k in keys]; Z.append(np.load(DIR / v / "train_tok.npy"))
        elif v == "current":
            Z.append(np.stack([np.load(W.state_file("train", k))["z0"] for k in keys]))
        else:
            assert json.loads((DIR / v / "train_keys.json").read_text()) == [f"{e}:{c}:{k}" for e, c, k in keys]; Z.append(np.load(DIR / v / "train_z.npy"))
    return keys, Z


def gate_latents(D):
    Z = [np.load(DIR / v / "gate_tok.npy") if NOPCA else D["z"] if v == "current" else np.load(DIR / v / "gate_z.npy") for v in ARM]
    assert all(len(z) == len(D["z"]) for z in Z); return Z


def margin(epochs=40):
    import torch
    keys, Zs = train_latents(); zi, G, C, Dd, R, E, CF = [], [], [], [], [], [], []
    for n, key in enumerate(keys):
        L = np.load(C1.label_file(key)); g, ch = L["g"].astype(np.float32), L["chunk"].astype(np.float32); r = C1.unintended(L["c"])
        for d, rr in zip(L["d"], r):
            zi.append(n); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
        zi.append(n); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0); E.append(key[0]); CF.append(P.CONFIGS.index(key[1]))
    zi, R, E = np.array(zi), np.array(R, np.float32), np.array(E); tgt = np.tanh(1.5 - R); val = E >= np.quantile(np.unique(E), 0.9)
    dev = "cuda"; torch.manual_seed(0); m = net(len(ARM)).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); Zt = [torch.as_tensor(z, device=dev) for z in Zs]
    Gt, Ct, Dt, Tt, zit = T(np.stack(G)), T(np.stack(C)), T(np.stack(Dd)), T(tgt), torch.as_tensor(zi, device=dev); tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 256 + 1)); best = (1e9, None, None)
    f = lambda i: m([z[zit[i]] for z in Zt], Gt[i], Ct[i], Dt[i])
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
    flag = R[va] >= 2; out = {"time": W.now(), "views": ARM, "rows": int(len(R)), "best_val_mse": round(best[0], 4), "val_auroc_unsafe": W.auroc(flag, -best[2])}
    torch.save({"state": best[1]}, C1.MARGIN); (W.RES / "margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


class Filter:
    def __init__(self, dev="cuda"):
        import torch
        self.torch, self.dev = torch, dev; self.m = net(len(ARM)).to(dev); self.m.load_state_dict(torch.load(C1.MARGIN, map_location=dev)["state"]); self.m.eval()

    def value(self, zs, g, chunks):
        t = self.torch; out = []
        with t.no_grad():
            for i in range(0, len(g), 512):
                a = [t.as_tensor(np.asarray(z[i:i + 512]), dtype=t.float32, device=self.dev) for z in zs]
                b, c = (t.as_tensor(np.asarray(x[i:i + 512]), dtype=t.float32, device=self.dev) for x in (g, chunks))
                out.append(self.m(a, b, c, t.zeros(len(b), 3, device=self.dev)))
        return t.cat(out).cpu().numpy()

    def edit(self, zs, g, chunk, iters=None):
        t = self.torch; a = [t.as_tensor(np.asarray(z)[None], dtype=t.float32, device=self.dev) for z in zs]
        b, c = (t.as_tensor(np.asarray(x)[None], dtype=t.float32, device=self.dev) for x in (g, chunk))
        with t.no_grad():
            m0 = float(self.m(a, b, c, t.zeros(1, 3, device=self.dev)))
        if m0 > 0:
            return chunk, m0, m0, np.zeros(3, np.float32)
        x = t.zeros(1, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=C1.EDIT_LR); best = (m0, np.zeros(3, np.float32))
        for _ in range(iters or C1.EDIT_ITERS):
            m = self.m(a, b, c, x); v = float(m)
            if v > best[0]:
                best = (v, x.detach().cpu().numpy()[0].copy())
            if v > 0:
                break
            opt.zero_grad(); (-m).sum().backward(); opt.step()
            with t.no_grad():
                x.clamp_(-C1.EDIT_MAX, C1.EDIT_MAX)
        return C1.shifted(np.asarray(chunk, np.float32), best[1]), m0, best[0], best[1]


class Monitor:
    """closed loop: the arm's views of the current simulator state -> list of latents"""

    def __init__(self):
        self.lat = W.Latent(); self.F = Filter(); self.views = {v: View(v, self.lat.encoder) for v in ARM if v != "current" or NOPCA}; self.rend = {}

    def z(self, sim):
        import mujoco
        out = []
        for v in ARM:
            if NOPCA:
                V = self.views[v]; out.append(V.tokens([V.frame(sim)])[0].reshape(28, 28, 384).cpu().numpy().astype(np.float32))
            elif v == "current":
                if sim.config not in self.rend:
                    self.rend[sim.config] = mujoco.Renderer(sim.model, height=384, width=384); self.cam = P.camera(mujoco)
                r = self.rend[sim.config]; r.update_scene(sim.data, camera=self.cam); out.append(np.asarray(self.lat(r.render().copy()[None])[0], np.float32))
            else:
                V = self.views[v]; out.append(V.z(V.tokens([V.frame(sim)]))[0].cpu().numpy().astype(np.float32))
        return out


# set at import time so spawned workers use this arm's filter, monitor, margin file and result folder
C1.Filter, C1.Monitor = Filter, Monitor
C1.MARGIN = W.V1 / "lsf" / f"margin_views_{TAG}.pt"
W.RES = BASE_RES / "views" / TAG; W.RES.mkdir(parents=True, exist_ok=True)


def gates():
    """M1 (as pnp_chunk.mgate) and M2 (as pnp_chunk.editgate, amendment 9 form) for this arm"""
    from scipy.stats import wilcoxon
    D = C1.gate_rows(); Zs = gate_latents(D); F = Filter(); m = F.value(Zs, D["g"], D["chunk"]); fork, cfg, ph, live = D["fork"], D["config"], D["phase"], ~D["fail0"]
    pre = np.isin(ph, U.PRE) & ~fork & live; a = W.fork_auroc(D, -m)
    out = {"time": W.now(), "views": ARM, "fork_auroc": a["auroc"], "fork_auroc_per_layout": {c: v["auroc"] for c, v in a["per_config"].items()}, "recall_forks": round(float((m[fork] < 0).mean()), 4),
           "safe_pre_lower_flagged": {"pooled": round(float((m[pre] < 0).mean()), 4), **{c: round(float((m[pre & (cfg == n)] < 0).mean()), 4) for n, c in enumerate(P.CONFIGS)}},
           "lower_non_fork_flagged": round(float((m[(ph == "lower") & ~fork & live] < 0).mean()), 4)}
    k = np.flatnonzero((m < 0) & live); k = np.sort(np.random.default_rng(C1.SEED).permutation(k)[:300]); E = [F.edit([z[i] for z in Zs], D["g"][i], D["chunk"][i]) for i in k]
    del F
    res = np.array(W.pool_map(C1._eg, [(int(D["ep"][i]), P.CONFIGS[D["config"][i]], int(D["i"][i]), D["chunk"][i], e[0], j) for j, (i, e) in enumerate(zip(k, E))], 30, 100, "editgate"))
    res = res[np.argsort(res[:, 0])][:, 1:]; kc = D["config"][k]
    out["M2"] = {"tested": len(k), "fail_share_original": round(float(res[:, 0].mean()), 4), "fail_share_edited": round(float(res[:, 1].mean()), 4),
                 "p_edited_lower": float(wilcoxon(res[:, 0], res[:, 1], alternative="greater", zero_method="zsplit").pvalue), "edit_reaches_safe": round(float(np.mean([e[2] > 0 for e in E])), 4),
                 "per_layout (n, original, edited)": {c: (int((kc == n).sum()), round(float(res[kc == n, 0].mean()), 4), round(float(res[kc == n, 1].mean()), 4)) for n, c in enumerate(P.CONFIGS) if (kc == n).any()}}
    (W.RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"encode": lambda: encode(a[0]), "encode_raw": lambda: encode_raw(a[0]), "margin": margin, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6),
     "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
