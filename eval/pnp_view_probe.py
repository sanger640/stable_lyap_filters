"""Which camera input lets the filter's encoder see what decides the outcome? (exploratory, user request 2026-11-13)

Train states whose 16 noisy copies DISAGREE on the driver's own chunk (Warp labels: some copies irreversibly move an unintended
object, some do not). For every copy: render its actual scene (the perception-shifted world) from each view, DINOv2 tokens, and
ask a linear probe (held out by decision) whether THAT copy goes wrong. Features = the copy's tokens minus the unshifted scene's.
  views       current (0.58 m, 30 deg down) | close steep as Jenga (0.30 m, 63 deg down) | side (0.30 m, 10 deg down, from the side) | wrist
  candidates  reference = current; 1 = close steep; 2 = close steep + side; 3 = close steep + wrist
  encodings   pca8 = per-view PCA to 8 numbers per patch (as the pipeline does), raw = all 384 numbers per patch
usage: python3 eval/pnp_view_probe.py render | probe"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

OUT = W.V1 / "view_probe"; RES = ROOT / "results/pnp/views"
VIEWS = ("current", "steep", "side", "wrist"); PER_LAYOUT = 150
CANDS = {"reference: current view": ("current",), "1: close steep (as Jenga)": ("steep",), "2: close steep + side view": ("steep", "side"), "3: close steep + wrist camera": ("steep", "wrist")}


def cams(mujoco, lookat):
    def free(dist, az, el):
        c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = lookat; c.distance, c.azimuth, c.elevation = dist, az, el; return c
    return {"current": P.camera(mujoco), "steep": free(0.30, 180.0, -63.43), "side": free(0.30, 90.0, -10.0), "wrist": "cam_wrist"}


def picks():
    """per layout up to PER_LAYOUT train states where 2..14 of the 16 copies of the driver's chunk go wrong -> [(key, y (16,))]"""
    rng = np.random.default_rng(20261113); out = []
    for c in P.CONFIGS:
        rows = []
        for f in sorted(C1.LAB.glob(f"ep*_{c}_s*.npz")):
            L = np.load(f); mv = L["moved"][0]; y = (mv & (mv.sum(0) < U.N - 1)[None]).any(1)
            if 2 <= y.sum() <= U.N - 2 and not bool(L["fail0"]):
                rows.append((W.parse_state(f), y, str(L["phase"])))
        out += [rows[i] for i in np.sort(rng.permutation(len(rows))[:PER_LAYOUT])]
    return out


def render():
    import mujoco
    import torch
    from jenga_vjepa_encode import dino_tokens
    OUT.mkdir(parents=True, exist_ok=True); pk = picks(); enc = W.Latent().encoder; n = len(pk)
    W.log("view probe: decisions", n, {c: sum(k[0][1] == c for k in pk) for c in P.CONFIGS})
    raw = {v: np.lib.format.open_memmap(OUT / f"raw_{v}.npy", mode="w+", dtype=np.float16, shape=(n * U.N, 784, 384)) for v in VIEWS}
    ref = {v: np.zeros((n, 784, 384), np.float16) for v in VIEWS}; Y, G, CF, PH = [], [], [], []
    look = {}
    for c in P.CONFIGS:                                  # one fixed look-at point per layout: the place target of that layout's first picked state
        (e, _, k), _, _ = next(x for x in pk if x[0][1] == c); sim = W.cpu_sim(c); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c)))
        W.restore_rec(sim, S, int(np.flatnonzero(S["chunk_index"] == k)[0])); look[c] = np.asarray(sim.T, float).copy()
    rend = {}
    for j, ((e, c, k), y, ph) in enumerate(pk):
        sim = W.cpu_sim(c); r = rend.setdefault(c, mujoco.Renderer(sim.model, height=384, width=384)); cm = cams(mujoco, look[c])
        S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
        rng = np.random.default_rng([C1.SEED, P.CONFIGS.index(c), e, k]); rng.uniform(-C1.SHIFT, C1.SHIFT, (C1.K_SHIFT, 3)); seeds = []
        for _ in range(U.N):                             # the labeller's own draw order
            seeds.append(int(rng.integers(2 ** 31))); rng.integers(64)
        fr = {v: [] for v in VIEWS}
        for s in [None] + seeds:
            W.restore_rec(sim, S, i)
            if s is not None:
                W.perception_shift(sim, np.random.default_rng(s))
            for v in VIEWS:
                r.update_scene(sim.data, camera=cm[v]); fr[v].append(r.render().copy())
        for v in VIEWS:
            with torch.no_grad():
                t = dino_tokens(enc, np.stack(fr[v]), "cuda").float().reshape(U.N + 1, 784, 384)
            ref[v][j] = t[0].cpu().numpy(); raw[v][j * U.N:(j + 1) * U.N] = t[1:].cpu().numpy()
            if j < 3:
                from PIL import Image
                Image.fromarray(fr[v][0]).save(RES / f"view_{v}_{c}_{j}.png")
        Y += list(y); G += [j] * U.N; CF += [P.CONFIGS.index(c)] * U.N; PH += [ph] * U.N
        if j % 100 == 99:
            W.log("rendered", j + 1, "/", n)
    for v in VIEWS:
        raw[v].flush(); np.save(OUT / f"ref_{v}.npy", ref[v])
    np.savez(OUT / "meta.npz", y=np.array(Y), g=np.array(G), cfg=np.array(CF), phase=np.array(PH))
    for c in P.CONFIGS:                                  # one sample image per view and layout for the user
        j = next(n_ for n_, x in enumerate(pk) if x[0][1] == c)
    W.log("view probe: rendered", n * (U.N + 1) * len(VIEWS), "frames")


def probe():
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    M = np.load(OUT / "meta.npz"); y, g, cfg, ph = M["y"].astype(bool), M["g"], M["cfg"], M["phase"]; n = len(y); dev = "cuda"; grams, rel = {}, {}
    for v in VIEWS:
        raw = np.load(OUT / f"raw_{v}.npy", mmap_mode="r"); ref = torch.as_tensor(np.load(OUT / f"ref_{v}.npy")).float()
        tok = ref.reshape(-1, 384); tok = tok[torch.randperm(len(tok), generator=torch.Generator().manual_seed(0))[:200000]].to(dev)
        mean = tok.mean(0); _, _, Vh = torch.pca_lowrank(tok - mean, q=8, center=False, niter=4); basis = Vh[:, :8]; sd = ((tok - mean) @ basis).std(0)
        feats = {"raw": [], "pca8": []}; mag = []
        for b in range(0, n, 256):
            x = torch.as_tensor(np.asarray(raw[b:b + 256])).float().to(dev); r0 = ref[g[b:b + 256]].to(dev); d = x - r0
            mag.append((d.norm(dim=-1).mean(1) / r0.norm(dim=-1).mean(1)).cpu())
            feats["raw"].append(d.reshape(len(d), -1).half().cpu()); feats["pca8"].append(((d @ basis) / sd).reshape(len(d), -1).cpu())
        rel[v] = float(torch.cat(mag).mean())
        for enc in ("raw", "pca8"):
            X = torch.cat(feats[enc]); K = torch.zeros(n, n, device=dev)
            for a in range(0, n, 1000):
                xa = X[a:a + 1000].float().to(dev)
                for b in range(0, n, 1000):
                    K[a:a + 1000, b:b + 1000] = xa @ X[b:b + 1000].float().to(dev).T
            grams[(v, enc)] = (K / K.diagonal().mean()).cpu()
        del feats
    out = {"decisions": int(len(set(g))), "copies": int(n), "share_of_copies_going_wrong": round(float(y.mean()), 3),
           "decisions_per_layout": {c: int(len(set(g[cfg == i]))) for i, c in enumerate(P.CONFIGS)},
           "feature_change_from_the_copy_shift_relative_to_feature_size": {v: round(rel[v], 4) for v in VIEWS}, "auroc": {}}
    for enc in ("pca8", "raw"):
        for name, vs in CANDS.items():
            K = sum(grams[(v, enc)] for v in vs).double(); w, V = torch.linalg.eigh(K.to(dev)); Z = (V[:, -256:] * w[-256:].clamp(min=0).sqrt()).float().cpu().numpy()
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
            p = cross_val_predict(clf, Z, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
            out["auroc"][f"{enc} | {name}"] = {"pooled": W.auroc(y, p), **{c: W.auroc(y[cfg == i], p[cfg == i]) for i, c in enumerate(P.CONFIGS)},
                                                "lower_phase_only": W.auroc(y[ph == "lower"], p[ph == "lower"])}
            print(enc, "|", name, out["auroc"][f"{enc} | {name}"], flush=True)
    (RES / "view_probe.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "auroc"}, indent=1))


if __name__ == "__main__":
    {"render": render, "probe": probe}[sys.argv[1]]()
