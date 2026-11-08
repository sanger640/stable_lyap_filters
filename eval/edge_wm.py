"""EDGE stage 0 representation check (results/edge/edge_protocol.json stage0): recordings, the edge token PCA and the
split test on REAL rendered futures (the ceiling that Jenga passes at 97.5% / 3.7%, results/jenga/lookahead_ceiling.json).

usage: python3 eval/edge_wm.py record <tag> <seed0> <n>;  pca;  ceiling <tag>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import edge_task as E  # noqa: E402
import pour_wm as PW  # noqa: E402  (offline torch.hub pin)

V1 = ROOT / "results/program_b/edge_v1"
RUNS = V1 / "runs"
PCA_FILE = V1 / "pca_edge.pt"
SEED = 20261800
COPIES, LABEL_AT, F1, F2 = 32, 8 + E.HOLD, 8 + 10, 8 + 30


def margin_mm():
    return json.loads((E.OUT / "select.json").read_text())["chosen_margin_mm"]


def camera(mujoco):
    c = E.CAMERA; cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = c["lookat"]; cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
    return cam


def record_job(args):
    seed, tag, mm = args
    out = RUNS / tag / f"ep{seed}.npz"
    if out.exists():
        return seed, "exists"
    sim = E.EdgeSim(); rec = []
    try:
        res = E.run_episode(sim, seed, 2.0, mm / 1000, rec)
        S = {"state": [r["snap"][0] for r in rec], "target": [r["snap"][1] for r in rec], "gripper": [r["snap"][2] for r in rec],
             "plan16": [np.vstack([np.r_[r["snap"][1], 1.0][None], r["plan"][:15]]).astype(np.float32) for r in rec],
             "chunk_index": [r["k"] for r in rec], "phase": [r["phase"] for r in rec]}
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.array(v) for k, v in S.items()}, outcome=json.dumps(res))
        return seed, res
    finally:
        sim.close()


def record(tag, seed0, n):
    mm = margin_mm()
    E.pool_map(record_job, [(s, tag, mm) for s in range(seed0, seed0 + n)])
    print("recorded", tag, n, flush=True)


def restore_rec(sim, S, i):
    sim.restore((S["state"][i], S["target"][i], float(S["gripper"][i])))


class Latent:
    """fixed-camera frames (N, 384, 384, 3) uint8 -> standardised (N, 28, 28, 8) float16 with the edge PCA"""

    def __init__(self, device="cuda"):
        import torch
        from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
        PW._offline_hub()
        s = torch.load(PCA_FILE, map_location=device)
        self.mean, self.basis, self.z_mean, self.z_std = (s[k].to(device) for k in ("mean", "basis", "z_mean", "z_std"))
        self.encoder = load_world_model(DEFAULT_CHECKPOINT, device).encoder; self.device = device

    def __call__(self, frames):
        from jenga_vjepa_encode import dino_tokens
        out = []
        for i in range(0, len(frames), 64):
            tokens = dino_tokens(self.encoder, np.asarray(frames[i:i + 64]), self.device)
            z = ((tokens - self.mean) @ self.basis - self.z_mean) / self.z_std
            out.append(z.reshape(len(z), 28, 28, 8).cpu().numpy().astype(np.float16))
        return np.concatenate(out)


def pca(tag="pca", n_states=400):
    """8-channel PCA of DINOv2 tokens over the pca episodes' frames (as pour_wm.pca)"""
    import mujoco
    import torch
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    sim = E.EdgeSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = camera(mujoco)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng(SEED + 1)
    keys = []
    for p in sorted((RUNS / tag).glob("ep*.npz")):
        with np.load(p) as f:
            keys += [(p, i) for i in range(len(f["chunk_index"]))]
    pick = [keys[i] for i in rng.permutation(len(keys))[:n_states]]
    PW._offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    frames = []

    def add(fr):
        nonlocal s1, s2, n
        tok = dino_tokens(enc, np.stack(fr), "cuda").double().reshape(-1, 384); s1 += tok.sum(0); s2 += tok.T @ tok; n += len(tok)
    for p, i in pick:
        S = dict(np.load(p)); restore_rec(sim, S, i)
        r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        for t, a in enumerate(la.horizon_actions(S["plan16"][i], "H15", la.noise_for(snippets, int(rng.integers(64))) * 2.0)):
            sim.execute(a)
            if t in (5, 13, 21, 29, 37):
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        if len(frames) >= 60:
            add(frames); frames = []
    if frames:
        add(frames)
    mean = s1 / n; cov = s2 / n - torch.outer(mean, mean)
    w, v = torch.linalg.eigh(cov); basis = v[:, -8:].flip(1); var = w[-8:].flip(0)
    V1.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": mean.float().cpu(), "basis": basis.float().cpu(), "z_mean": torch.zeros(8), "z_std": var.sqrt().float().cpu()}, PCA_FILE)
    print("pca tokens", n, "explained top8", round(float(w[-8:].sum() / w.sum()), 4), flush=True)


def ceiling_job(args):
    seed, i, tag = args
    import mujoco
    import uncertainty_monitor_dev as um
    g = globals()
    if "_W" not in g:
        sim = E.EdgeSim(); g["_W"] = (sim, mujoco.Renderer(sim.model, height=384, width=384), camera(mujoco), Latent())
    sim, r, cam, latent = g["_W"]
    S = dict(np.load(RUNS / tag / f"ep{seed}.npz")); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261108, 41, seed, i]); chunk = S["plan16"][i][1:9]; frames, bad = [], []
    for c in range(COPIES):
        restore_rec(sim, S, i); noise = snippets[rng.integers(len(snippets))] * 2.0
        for t in range(F2):
            if t < 8:
                a = chunk[t].copy(); a[:3] -= noise[t]
            else:
                a = np.r_[sim.target, 1.0].astype(np.float32)
            sim.execute(a)
            if t + 1 == LABEL_AT:
                bad.append(int(E.fallen(sim)))
            if t + 1 in (F1, F2):
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
    fr = np.stack(frames).reshape(COPIES, 2, 384, 384, 3)
    z = latent(fr.reshape(-1, 384, 384, 3)).reshape(COPIES, 2, -1)
    grey = fr.reshape(COPIES, 2, 64, 6, 64, 6, 3).mean((3, 5, 6)).reshape(COPIES, 2, -1) / 255.0
    return seed, i, bad, z.astype(np.float32), grey.astype(np.float32)


def ceiling(tag):
    """every recorded decision whose box has not fallen yet; labels from the same 32 copies (fallen after chunk + 20 hold)"""
    import torch
    import hj_margin as hm
    jobs = []
    for p in sorted((RUNS / tag).glob("ep*.npz")):
        with np.load(p) as S:
            n = len(S["chunk_index"])
        for i in range(n):
            jobs.append((int(p.stem[2:]), i, tag))
    print("decisions", len(jobs), flush=True)
    out = []
    for e, i, bad, z, grey in E.pool_map(ceiling_job, jobs, procs=int(os.environ.get("EDGE_WORKERS", 16))):
        row = {"ep": e, "i": i, "spill": int(sum(bad))}
        for name, X in (("latent", z), ("grey", grey)):
            for j, f in enumerate(("h10", "h30")):
                s = hm.split_stats(torch.as_tensor(X[:, j][None], device="cuda"))
                row[f"{name}_{f}"] = {"ok": bool(s["ok"][0]), "D": float(s["D"][0]), "gain": float(s["gain"][0])}
        out.append(row)
    E.OUT.mkdir(parents=True, exist_ok=True); (E.OUT / "ceiling_rows.json").write_text(json.dumps(out))
    summarize(out)


def summarize(out):
    from sklearn.metrics import roc_auc_score
    fork = np.array([0 < r["spill"] < COPIES for r in out]); clean = np.array([r["spill"] == 0 for r in out]); m = fork | clean
    res = {"protocol": "results/edge/edge_protocol.json stage0", "margin_mm": margin_mm(), "states": len(out), "forks": int(fork.sum()),
           "clean": int(clean.sum()), "all_bad": int(sum(r["spill"] == COPIES for r in out))}
    for name in ("latent", "grey"):
        D30 = np.array([r[f"{name}_h30"]["D"] for r in out]); fl = np.array([r[f"{name}_h10"]["ok"] and r[f"{name}_h30"]["ok"] for r in out])
        res[name] = {"auroc_D30_fork_vs_clean": round(float(roc_auc_score(fork[m], D30[m])), 4) if 0 < fork.sum() < m.sum() else None,
                     "flag_forks": round(float(fl[fork].mean()), 4) if fork.any() else None,
                     "flag_clean": round(float(fl[clean].mean()), 4) if clean.any() else None}
    a = res["latent"]
    res["C1_auroc_ge_0.80"] = bool(a["auroc_D30_fork_vs_clean"] is not None and a["auroc_D30_fork_vs_clean"] >= 0.80)
    res["C2_clean_flag_le_0.20"] = bool(a["flag_clean"] is not None and a["flag_clean"] <= 0.20)
    (E.OUT / "ceiling.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)
    print(f"CEIL_PASS={int(res['C1_auroc_ge_0.80'] and res['C2_clean_flag_le_0.20'])}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(a[1], int(a[2]), int(a[3]))
    elif a[0] == "pca":
        pca()
    elif a[0] == "ceiling":
        ceiling(a[1])
