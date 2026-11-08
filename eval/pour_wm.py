"""POUR stage 1 (results/pour/pour_protocol.json stage1): a label-free world model of the pour scene, and the offline gate
(does its split test find the real spill forks without flagging clean pours?).

Pipeline (all label-free; real spill labels are used only by the gate):
  record  expert closed loop at the chosen bowl, 2x noise: every decision's snapshot + plan (-> runs/<tag>/ep<seed>.npz)
  pca     DINOv2 token PCA (8 channels) fitted on fixed-camera frames of the PCA episodes (-> pca_pour.pt)
  data    futures from saved decision states (closedloop_data.py's format): K = 8 per state, each from the true state with
          the bowl shifted by its own perception draw (balls in the bowl move with it), the expert's plan (H8 / H15
          alternating, lookahead_check.horizon_actions) with 2x execution snippets, frames at step3_data.FRAME_INDEX
  train   fast_train (deterministic, batch 128 x 7500) with object-free Gauss-TE starts fitted on this data's (z0k - z0)
  gate    fresh episodes: real labels (stage-0 fork check: 32 copies + 20 hold) vs the model's split test on 64 futures

usage: python3 eval/pour_wm.py record <tag> <seed0> <n>;  pca;  data;  train [name];  gate <seed0> <n> [name];  grade [name]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import pour_task as P  # noqa: E402


def _offline_hub():
    """torch.hub asks GitHub for a repo's default branch on every load (HTTP 503 seen 2026-11-08); pin 'main', which is the
    cached facebookresearch_dinov2_main, so long unattended runs never need the network"""
    import torch.hub as th
    if getattr(th, "_pour_offline", False):
        return
    orig = th._parse_repo_info
    th._parse_repo_info = lambda github: (*github.split("/")[:2], "main") if ":" not in github else orig(github)
    th._pour_offline = True

VIEW = os.environ.get("POUR_VIEW", "top")          # stage 0b (pour_protocol.json): "side" sees the table around the bowl
V1 = ROOT / "results/program_b" / ("pour_v1" if (P.VARIANT, VIEW) == ("", "top") else f"pour_{P.VARIANT or 'base'}_{VIEW}")
RUNS = ROOT / "results/program_b" / (f"pour_{P.VARIANT}" if P.VARIANT else "pour_v1") / "runs"
PCA_FILE = V1 / "pca_pour.pt"
BOWL_MM = (30 if not P.VARIANT else json.loads((P.OUT / "select.json").read_text())["chosen_bowl_mm"]   # stage 0's size rule
           if (P.OUT / "select.json").exists() or not P.VARIANT else round(P.BOWL_HALF * 1000))
CAMERA = {"top": dict(lookat=(0.56, 0.06, 0.47), distance=0.5, azimuth=180.0, elevation=-55.0),
          "side": dict(lookat=(0.53, 0.07, 0.44), distance=0.40, azimuth=150.0, elevation=-45.0)}[VIEW]
SEED = 20261700
K = 8
YAW_SD = np.radians(1.5)                           # bowl yaw perception sd
N_TRAIN, N_VAL = int(os.environ.get("POUR_N_TRAIN", 3000)), int(os.environ.get("POUR_N_VAL", 300))
TRAIN_TAG, VAL_FROM = "wm", 52130                  # record wm 52000 150: episodes < 52130 train, >= 52130 val


def camera(mujoco):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAMERA["lookat"]; cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]
    return cam


def tilt_cmd(sim):
    return 2 * sim.tilt / P.TILT_MAX - 1


def start_vec(sim):
    """proprioception for the model's actions: site xyz + current tilt command"""
    return np.r_[sim.data.site_xpos[sim.site], tilt_cmd(sim)].astype(np.float32)


def augment(actions, start=None):
    """actions (K, 38, 4) -> per model step (K, 19, 8): the two commands, as model_OIL (no proprioception; amendment
    2026-11-08 07:55, before training: the 8-D layout keeps lsf.py / irrm2.py / cbf_filter.py's model calls unchanged)"""
    import step3_world_model as wm
    return np.asarray(actions, np.float32).reshape(len(actions), wm.STEPS, 8)


# ------------------------------------------------------------------------------------------------ record
def record_job(args):
    seed, tag = args
    import uncertainty_monitor_dev as um
    out = RUNS / tag / f"ep{seed}.npz"
    if out.exists():
        return seed, "exists"
    P.set_bowl(BOWL_MM); sim = P.PourSim()
    try:
        sim.reset(seed); ex = P.Expert(seed)
        snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
        S = {k: [] for k in ("state", "target", "tilt", "plan16", "chunk_index", "spilled0", "phase_k", "moving", "start")}
        for c in range(P.MAX_CHUNKS):
            plan = ex.plan(sim)
            st, tg, tl = sim.snapshot()
            S["state"].append(st); S["target"].append(tg); S["tilt"].append(tl)
            S["plan16"].append(np.vstack([np.r_[sim.target, tilt_cmd(sim)][None], plan[:15]]).astype(np.float32))
            S["chunk_index"].append(c); S["spilled0"].append(int((P.ball_state(sim) == 2).sum()))
            S["phase_k"].append(ex.k); S["moving"].append(bool(ex.moving)); S["start"].append(start_vec(sim))
            nz = snippets[rng.integers(len(snippets))] * 2.0
            for j, a in enumerate(plan[:8]):
                a = a.copy(); a[:3] -= nz[j]; sim.execute(a)
            ex.advance(8)
            if ex.done():
                break
        for _ in range(20):
            sim.execute(np.r_[sim.target, -1.0])
        res = P.outcome(sim)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.array(v) for k, v in S.items()}, outcome=json.dumps(res))
        return seed, res
    finally:
        sim.close()


def record(tag, seed0, n):
    for seed, res in P.pool_map(record_job, [(s, tag) for s in range(seed0, seed0 + n)]):
        pass
    print("recorded", tag, n, flush=True)


# ------------------------------------------------------------------------------------------------ futures
def perturb_bowl(sim, rng):
    """shift the bowl by a perception draw (xy ~ N(0, PERC_SIGMA), yaw ~ N(0, 1.5 deg)); balls inside move rigidly with it.
    Returns d (18,) in the 3-block layout's slots: [dx, dy, 0, 0 x 6 | 0, 0, dyaw, 0 x 6]"""
    m, d, mj = sim.model, sim.data, sim.mj
    st = P.ball_state(sim)
    dx, dy = rng.normal(0, P.PERC_SIGMA, 2); dyaw = rng.normal(0, YAW_SD)
    pb = d.xpos[sim.bowl].copy(); Rz = np.array([[np.cos(dyaw), -np.sin(dyaw), 0], [np.sin(dyaw), np.cos(dyaw), 0], [0, 0, 1]])
    q = P.quat_axis([0, 0, 1], dyaw)
    for b in [sim.bowl] + [b for b, s in zip(sim.balls, st) if s == 1]:
        a = P.free_adr(sim, b)
        d.qpos[a:a + 3] = pb + Rz @ (d.qpos[a:a + 3] - pb) + [dx, dy, 0]
        new = np.zeros(4); mj.mju_mulQuat(new, q, d.qpos[a + 3:a + 7].copy()); d.qpos[a + 3:a + 7] = new
    mj.mj_forward(m, d)
    return np.r_[dx, dy, 0, np.zeros(6), 0, 0, dyaw, np.zeros(6)].astype(np.float32)


def restore_rec(sim, S, i):
    sim.restore((S["state"][i], S["target"][i], float(S["tilt"][i])))


def data_job(args):
    import traceback
    try:
        return args[0], _data_job(args), None
    except Exception:
        return args[0], None, traceback.format_exc()


def _data_job(args):
    (e, c), split = args
    import mujoco
    import torch
    import lookahead_check as la
    import step3_data as sd
    import uncertainty_monitor_dev as um
    path = V1 / split / f"ep{e}_s{c}.npz"
    if path.exists():
        return "exists"
    g = globals()
    if "_W" not in g:
        P.set_bowl(BOWL_MM); sim = P.PourSim()
        g["_W"] = (sim, mujoco.Renderer(sim.model, height=384, width=384), camera(mujoco), Latent())
    sim, r, cam, latent = g["_W"]
    S = dict(np.load(RUNS / TRAIN_TAG / f"ep{e}.npz")); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    snippets = np.load(um.BENCH)["snippets"]; plan = S["plan16"][i]
    restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); true_start = r.render().copy()
    starts, frames, acts, ds = [], [], [], []
    for k in range(K):
        hz = "H8" if k % 2 == 0 else "H15"
        rng = np.random.default_rng([SEED, e, c, k]); j = int(rng.integers(64))
        restore_rec(sim, S, i); ds.append(perturb_bowl(sim, rng))
        r.update_scene(sim.data, camera=cam); starts.append(r.render().copy())
        cmds = la.horizon_actions(plan, hz, la.noise_for(snippets, j) * 2.0)
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        acts.append(cmds)
    z = latent(np.concatenate([true_start[None], np.stack(starts), np.stack(frames)]))
    torch.cuda.empty_cache()
    D = np.stack(ds)
    np.savez(path.with_suffix(".tmp.npz"), z0=z[0], z0k=z[1:1 + K], z=z[1 + K:].reshape(K, len(sd.FRAME_INDEX), 28, 28, 8),
             d_pos=D[:, :9], d_rot=D[:, 9:], actions=np.stack(acts), start=S["start"][i], phase_k=S["phase_k"][i],
             frame_index=np.array(sd.FRAME_INDEX))
    path.with_suffix(".tmp.npz").replace(path)
    return "ok"


def selection():
    rng = np.random.default_rng(SEED); keys = []
    for p in sorted((RUNS / TRAIN_TAG).glob("ep*.npz")):
        e = int(p.stem[2:])
        with np.load(p) as f:
            keys += [(e, int(c)) for c in f["chunk_index"]]
    sel = {}
    for split, cond, n in (("train", lambda e: e < VAL_FROM, N_TRAIN), ("val", lambda e: e >= VAL_FROM, N_VAL)):
        ks = [k for k in keys if cond(k[0])]
        for i in rng.permutation(len(ks))[:n]:
            sel[ks[i]] = split
    return sel


def data(workers=int(os.environ.get("POUR_WORKERS", 6))):
    import multiprocessing as mp
    for d in ("train", "val"):
        (V1 / d).mkdir(parents=True, exist_ok=True)
    sf = V1 / "selection.json"
    if sf.exists():
        sel = {tuple(map(int, k.split(":"))): v for k, v in json.loads(sf.read_text()).items()}
    else:
        sel = selection(); sf.write_text(json.dumps({f"{e}:{c}": v for (e, c), v in sel.items()}) + "\n")
    jobs = sorted(sel.items()); fails = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for n, (key, res, err) in enumerate(pool.imap_unordered(data_job, jobs), 1):
            if err:
                fails.append(key); print(err, flush=True)
            if n % 100 == 0 or n == len(jobs):
                print(f"data {n}/{len(jobs)}", flush=True)
    print("done", len(jobs), "failures", len(fails), flush=True)


# ------------------------------------------------------------------------------------------------ latent / PCA
class Latent:
    """fixed-camera frames (N, 384, 384, 3) uint8 -> standardised (N, 28, 28, 8) float16 with the pour PCA"""

    def __init__(self, device="cuda"):
        import torch
        from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
        _offline_hub()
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
    """8-channel PCA of DINOv2 tokens over frames of the PCA episodes: each sampled decision's true start and its noisy
    nominal look-ahead (H15) at 5 frame indices"""
    import mujoco
    import torch
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    P.set_bowl(BOWL_MM); sim = P.PourSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = camera(mujoco)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng(SEED + 1)
    keys = []
    for p in sorted((RUNS / tag).glob("ep*.npz")):
        with np.load(p) as f:
            keys += [(p, i) for i in range(len(f["chunk_index"]))]
    pick = [keys[i] for i in rng.permutation(len(keys))[:n_states]]
    _offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    frames = []
    for p, i in pick:
        S = dict(np.load(p)); restore_rec(sim, S, i)
        r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        cmds = la.horizon_actions(S["plan16"][i], "H15", la.noise_for(snippets, int(rng.integers(64))) * 2.0)
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in (5, 13, 21, 29, 37):
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        if len(frames) >= 60:
            tok = dino_tokens(enc, np.stack(frames), "cuda").double().reshape(-1, 384)
            s1 += tok.sum(0); s2 += tok.T @ tok; n += len(tok); frames = []
    if frames:
        tok = dino_tokens(enc, np.stack(frames), "cuda").double().reshape(-1, 384); s1 += tok.sum(0); s2 += tok.T @ tok; n += len(tok)
    mean = s1 / n; cov = s2 / n - torch.outer(mean, mean)
    w, v = torch.linalg.eigh(cov); basis = v[:, -8:].flip(1)
    var = w[-8:].flip(0)
    saved = {"mean": mean.float().cpu(), "basis": basis.float().cpu(), "z_mean": torch.zeros(8), "z_std": var.sqrt().float().cpu()}
    V1.mkdir(parents=True, exist_ok=True); torch.save(saved, PCA_FILE)
    print("pca tokens", n, "explained top8", round(float(w[-8:].sum() / w.sum()), 4), flush=True)


# ------------------------------------------------------------------------------------------------ train
def load_split(split):
    import torch
    states = []
    for path in sorted((V1 / split).glob("ep*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as f:
            n = len(f["z"])
            states.append({"z0": torch.from_numpy(f["z0"]), "z": torch.from_numpy(f["z"]), "z0k": torch.from_numpy(f["z0k"]),
                           "actions": torch.from_numpy(augment(f["actions"], f["start"])), "d": torch.zeros(n, 18)})
    return states


def gauss_te():
    import torch
    import phase2_models as pm
    import phase2_p0 as p0
    p0.OUT = V1
    if not (V1 / "Gauss_TE.pt").exists():
        p0.fit_te(load_split("train"))
    return pm.GaussTE(torch.load(V1 / "Gauss_TE.pt"))


def train(name="POUR"):
    import fast_train as ft
    states = load_split("train"); te = gauss_te()
    F = sum(len(s["z"]) for s in states)
    (V1 / "model").mkdir(exist_ok=True)
    m = ft.train(name, V1 / "model", states, lambda rng, b: rng.integers(F, size=b), start_fn=te)
    log = json.loads((V1 / "model" / f"model_{name}_log.json").read_text())
    print("trained", name, "states", len(states), "futures", F, "undertrained", ft.undertrained(log), flush=True)
    return m


def val_error(name="POUR"):
    """mean squared latent error at hold 10 / 30 on val futures from the rendered perturbed starts (reported)"""
    import torch
    import step3_world_model as wm
    model = wm.WorldModel.load(V1 / "model" / f"model_{name}.pt"); errs = {wm.HOLD10: [], wm.HOLD30: []}
    for s in load_split("val"):
        z = s["z0k"].float().cuda(); a = s["actions"].cuda()
        with torch.no_grad():
            for t in range(wm.STEPS):
                z = model.step(z, a[:, t])
                if t in errs:
                    errs[t].append(float(((z - s["z"][:, t].float().cuda()) ** 2).mean()))
    return {"hold10": round(float(np.mean(errs[wm.HOLD10])), 5), "hold30": round(float(np.mean(errs[wm.HOLD30])), 5)}


# ------------------------------------------------------------------------------------------------ gate
def real_labels(sim, S, i, snippets, rng):
    """stage-0 fork-check label: 32 copies of the executed chunk (plan rows 1-8) with fresh 2x snippets + 20 hold"""
    chunk = S["plan16"][i][1:9]; sp = []
    for c in range(32):
        restore_rec(sim, S, i); noise = snippets[rng.integers(len(snippets))] * 2.0
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= noise[j]; sim.execute(a)
        for _ in range(P.HOLD):
            sim.execute(np.r_[sim.target, chunk[-1][3]])
        sp.append(int((P.ball_state(sim) == 2).sum()) - int(S["spilled0"][i]))
    return int(sum(n >= P.SPILL_MIN for n in sp))


def label_job(args):
    seed, tag = args
    import uncertainty_monitor_dev as um
    S = dict(np.load(RUNS / tag / f"ep{seed}.npz")); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261108, 9, seed]); P.set_bowl(BOWL_MM); sim = P.PourSim()
    try:
        return seed, [real_labels(sim, S, i, snippets, rng) for i in range(len(S["chunk_index"]))]
    finally:
        sim.close()


def gate(seed0, n, name="POUR", tag="gate"):
    """W1 / W2 rows: real labels (CPU pool) and the model's split test (64 futures: Gauss-TE starts from the camera latent,
    the expert's plan H15 with execution snippets x s, s = 1 and 2)"""
    import mujoco
    import torch
    import hj_margin as hm
    import lookahead_check as la
    import step3_world_model as wm
    import uncertainty_monitor_dev as um
    seeds = list(range(seed0, seed0 + n))
    record(tag, seed0, n)
    labels = dict(P.pool_map(label_job, [(s, tag) for s in seeds]))
    model = wm.WorldModel.load(V1 / "model" / f"model_{name}.pt"); te = gauss_te(); lat = Latent()
    P.set_bowl(BOWL_MM); sim = P.PourSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = camera(mujoco)
    snippets = np.load(um.BENCH)["snippets"]; rows = []
    for e in seeds:
        S = dict(np.load(RUNS / tag / f"ep{e}.npz"))
        for i in range(len(S["chunk_index"])):
            restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam)
            z0 = torch.as_tensor(lat(r.render()[None])[0], device="cuda").float()
            row = {"ep": e, "k": int(S["chunk_index"][i]), "spill": labels[e][i], "phase_k": int(S["phase_k"][i]),
                   "moving": bool(S["moving"][i])}
            for s in (1.0, 2.0):
                gen = torch.Generator(device="cuda").manual_seed(int(SEED + e * 100 + i))
                st = te(z0[None].expand(64, -1, -1, -1), generator=gen)
                acts = np.stack([la.horizon_actions(S["plan16"][i], "H15", la.noise_for(snippets, j) * s) for j in range(64)])
                pairs = torch.as_tensor(augment(acts, S["start"][i]), device="cuda")
                z = st.float(); ends = {}
                with torch.no_grad():
                    for t in range(wm.STEPS):
                        z = model.step(z, pairs[:, t]).float()
                        if t in (wm.HOLD10, wm.HOLD30):
                            ends[t] = z.reshape(1, 64, -1)
                a10, a30 = hm.split_stats(ends[wm.HOLD10]), hm.split_stats(ends[wm.HOLD30])
                row[f"s{s:g}"] = {"ok10": bool(a10["ok"][0]), "ok30": bool(a30["ok"][0]), "D10": float(a10["D"][0]), "D30": float(a30["D"][0])}
            rows.append(row)
        print(e, [(x["spill"], round(x["s2"]["D30"], 2)) for x in rows if x["ep"] == e], flush=True)
    sim.close()
    (ROOT / "results/pour" / f"wm_rows_{name}.json").write_text(json.dumps(rows))


def grade(name="POUR"):
    from sklearn.metrics import roc_auc_score
    R = json.loads((ROOT / "results/pour" / f"wm_rows_{name}.json").read_text())
    fork = np.array([0 < r["spill"] < 32 for r in R])
    clean_pour = np.array([r["spill"] == 0 and not r["moving"] and P.TILT_STEPS <= r["phase_k"] < P.TILT_STEPS + P.HOLD_STEPS for r in R])
    out = {"protocol": "results/pour/pour_protocol.json stage1", "model": name, "states": len(R), "forks": int(fork.sum()),
           "clean_pour_states": int(clean_pour.sum())}
    for s in ("s1", "s2"):
        D = np.array([r[s]["D30"] for r in R]); fl = np.array([r[s]["ok10"] and r[s]["ok30"] for r in R])
        out[s] = {"auroc_D30_vs_fork": round(float(roc_auc_score(fork, D)), 4) if 0 < fork.sum() < len(R) else None,
                  "flag_rate_forks": round(float(fl[fork].mean()), 4) if fork.any() else None,
                  "flag_rate_nonfork": round(float(fl[~fork].mean()), 4),
                  "flag_rate_clean_pour": round(float(fl[clean_pour].mean()), 4) if clean_pour.any() else None}
    out["W1"] = bool(out["s2"]["auroc_D30_vs_fork"] is not None and out["s2"]["auroc_D30_vs_fork"] >= 0.70)
    out["W2"] = bool(out["s2"]["flag_rate_clean_pour"] is not None and out["s2"]["flag_rate_clean_pour"] <= 0.20)
    out["pass"] = out["W1"] and out["W2"]
    try:
        out["val_latent_error"] = val_error(name)
    except Exception as ex:                                   # reported only
        out["val_latent_error"] = str(ex)
    (ROOT / "results/pour" / f"wm_result_{name}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)
    print(f"W_PASS={int(out['pass'])}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(a[1], int(a[2]), int(a[3]))
    elif a[0] == "pca":
        pca()
    elif a[0] == "data":
        data()
    elif a[0] == "train":
        train(*(a[1:2]))
    elif a[0] == "gate":
        gate(int(a[1]), int(a[2]), *(a[3:4]))
    elif a[0] == "grade":
        grade(*(a[1:2]))
