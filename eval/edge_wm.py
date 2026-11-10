"""EDGE stage 0 representation check (results/edge/edge_protocol.json stage0): recordings, the edge token PCA and the
split test on REAL rendered futures (the ceiling that Jenga passes at 97.5% / 3.7%, results/jenga/lookahead_ceiling.json).

Stage 1 (registered separately, only if stage 0 passes): the pour stage-1 recipe on edge futures (data, train, gate, grade);
model training / Gauss-TE / load_split reuse eval/pour_wm.py with its folder pointed at results/program_b/edge_v1.

usage: python3 eval/edge_wm.py record <tag> <seed0> <n>;  pca;  ceiling <tag>;  data;  train;  gate <seed0> <n>;  grade"""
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

V1 = Path(os.environ.get("EDGE_WM_V1", ROOT / "results/program_b/edge_v1"))   # KONE1: the 1-future arm's own folder
RUNS = V1 / "runs"
PCA_FILE = ROOT / "results/program_b/edge_v1" / "pca_edge.pt"                  # one edge PCA for every arm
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
        res = E.run_episode(sim, seed, float(os.environ.get("EDGE_NOISE", 2.0)), mm / 1000, rec)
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


# ------------------------------------------------------------------------------------------------ stage 1
K, YAW_SD = int(os.environ.get("EDGE_K", 8)), np.radians(1.5)          # futures per state (KONE1: 1)
N_TRAIN, N_VAL = int(os.environ.get("EDGE_N_TRAIN", 3000)), int(os.environ.get("EDGE_N_VAL", 300))
TRAIN_TAG = os.environ.get("EDGE_TRAIN_TAG", "wm")
VAL_FROM = int(os.environ.get("EDGE_VAL_FROM", 64540))   # record wm 64000 600: episodes < 64540 train, >= 64540 val


def perturb_box(sim, rng):
    """shift the box by a perception draw (xy ~ N(0, PERC_SIGMA), yaw ~ N(0, 1.5 deg)) unless it has fallen"""
    if E.fallen(sim):
        return np.zeros(18, np.float32)
    d = sim.data; a = E.obj_adr(sim)
    dx, dy = rng.normal(0, E.PERC_SIGMA, 2); dyaw = rng.normal(0, YAW_SD)
    d.qpos[a:a + 2] += [dx, dy]
    new = np.zeros(4); sim.mj.mju_mulQuat(new, E.quat_z(dyaw), d.qpos[a + 3:a + 7].copy()); d.qpos[a + 3:a + 7] = new
    sim.mj.mj_forward(sim.model, d)
    return np.r_[dx, dy, 0, np.zeros(6), 0, 0, dyaw, np.zeros(6)].astype(np.float32)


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
        sim = E.EdgeSim(); g["_W"] = (sim, mujoco.Renderer(sim.model, height=384, width=384), camera(mujoco), Latent())
    sim, r, cam, latent = g["_W"]
    S = dict(np.load(RUNS / TRAIN_TAG / f"ep{e}.npz")); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    snippets = np.load(um.BENCH)["snippets"]; plan = S["plan16"][i]
    restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); true_start = r.render().copy()
    starts, frames, acts, ds = [], [], [], []
    for k in range(K):
        hz = "H8" if (k + (c if K == 1 else 0)) % 2 == 0 else "H15"         # K = 1: alternate by decision
        rng = np.random.default_rng([SEED, e, c, k]); j = int(rng.integers(64))
        restore_rec(sim, S, i); ds.append(perturb_box(sim, rng))
        r.update_scene(sim.data, camera=cam); starts.append(r.render().copy())
        cmds = la.horizon_actions(plan, hz, la.noise_for(snippets, j) * 2.0)
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        acts.append(cmds)
    z = latent(np.concatenate([true_start[None], np.stack(starts), np.stack(frames)]))
    torch.cuda.empty_cache(); D = np.stack(ds)
    np.savez(path.with_suffix(".tmp.npz"), z0=z[0], z0k=z[1:1 + K], z=z[1 + K:].reshape(K, len(sd.FRAME_INDEX), 28, 28, 8),
             d_pos=D[:, :9], d_rot=D[:, 9:], actions=np.stack(acts), start=np.r_[S["target"][i], 1.0].astype(np.float32),
             phase_k=0, frame_index=np.array(sd.FRAME_INDEX))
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


def data(workers=int(os.environ.get("EDGE_WORKERS", 16))):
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


def _pw():
    """pour_wm's training / Gauss-TE / split loader, pointed at the edge folder"""
    PW.V1 = V1
    return PW


def train(name="EDGE"):
    return _pw().train(name)


GATE_H = os.environ.get("EDGE_GATE_H", "H15")      # model-score horizon (stage 1: H15; diagnostic / stage 1b: H8 = the label's chunk)


def gate(seed0, n, name="EDGE", tag="gate", labels=None, out=None):
    """real labels (stage-0 fork check on every gate decision, CPU pool) and the model's split test (64 futures from
    Gauss-TE starts around the camera latent, the expert's plan H15 with execution snippets x s, s = 1 and 2)"""
    import mujoco
    import torch
    import hj_margin as hm
    import step3_world_model as wm
    import uncertainty_monitor_dev as um
    import lookahead_check as la
    seeds = list(range(seed0, seed0 + n))
    if labels is None:
        record(tag, seed0, n)
        jobs = [(e, i, tag) for e in seeds for i in range(len(np.load(RUNS / tag / f"ep{e}.npz")["chunk_index"]))]
        labels = {(e, i): int(sum(b)) for e, i, b in E.pool_map(label_job, jobs)}
    pw = _pw(); model = wm.WorldModel.load(V1 / "model" / f"model_{name}.pt"); te = pw.gauss_te(); lat = Latent()
    sim = E.EdgeSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = camera(mujoco)
    snippets = np.load(um.BENCH)["snippets"]; rows = []
    for e in seeds:
        S = dict(np.load(RUNS / tag / f"ep{e}.npz"))
        for i in range(len(S["chunk_index"])):
            restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam)
            z0 = torch.as_tensor(lat(r.render()[None])[0], device="cuda").float()
            row = {"ep": e, "k": int(S["chunk_index"][i]), "spill": labels[(e, i)], "phase": str(S["phase"][i]), "fallen0": bool(E.fallen(sim))}
            for s in (1.0, 2.0):
                gen = torch.Generator(device="cuda").manual_seed(int(SEED + e * 100 + i))
                st = te(z0[None].expand(64, -1, -1, -1), generator=gen)
                acts = np.stack([la.horizon_actions(S["plan16"][i], GATE_H, la.noise_for(snippets, j) * s) for j in range(64)])
                pairs = torch.as_tensor(pw.augment(acts), device="cuda")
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
    (E.OUT / (out or f"wm_rows_{name}.json")).write_text(json.dumps(rows))


def rescore(h, name="EDGE"):
    """diagnostic: the stage-1 gate decisions re-scored with horizon h, real labels reused -> wm_rows_<name>_<h>.json"""
    global GATE_H
    GATE_H = h
    R = json.loads((E.OUT / f"wm_rows_{name}.json").read_text()); seeds = sorted({r["ep"] for r in R})
    lab = {}
    for e in seeds:
        S = np.load(RUNS / "gate" / f"ep{e}.npz"); ks = list(S["chunk_index"])
        for r in R:
            if r["ep"] == e:
                lab[(e, ks.index(r["k"]))] = r["spill"]
    gate(seeds[0], len(seeds), name, labels=lab, out=f"wm_rows_{name}_{h}.json")


def label_job(args):
    """stage-0 fork-check label for one gate decision: 32 copies of the executed chunk with fresh 2x snippets + 20 hold"""
    seed, i, tag = args
    import uncertainty_monitor_dev as um
    g = globals()
    if "_L" not in g:
        g["_L"] = E.EdgeSim()
    sim = g["_L"]; S = dict(np.load(RUNS / tag / f"ep{seed}.npz")); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261108, 43, seed, i]); chunk = S["plan16"][i][1:9]; bad = []
    for c in range(32):
        restore_rec(sim, S, i); noise = snippets[rng.integers(len(snippets))] * 2.0
        for j in range(8):
            a = chunk[j].copy(); a[:3] -= noise[j]; sim.execute(a)
        for _ in range(E.HOLD):
            sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
        bad.append(int(E.fallen(sim)))
    return seed, i, bad


def grade(name="EDGE", rows=None):
    from sklearn.metrics import roc_auc_score
    R = [r for r in json.loads((E.OUT / (rows or f"wm_rows_{name}.json")).read_text()) if not r["fallen0"]]
    fork = np.array([0 < r["spill"] < 32 for r in R]); clean_push = np.array([r["spill"] == 0 and r["phase"] == "push" for r in R])
    out = {"protocol": "results/edge/edge_protocol.json stage1", "model": name, "states": len(R), "forks": int(fork.sum()),
           "clean_push_states": int(clean_push.sum())}
    for s in ("s1", "s2"):
        D = np.array([r[s]["D30"] for r in R]); fl = np.array([r[s]["ok10"] and r[s]["ok30"] for r in R])
        out[s] = {"auroc_D30_vs_fork": round(float(roc_auc_score(fork, D)), 4) if 0 < fork.sum() < len(R) else None,
                  "flag_rate_forks": round(float(fl[fork].mean()), 4) if fork.any() else None,
                  "flag_rate_nonfork": round(float(fl[~fork].mean()), 4),
                  "flag_rate_clean_push": round(float(fl[clean_push].mean()), 4) if clean_push.any() else None}
    out["W1"] = bool(out["s2"]["auroc_D30_vs_fork"] is not None and out["s2"]["auroc_D30_vs_fork"] >= 0.70)
    out["W2"] = bool(out["s2"]["flag_rate_clean_push"] is not None and out["s2"]["flag_rate_clean_push"] <= 0.20)
    out["pass"] = out["W1"] and out["W2"]
    (E.OUT / (f"wm_result_{name}.json" if rows is None else "result_" + rows)).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)
    print(f"W_PASS={int(out['pass'])}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(a[1], int(a[2]), int(a[3]))
    elif a[0] == "pca":
        pca()
    elif a[0] == "ceiling":
        ceiling(a[1])
    elif a[0] == "data":
        data()
    elif a[0] == "train":
        train(*a[1:2])
    elif a[0] == "gate":
        gate(int(a[1]), int(a[2]))
    elif a[0] == "grade":
        grade(*a[1:2], *a[2:3])
    elif a[0] == "gate1b":                                                  # stage 1b: fresh gate at H8
        GATE_H = "H8"; gate(63200, 40, tag="gate1b", out="wm_rows_EDGE_1b.json"); grade("EDGE", "wm_rows_EDGE_1b.json")
    elif a[0] == "kone1":                                                   # KONE1 gate: <name> on the stage-1b and stage-1 gates at H8
        GATE_H = "H8"
        for rows, tag, seed0, out in (("wm_rows_EDGE_1b.json", "gate1b", 63200, "1b"), ("wm_rows_EDGE.json", "gate", 63100, "s1")):
            R = json.loads((E.OUT / rows).read_text()); lab = {}
            for e in sorted({r["ep"] for r in R}):
                ks = list(np.load(RUNS / tag / f"ep{e}.npz")["chunk_index"])
                lab.update({(e, ks.index(r["k"])): r["spill"] for r in R if r["ep"] == e})
            gate(seed0, 40, a[1], tag=tag, labels=lab, out=f"wm_rows_{a[1]}_{out}.json"); grade(a[1], f"wm_rows_{a[1]}_{out}.json")
    elif a[0] == "rescore":                                                 # rescore <H8|H15>, then grade EDGE wm_rows_EDGE_<h>.json
        rescore(a[1]); grade("EDGE", f"wm_rows_EDGE_{a[1]}.json")
