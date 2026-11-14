"""PNP5 stage 1 (results/pnp/pnp_protocol.json stage1): play recordings, world-model data, model_PNP and its gates. The edge
stage-1 recipe (eval/edge_wm.py over eval/pour_wm.py / eval/fast_train.py) on the five pick-and-place configurations: ONE
shared camera, the stage-0 PCA (pca_pnp.pt), one model on the union; the configuration is never an input.
  record   <tag> <seed0> <n> [play]   expert episodes of every configuration at PNP_NOISE (1x), every decision state saved
                                      (play: odd seeds carry the +-12 mm target offset) -> runs/<tag>/ep<seed>_<config>.npz
  select                               1000 train + 60 val decision states per configuration (val = later episodes)
  data                                 8 futures per state: perception draw (objects shifted, as edge_wm.perturb_box) +
                                       execution snippet, H8 / H15 alternating, 19 frames, encoded with the stage-0 PCA
  train    <name> <seed>               fast_train, 15000 steps, Gauss-TE starts fitted on this data
  wgate                                W (blocking): open-loop error at the end of the horizon on val futures vs copying the start
  truth    <tag>                       stage-0 fork truth on recorded episodes (32 re-planned noisy copies per decision)
  encode   <tag>                       camera latent of every recorded decision state (single GPU process)
  wfork    <tag>                       W_fork: imagined split statistic (64 futures, H8, Gauss-TE x 1) vs the fork truth
Folders: PNP_V1 (default results/program_b/pnp_v1), PNP_RESULTS (default results/pnp); smoke tests point both elsewhere."""
import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import pnp_task as P  # noqa: E402

V1 = Path(os.environ.get("PNP_V1", ROOT / "results/program_b/pnp_v1"))
RES = Path(os.environ.get("PNP_RESULTS", ROOT / "results/pnp"))
RUNS = V1 / "runs"
PCA_FILE = ROOT / "results/program_b/pnp_v1/pca_pnp.pt"               # the stage-0 PCA, for every folder
NAME = "PNP"
SEED = 20261900
NOISE = float(os.environ.get("PNP_NOISE", 1.0))                       # 1x everywhere in stage 1
K = 8
N_TRAIN, N_VAL = int(os.environ.get("PNP_N_TRAIN", 1000)), int(os.environ.get("PNP_N_VAL", 60))      # per configuration
TRAIN_TAG, VAL_FROM = os.environ.get("PNP_TRAIN_TAG", "play"), int(os.environ.get("PNP_VAL_FROM", 83270))   # record play 83000 300: episodes >= 83270 are val
STEPS = int(os.environ.get("PNP_STEPS", 15000))
COPIES = 32
WORKERS = int(os.environ.get("PNP_WORKERS", 10))                     # GPU pool (rendering + DINOv2)
CPU_WORKERS = int(os.environ.get("PNP_CPU_WORKERS", 24))


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def cpu_sim(config):
    """one simulator per configuration and process with its two built-in renderers (GPU contexts, ~200 MB) closed straight
    away: CPU-only pools hold no GPU memory, GPU workers only their own 384 x 384 renderer"""
    g = globals().setdefault("_CPU", {})
    if config not in g:
        sim = P.PnpSim(config); sim.renderer.close(); sim.segment_renderer.close(); sim.close = lambda: None; g[config] = sim
    return g[config]


def pool_map(fn, jobs, procs=CPU_WORKERS, every=0, what=""):
    import multiprocessing as mp
    out = []
    with mp.get_context("spawn").Pool(procs) as pool:
        for n, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(r)
            if every and (n % every == 0 or n == len(jobs)):
                log(what, f"{n}/{len(jobs)}")
    return out


# ------------------------------------------------------------------------------------------------ record
def run_file(tag, seed, config):
    return RUNS / tag / f"ep{seed}_{config}.npz"


def record_job(args):
    config, seed, tag, play = args
    out = run_file(tag, seed, config)
    if out.exists():
        return seed, "exists"
    sim = P.PnpSim(config); rec = []
    try:
        res = P.run_episode(sim, seed, NOISE, rec, play=play)
        nan3 = np.full(3, np.nan)
        S = {"state": [r["snap"][0] for r in rec], "target": [r["snap"][1] for r in rec], "gripper": [r["snap"][2] for r in rec],
             "orientation": [r["snap"][3] for r in rec], "T": [r["snap"][4] for r in rec],
             "plan16": [np.vstack([np.r_[r["snap"][1], -1.0 if r["snap"][2] > 1.0 else 1.0][None], r["plan"][:15]]).astype(np.float32) for r in rec],
             "chunk_index": [r["k"] for r in rec], "phase": [r["phase"] for r in rec], "fail0": [r["fail0"] for r in rec],
             "ex_i": [r["ex"][0] for r in rec], "ex_wait": [r["ex"][1] for r in rec], "ex_hold": [nan3 if r["ex"][2] is None else r["ex"][2] for r in rec]}
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.array(v) for k, v in S.items()}, offset=rec[0]["expert"].offset, outcome=json.dumps(res)); tmp.replace(out)
        return seed, res
    finally:
        sim.close()


def record(tag, seed0, n, play=False):
    t0 = time.time()
    rows = [r for _, r in pool_map(record_job, [(c, s, tag, play) for s in range(seed0, seed0 + n) for c in P.CONFIGS]) if isinstance(r, dict)]
    for c in P.CONFIGS:
        rc = [r for r in rows if r["config"] == c]
        if rc:
            log("recorded", tag, c, json.dumps(P.summary(rc)))
    log("record", tag, n, "play" if play else "", "wall_s", round(time.time() - t0, 1))


def episodes(tag):
    """[(seed, config, path)] of a tag, sorted"""
    out = []
    for p in sorted((RUNS / tag).glob("ep*.npz")):
        if not p.name.endswith(".tmp.npz"):
            e, c = p.stem[2:].split("_"); out.append((int(e), c, p))
    return out


def restore_rec(sim, S, i):
    sim.restore((S["state"][i], S["target"][i], float(S["gripper"][i]), S["orientation"][i], S["T"][i]))


def expert_at(sim, S, i, seed, rng):
    """the recorded decision's expert with a FRESH perception draw (stage-0 copies: offset + jitter from rng)"""
    hold = None if np.isnan(S["ex_hold"][i]).any() else S["ex_hold"][i].copy()
    return P.Expert(sim, seed, offset=S["offset"]).clone((int(S["ex_i"][i]), int(S["ex_wait"][i]), hold), rng)


def perception_shift(sim, rng):
    """a perception draw as a shifted world (edge_wm.perturb_box's convention): every object moves by its own draw (offset
    N(0, PERC_SIGMA) + jitter N(0, PERC_SIGMA / 3), xy); while the object is held it stays in the hand and the neighbours
    move by their draw minus the object's (the error the placement servo sees). A shift that would push a body into another
    is dropped, and no shift takes a body's centre nearer than 1 cm to the far table edge (or nearer than it already is): a
    perception error must not tip a real object off the table. -> (n objects, 2) applied shifts"""
    d, m, mj = sim.data, sim.model, sim.mj
    e = rng.normal(0, P.PERC_SIGMA, (len(sim.bodies), 2)) + rng.normal(0, P.PERC_SIGMA / 3, (len(sim.bodies), 2))
    if P.held(sim):
        e[1:] -= e[0]; e[0] = 0
    table = sim.table_id
    for n, b in enumerate(sim.bodies):
        if not e[n].any():
            continue
        a = P.adr(sim, b); e[n, 0] = min(e[n, 0], max(0.0, P.EDGE_X - 0.01 - d.qpos[a])); d.qpos[a:a + 2] += e[n]; mj.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            bb = (int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]))
            if b in bb and table not in bb and c.dist < -5e-4:
                d.qpos[a:a + 2] -= e[n]; e[n] = 0; mj.mj_forward(m, d); break
    return e.astype(np.float32)


# ------------------------------------------------------------------------------------------------ world-model data
def selection():
    rng = np.random.default_rng(SEED); sel = {}
    for config in P.CONFIGS:
        keys = []
        for e, c, p in episodes(TRAIN_TAG):
            if c == config:
                with np.load(p) as f:
                    keys += [(e, c, int(k)) for k in f["chunk_index"]]
        for split, cond, n in (("train", lambda e: e < VAL_FROM, N_TRAIN), ("val", lambda e: e >= VAL_FROM, N_VAL)):
            ks = [k for k in keys if cond(k[0])]
            for i in rng.permutation(len(ks))[:n]:
                sel[ks[i]] = split
    return sel


def load_selection():
    sf = V1 / "selection.json"
    if not sf.exists():
        sel = selection(); sf.write_text(json.dumps({f"{e}:{c}:{k}": v for (e, c, k), v in sel.items()}) + "\n")
    return {(int(a), b, int(c)): v for (a, b, c), v in ((k.split(":"), v) for k, v in json.loads(sf.read_text()).items())}


def select():
    sel = load_selection()
    for c in P.CONFIGS:
        log("selection", c, {s: sum(v == s and k[1] == c for k, v in sel.items()) for s in ("train", "val")})


def state_file(split, key):
    e, c, k = key
    return V1 / split / f"ep{e}_{c}_s{k}.npz"


def parse_state(path):
    e, c, k = Path(path).stem[2:].split("_")
    return int(e), c, int(k[1:])


class Latent:
    """shared-camera frames (N, 384, 384, 3) uint8 -> standardised (N, 28, 28, 8) float16 with the stage-0 PCA"""

    def __init__(self, device="cuda"):
        import torch
        import pour_wm as PW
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


def data_job(args):
    import traceback
    try:
        return args[0], _data_job(args), None
    except Exception:
        return args[0], None, traceback.format_exc()


def _data_job(args):
    key, split = args; e, config, c = key
    import mujoco
    import torch
    import lookahead_check as la
    import step3_data as sd
    import uncertainty_monitor_dev as um
    path = state_file(split, key)
    if path.exists():
        return "exists"
    g = globals()
    if "_W" not in g:
        g["_W"] = ({}, Latent(), P.camera(mujoco))
    sims, latent, cam = g["_W"]
    if config not in sims:
        sim = cpu_sim(config); sims[config] = (sim, mujoco.Renderer(sim.model, height=384, width=384))
    sim, r = sims[config]
    S = dict(np.load(run_file(TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    snippets = np.load(um.BENCH)["snippets"]; plan = S["plan16"][i]
    restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); true_start = r.render().copy()
    starts, frames, acts, ds = [], [], [], []
    for k in range(K):
        hz = "H8" if k % 2 == 0 else "H15"
        rng = np.random.default_rng([SEED, P.CONFIGS.index(config), e, c, k]); j = int(rng.integers(64))
        restore_rec(sim, S, i); ds.append(perception_shift(sim, rng))
        r.update_scene(sim.data, camera=cam); starts.append(r.render().copy())
        cmds = la.horizon_actions(plan, hz, la.noise_for(snippets, j) * NOISE)
        for t, a in enumerate(cmds):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
        acts.append(cmds)
    z = latent(np.concatenate([true_start[None], np.stack(starts), np.stack(frames)]))
    torch.cuda.empty_cache()
    np.savez(path.with_suffix(".tmp.npz"), z0=z[0], z0k=z[1:1 + K], z=z[1 + K:].reshape(K, len(sd.FRAME_INDEX), 28, 28, 8),
             shift=np.stack(ds), actions=np.stack(acts), start=plan[0], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]),
             frame_index=np.array(sd.FRAME_INDEX))
    path.with_suffix(".tmp.npz").replace(path)
    return "ok"


def data():
    for d in ("train", "val"):
        (V1 / d).mkdir(parents=True, exist_ok=True)
    jobs = sorted(load_selection().items()); fails = []; t0 = time.time()
    for n, (key, res, err) in enumerate(pool_map(data_job, jobs, WORKERS, 200, "data")):
        if err:
            fails.append(key); print(err, flush=True)
    log("done", len(jobs), "failures", len(fails), "wall_s", round(time.time() - t0, 1))
    if fails:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ train + gate W
def _pw():
    import pour_wm as PW
    PW.V1 = V1
    return PW


def train(name=NAME, seed=0):
    os.environ.setdefault("FAST_TRAIN_Z_ON_CPU", "1")                  # 5000 states x 8 futures: the futures stay in pinned host memory
    import fast_train as ft
    pw = _pw(); states = pw.load_split("train"); te = pw.gauss_te(); F = sum(len(s["z"]) for s in states)
    (V1 / "model").mkdir(exist_ok=True); t0 = time.time()
    ft.train(name, V1 / "model", states, lambda rng, b: rng.integers(F, size=b), seed=seed, steps=STEPS, start_fn=te)
    lg = json.loads((V1 / "model" / f"model_{name}_log.json").read_text())
    log("trained", name, "seed", seed, "states", len(states), "futures", F, "steps", STEPS, "undertrained", ft.undertrained(lg, STEPS),
        "wall_s", round(time.time() - t0, 1))


def wgate(name=NAME):
    """W (blocking): mean squared latent error at the last model step (hold 30) of open-loop rollouts from each val future's
    rendered start, against copying that start latent; pass = model < 0.5 x copy (pooled over all val futures)"""
    import torch
    import step3_world_model as wm
    model = wm.WorldModel.load(V1 / "model" / f"model_{name}.pt"); E = {c: [[], [], []] for c in P.CONFIGS}
    for path in sorted((V1 / "val").glob("ep*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as f:
            z0k, zt, a = (torch.from_numpy(f["z0k"]).float().cuda(), torch.from_numpy(f["z"]).float().cuda(),
                          torch.from_numpy(_pw().augment(f["actions"])).cuda())
        z = z0k
        with torch.no_grad():
            for t in range(wm.STEPS):
                z = model.step(z, a[:, t]).float()
                if t == wm.HOLD10:
                    e10 = ((z - zt[:, t]) ** 2).mean((1, 2, 3))
        c = parse_state(path)[1]
        for lst, v in zip(E[c], (((z - zt[:, -1]) ** 2).mean((1, 2, 3)), ((z0k - zt[:, -1]) ** 2).mean((1, 2, 3)), e10)):
            lst += v.cpu().tolist()
    f = lambda rows: {"futures": len(rows[0]), "model_mse_end": round(float(np.mean(rows[0])), 5), "copy_mse_end": round(float(np.mean(rows[1])), 5),
                      "ratio": round(float(np.mean(rows[0]) / np.mean(rows[1])), 4), "model_mse_hold10": round(float(np.mean(rows[2])), 5)}
    pooled = f([sum((E[c][k] for c in P.CONFIGS), []) for k in range(3)])
    out = {"protocol": "results/pnp/pnp_protocol.json stage1 W", "time": now(), "model": name, "pooled": pooled,
           "per_config": {c: f(E[c]) for c in P.CONFIGS if E[c][0]}, "pass": bool(pooled["ratio"] < 0.5)}
    (RES / "wgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)
    print(f"W ratio={pooled['ratio']} (model {pooled['model_mse_end']} / copy {pooled['copy_mse_end']}, {pooled['futures']} val futures; bar < 0.5)", flush=True)
    print(f"W_PASS={int(out['pass'])}", flush=True)


# ------------------------------------------------------------------------------------------------ fork truth, encodings, W_fork
def truth_file(tag, seed, config):
    return V1 / "truth" / tag / f"ep{seed}_{config}.npz"


def truth_job(args):
    """stage-0 fork check on one recorded episode: every decision, 32 copies (fresh perception draw -> re-planned chunk,
    fresh snippet x NOISE, 30-command hold); per decision the number of copies ending in a side-effect failure, the copies'
    end poses"""
    seed, config, tag = args
    out = truth_file(tag, seed, config)
    if out.exists():
        return str(out)
    import uncertainty_monitor_dev as um
    sim = cpu_sim(config); S = dict(np.load(run_file(tag, seed, config))); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 29, P.CONFIGS.index(config), int(seed)]); bad, pose = [], []
    for i in range(len(S["chunk_index"])):
        lab, ps = [], []
        for c in range(COPIES):
            restore_rec(sim, S, i)
            chunk = expert_at(sim, S, i, seed, rng).plan(sim)[:8]; nz = snippets[rng.integers(len(snippets))] * NOISE
            for j in range(8):
                a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            lab.append(P.failure(sim)[0]); ps.append(P.poses(sim))
        bad.append(int(sum(lab))); pose.append(ps)
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, bad=np.array(bad), pose=np.array(pose), k=S["chunk_index"], phase=S["phase"], fail0=S["fail0"]); tmp.replace(out)
    return str(out)


def truth(tag):
    t0 = time.time(); pool_map(truth_job, [(e, c, tag) for e, c, _ in episodes(tag)], every=50, what="truth")
    log("truth", tag, "wall_s", round(time.time() - t0, 1))


def encode(tag):
    """camera latent z0 of every decision state of a tag's episodes -> enc/<tag>.npz (rows in episodes() x decision order)"""
    import mujoco
    lat = Latent(); cam = P.camera(mujoco); Z, meta = [], []; sims = {}
    for e, c, p in episodes(tag):
        if c not in sims:
            sim = cpu_sim(c); sims[c] = (sim, mujoco.Renderer(sim.model, height=384, width=384))
        sim, r = sims[c]; S = dict(np.load(p)); fr = []
        for i in range(len(S["chunk_index"])):
            restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); fr.append(r.render().copy())
            meta.append((e, P.CONFIGS.index(c), i))
        Z.append(lat(np.stack(fr)))
    (V1 / "enc").mkdir(parents=True, exist_ok=True)
    np.savez(V1 / "enc" / f"{tag}.npz", z=np.concatenate(Z), meta=np.array(meta)); log("encoded", tag, len(meta))


def decisions(tag):
    """per decision of a tag: z, g, plan16, phase, fail0, fork truth -> dict of arrays (rows as encode())"""
    enc = np.load(V1 / "enc" / f"{tag}.npz"); D = {k: [] for k in ("ep", "config", "i", "k", "g", "plan16", "phase", "fail0", "bad", "kt")}
    for e, c, p in episodes(tag):
        S = dict(np.load(p)); T = np.load(truth_file(tag, e, c)); n = len(S["chunk_index"])
        f = np.r_[S["fail0"].astype(bool), json.loads(str(S["outcome"]))["fail"]]
        kt = next((i - 1 for i in range(1, n + 1) if f[i] and not f[i - 1]), -1)
        for i in range(n):
            for key, v in (("ep", e), ("config", P.CONFIGS.index(c)), ("i", i), ("k", int(S["chunk_index"][i])), ("g", S["plan16"][i][0]),
                           ("plan16", S["plan16"][i]), ("phase", str(S["phase"][i])), ("fail0", bool(S["fail0"][i])), ("bad", int(T["bad"][i])), ("kt", kt)):
                D[key].append(v)
    D = {k: np.array(v) for k, v in D.items()}
    assert np.array_equal(enc["meta"], np.c_[D["ep"], D["config"], D["i"]])
    D["z"] = enc["z"]; D["fork"] = (D["bad"] >= 2) & (D["bad"] <= COPIES - 2)
    return D


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return round(float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def fork_auroc(D, score):
    """AUROC of a score for fork vs non-fork decisions: pooled, per configuration, and without already-failed decisions"""
    live = ~D["fail0"]
    return {"decisions": int(len(score)), "forks": int(D["fork"].sum()), "auroc": auroc(D["fork"], score),
            "auroc_excluding_already_failed": auroc(D["fork"][live], score[live]),
            "per_config": {c: {"decisions": int((D["config"] == n).sum()), "forks": int(D["fork"][D["config"] == n].sum()),
                               "auroc": auroc(D["fork"][D["config"] == n], score[D["config"] == n])} for n, c in enumerate(P.CONFIGS)}}


def wfork(tag="gate", name=NAME):
    """W_fork (reported): per gate decision, 64 imagined futures (Gauss-TE x 1 starts around the camera latent, the executed
    chunk H8 with execution snippets x 1, 19 model steps); score = Ashman D of the split statistic at hold 30"""
    import torch
    import hj_margin as hm
    import lookahead_check as la
    import step3_world_model as wm
    import uncertainty_monitor_dev as um
    pw = _pw(); model = wm.WorldModel.load(V1 / "model" / f"model_{name}.pt"); te = pw.gauss_te()
    D = decisions(tag); snippets = np.load(um.BENCH)["snippets"]; D30, D10, ok = [], [], []
    for n in range(len(D["z"])):
        z0 = torch.as_tensor(D["z"][n], device="cuda").float()
        gen = torch.Generator(device="cuda").manual_seed(int(SEED + D["ep"][n] * 100 + D["i"][n]))
        z = te(z0[None].expand(64, -1, -1, -1), generator=gen).float()
        acts = np.stack([la.horizon_actions(D["plan16"][n], "H8", la.noise_for(snippets, j) * NOISE) for j in range(64)])
        pairs = torch.as_tensor(pw.augment(acts), device="cuda"); ends = {}
        with torch.no_grad():
            for t in range(wm.STEPS):
                z = model.step(z, pairs[:, t]).float()
                if t in (wm.HOLD10, wm.HOLD30):
                    ends[t] = z.reshape(1, 64, -1)
        a10, a30 = hm.split_stats(ends[wm.HOLD10]), hm.split_stats(ends[wm.HOLD30])
        D30.append(float(a30["D"][0])); D10.append(float(a10["D"][0])); ok.append(bool(a10["ok"][0] and a30["ok"][0]))
    D30, ok = np.nan_to_num(np.array(D30)), np.array(ok)
    out = {"protocol": "results/pnp/pnp_protocol.json stage1 W_fork", "time": now(), "model": name, "tag": tag, "score": "Ashman D at hold 30",
           **fork_auroc(D, D30), "flag_rate_forks": round(float(ok[D["fork"]].mean()), 4) if D["fork"].any() else None,
           "flag_rate_non_forks": round(float(ok[~D["fork"]].mean()), 4)}
    np.savez(RES / "wfork_rows.npz", D30=D30, D10=np.array(D10), ok=ok, ep=D["ep"], config=D["config"], k=D["k"], bad=D["bad"])
    (RES / "wfork.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; V1.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    if a[0] == "record":
        record(a[1], int(a[2]), int(a[3]), len(a) > 4 and a[4] == "play")
    elif a[0] == "select":
        select()
    elif a[0] == "data":
        data()
    elif a[0] == "train":
        train(a[1], int(a[2]))
    elif a[0] == "wgate":
        wgate()
    elif a[0] == "truth":
        truth(a[1])
    elif a[0] == "encode":
        encode(a[1])
    elif a[0] == "wfork":
        wfork(*a[1:2])
