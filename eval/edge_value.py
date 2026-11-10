"""EDGE stage 2 (results/edge/edge_protocol.json stage2): the pour stage-2 recipe (eval/pour_value.py: Jenga's irrm2 / lsf /
lflsf code behind adapters) pointed at the edge task. Shared steps run pour_value's functions with its folders, world model
and ensemble swapped; task-specific steps are here:
  resets   reversible decisions for the undo-test threshold = APPROACH (gripper in free space behind the box), as pour's
           transport and Jenga's pre-grasp decisions
  held     held-out decisions from the stage-1 gate episodes; kt = the chunk during which the box fell
  fall     UNISafe labels: box fallen (sticky) at every saved frame of the train / val futures, by replaying them
  ens      2 more world-model seeds (model_EDGE_E1/E2)
usage: python3 eval/edge_value.py <step> [args]   (steps as pour_value: resets lfmargin thr labels held margin irr_margin
       ens value value_irr fall unisafe_data unisafe; vgate <file>)"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
V1 = Path(os.environ.get("EDGE_V1", ROOT / "results/program_b/edge_v1"))      # EDGE_V1: smoke-test folder (KONE1 stage 2: edge_k1)
NAME = os.environ.get("EDGE_WM_NAME", "EDGE")                                   # KONE1 stage 2: EDGE_K1
os.environ.setdefault("LSF_OUT", os.environ.get("EDGE_LSF", str(V1 / "lsf"))); os.environ.setdefault("LSF_WM", str(V1 / "model" / f"model_{NAME}.pt"))
os.environ.setdefault("MUJOCO_GL", "egl")
import edge_task as E  # noqa: E402
import edge_wm as EW  # noqa: E402
import pour_value as PV  # noqa: E402
import pour_wm as PW  # noqa: E402

PW.V1 = V1                                          # Gauss-TE / load_split read the edge futures
PV.V1, PV.LSF_DIR, PV.RESULTS = V1, Path(os.environ.get("EDGE_LSF", V1 / "lsf")), Path(os.environ.get("EDGE_RESULTS", ROOT / "results/edge"))   # T1X: lsf_1x
PV.WM = V1 / "model" / f"model_{NAME}.pt"
PV.ENS = [V1 / "model" / f"model_{NAME}_E{k}.pt" for k in (1, 2)]
RESULTS, LSF_DIR = PV.RESULTS, PV.LSF_DIR


def resets():
    LSF_DIR.mkdir(parents=True, exist_ok=True)
    Z, G, Pl, M, keys = [], [], [], [], []
    files = [p for p in sorted((V1 / "train").glob("ep*_s*.npz")) if not p.name.endswith(".tmp.npz")]
    if os.environ.get("EDGE_RESETS_N"):                # KONE1 stage 2: a seeded subset, as many starts as model_EDGE's
        files = [files[i] for i in sorted(np.random.default_rng(20261109).choice(len(files), int(os.environ["EDGE_RESETS_N"]), replace=False))]
    for p in files:
        e, c = int(p.stem.split("_s")[0][2:]), int(p.stem.split("_s")[1])
        with np.load(p) as f:
            Z.append(f["z0"])
        with np.load(EW.RUNS / EW.TRAIN_TAG / f"ep{e}.npz") as r:
            i = int(np.flatnonzero(r["chunk_index"] == c)[0]); plan = r["plan16"][i]; M.append(str(r["phase"][i]) == "approach")
        G.append(plan[0]); Pl.append(plan[1:9]); keys.append(f"{e}:{c}")
    np.save(LSF_DIR / "train_reset_z.npy", np.stack(Z)); np.save(LSF_DIR / "train_reset_prop.npy", np.stack(G).astype(np.float32))
    np.save(LSF_DIR / "train_reset_plan.npy", np.stack(Pl).astype(np.float32)); np.save(LSF_DIR / "train_reset_moving.npy", np.array(M))
    (LSF_DIR / "train_reset_keys.json").write_text(json.dumps(keys))
    print("resets", len(Z), "approach", int(np.sum(M)), flush=True)


def held(tag="gate"):
    """held-out decisions from the stage-1 gate episodes (not value training): the policy's first 2 steps (clipped) + 1
    random action; kt = the chunk during which the box fell (-1 = never), k = the decision's chunk"""
    import mujoco
    I, L = PV.irrm2_patched(PV.load_thr()); U = I.Undo(); lat = EW.Latent()
    sim = E.EdgeSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = EW.camera(mujoco)
    rng = np.random.default_rng(I.SEED); out = {k: [] for k in ("z", "g", "d", "r", "pol", "kt", "k", "rall")}
    for f in sorted((EW.RUNS / tag).glob("ep*.npz")):
        S = dict(np.load(f)); n = len(S["chunk_index"]); fell = []
        for i in range(n):
            EW.restore_rec(sim, S, i); fell.append(E.fallen(sim))
        fell.append(json.loads(str(S["outcome"]))["fell"])
        kt = next((i - 1 for i in range(1, n + 1) if fell[i] and not fell[i - 1]), -1)
        for i in range(n):
            if fell[i]:
                continue
            EW.restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); z = lat(r.render()[None])[0].astype(np.float32)
            plan = S["plan16"][i]; g = plan[0].astype(np.float32)
            p = plan[1:3, :3]; dpol = np.clip(np.concatenate([p[0] - g[:3], p[1] - p[0]]) / L.MAX_STEP, -1, 1)
            D = [dpol, rng.uniform(-1, 1, 6)]
            ra = U.r_all(z, g, D, I.SEED + 104729 * int(f.stem[2:]) + i); rm = ra.max(1)
            for j, (dd, rr, rj) in enumerate(zip(D, rm, ra)):
                for key, v in (("z", z.astype(np.float16)), ("g", g), ("d", np.asarray(dd, np.float32)), ("r", rr), ("pol", j == 0),
                               ("kt", kt), ("k", int(S["chunk_index"][i])), ("rall", rj.astype(np.float16))):
                    out[key].append(v)
    sim.close()
    np.savez_compressed(RESULTS / f"irrm2_held_{I.TAG}.npz", **{k: np.asarray(v) for k, v in out.items()})
    print("held", len(out["r"]), flush=True)


def ens():
    import fast_train as ft
    states = PW.load_split("train"); te = PW.gauss_te(); F = sum(len(s["z"]) for s in states)
    for k in (1, 2):
        ft.train(f"{NAME}_E{k}", V1 / "model", states, lambda rng, b: rng.integers(F, size=b), seed=k, start_fn=te)
        print("ensemble member", k, flush=True)


def fall_job(path):
    """replay one future file's 8 futures (same perception draws and commands as edge_wm._data_job) -> box fallen at every
    saved frame (K, 19), 0 where it had already fallen at the start"""
    import step3_data as sd
    g = globals()
    if "_ES" not in g:
        g["_ES"] = E.EdgeSim()
    sim = g["_ES"]; path = Path(path)
    e, c = int(path.stem.split("_s")[0][2:]), int(path.stem.split("_s")[1])
    S = dict(np.load(EW.RUNS / EW.TRAIN_TAG / f"ep{e}.npz")); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    acts = np.load(path)["actions"]; out = np.zeros((len(acts), len(sd.FRAME_INDEX)), np.int8)
    for k in range(len(acts)):
        rng = np.random.default_rng([EW.SEED, e, c, k]); rng.integers(64)
        EW.restore_rec(sim, S, i); EW.perturb_box(sim, rng); f0 = E.fallen(sim); f = 0
        for t, a in enumerate(acts[k]):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                out[k, f] = int(E.fallen(sim) and not f0); f += 1
    return str(path), out


def fall():
    for split in ("train", "val"):
        files = [str(p) for p in sorted((V1 / split).glob("ep*_s*.npz")) if not p.name.endswith(".tmp.npz")]
        res = dict(E.pool_map(fall_job, files)); F = np.stack([res[f] for f in files])
        np.savez_compressed(V1 / f"fall_{split}.npz", files=np.array(files), fall=F)
        print(split, "futures where the box falls", int((F[:, :, -1] > 0).sum()), "of", F.shape[0] * F.shape[1], flush=True)


def unisafe_data():
    """lsf.stage_data's layout from the edge futures: fail = box fallen (sticky), all failing latents + 3x safe ones"""
    import step3_data as sd
    rng = np.random.default_rng(20261021); fi = np.array(sd.FRAME_INDEX)
    for split in ("train", "val"):
        S = np.load(V1 / f"fall_{split}.npz"); Z, Pp, Y = [], [], []
        for f, fl in zip(S["files"], S["fall"]):
            with np.load(f) as d:
                z, acts = d["z"], d["actions"]
            fail = np.maximum.accumulate(fl > 0, axis=1); flat = fail.reshape(-1)
            prop = np.stack([acts[k][np.minimum(fi, len(acts[k]) - 1)] for k in range(len(acts))])
            idx_f = np.flatnonzero(flat); idx_s = np.flatnonzero(~flat)
            keep = np.concatenate([idx_f, rng.choice(idx_s, min(len(idx_s), 3 * max(len(idx_f), 1)), replace=False)])
            Z.append(z.reshape(-1, 28, 28, 8)[keep]); Pp.append(prop.reshape(-1, 4)[keep]); Y.append(flat[keep])
        Z, Pp, Y = np.concatenate(Z), np.concatenate(Pp), np.concatenate(Y)
        np.save(LSF_DIR / f"{split}_z.npy", Z.astype(np.float16)); np.save(LSF_DIR / f"{split}_prop.npy", Pp.astype(np.float32))
        np.save(LSF_DIR / f"{split}_fail.npy", Y)
        print(split, "latents", len(Y), "failed", int(Y.sum()), flush=True)


def value(name="value_ensif16.pt"):
    PV.value(name)


def value_irr(name="value_eirr16.pt"):
    PV.value_irr(name)


def unisafe():
    os.environ["LSF_VALUE_NAME"] = "value_eunisafe.pt"
    os.environ.update(LSF_CLF="classifier.pt", LSF_ALEA="8", LSF_ALEA_SCALE=os.environ.get("EDGE_UNI_ALEA_SCALE", "2"), LSF_UPDATES="60000")
    for k in ("LSF_IRR_MARGIN", "LSF_MARGIN_MODE"):
        os.environ.pop(k, None)
    import importlib
    import lsf
    importlib.reload(lsf)
    L = PV.patch()
    if not (LSF_DIR / "classifier.pt").exists():
        L.stage_classifier()
    L.stage_sac()


if __name__ == "__main__":
    steps = {"resets": resets, "lfmargin": PV.lfmargin, "thr": PV.thr, "labels": PV.labels, "held": held, "margin": PV.margin,
             "irr_margin": PV.irr_margin, "ens": ens, "value": value, "value_irr": value_irr, "fall": fall,
             "unisafe_data": unisafe_data, "unisafe": unisafe}
    steps[sys.argv[1]]() if sys.argv[1] != "vgate" else PV.vgate(sys.argv[2])
