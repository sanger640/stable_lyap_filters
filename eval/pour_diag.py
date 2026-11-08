"""POUR stage 1 diagnostic (results/pour/pour_protocol.json diag1): the representation ceiling. On the gate's full-tilt states,
the split test on REAL futures (32 simulator copies of the executed chunk with fresh 2x snippets + 30 hold, the stage-0 fork
check extended by 10 steps) rendered from the fixed camera: does the pour PCA latent (the world model's latent) split where
the copies' spill outcomes split? Same test on 64x64 grey pixels for reference.
Stage 0b (pour_protocol.json stage0b) reuses it per variant / camera view on any recorded tag (POUR_VARIANT, POUR_VIEW).
usage: POUR_WORKERS=16 python3 eval/pour_diag.py ceiling             -> results/pour/diag1_rows.json, diag1_result.json
       POUR_VARIANT=.. POUR_VIEW=.. python3 eval/pour_diag.py ceiling0b <tag> -> <P.OUT>/ceiling_<view>.json"""
import json
import os
from pathlib import Path
import sys

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import pour_task as P  # noqa: E402
import pour_wm as W  # noqa: E402

OUT = ROOT / "results/pour"
COPIES, LABEL_AT, F1, F2 = 32, 8 + P.HOLD, 8 + 10, 8 + 30     # commands: label after chunk + 20 hold; frames after +10 / +30


def window(r):
    """full-tilt decisions; glass variant: every pour-phase decision (stage0b_C amendment: a tip can start during the ramp)"""
    if P.VARIANT == "glass":
        return not r["moving"]
    return not r["moving"] and P.TILT_STEPS <= r["phase_k"] < P.TILT_STEPS + P.HOLD_STEPS


def ceiling_job(args):
    seed, i = args[:2]; tag = args[2] if len(args) > 2 else "gate"
    import mujoco
    import uncertainty_monitor_dev as um
    g = globals()
    if "_W" not in g:
        P.set_bowl(W.BOWL_MM); sim = P.PourSim()
        g["_W"] = (sim, mujoco.Renderer(sim.model, height=384, width=384), W.camera(mujoco), W.Latent())
    sim, r, cam, latent = g["_W"]
    S = dict(np.load(W.RUNS / tag / f"ep{seed}.npz")); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261108, 31, seed, i]); chunk = S["plan16"][i][1:9]; frames, sp = [], []
    for c in range(COPIES):
        W.restore_rec(sim, S, i); noise = snippets[rng.integers(len(snippets))] * 2.0
        for t in range(F2):
            a = chunk[t].copy() if t < 8 else np.r_[sim.target, chunk[-1][3]]
            if t < 8:
                a[:3] -= noise[t]
            sim.execute(a)
            if t + 1 == LABEL_AT:
                sp.append(P.new_spill(sim, S["spilled0"][i]))
            if t + 1 in (F1, F2):
                r.update_scene(sim.data, camera=cam); frames.append(r.render().copy())
    fr = np.stack(frames).reshape(COPIES, 2, 384, 384, 3)
    z = latent(fr.reshape(-1, 384, 384, 3)).reshape(COPIES, 2, -1)
    grey = fr.reshape(COPIES, 2, 64, 6, 64, 6, 3).mean((3, 5, 6)).reshape(COPIES, 2, -1) / 255.0
    return seed, i, sp, z.astype(np.float32), grey.astype(np.float32)


def ceiling():
    import torch
    from sklearn.metrics import roc_auc_score
    import hj_margin as hm
    R = json.loads((OUT / "wm_rows_POUR.json").read_text())
    idx = {}
    for row in R:
        idx.setdefault(row["ep"], []).append(row)
    jobs, meta = [], {}
    for e, rows in idx.items():
        S = np.load(W.RUNS / "gate" / f"ep{e}.npz")
        for i, k in enumerate(S["chunk_index"]):
            row = next(x for x in rows if x["k"] == int(k))
            if window(row):
                jobs.append((e, i)); meta[(e, i)] = row
    print("states", len(jobs), flush=True)
    out = []
    for e, i, sp, z, grey in P.pool_map(ceiling_job, jobs, procs=int(os.environ.get("POUR_WORKERS", 16))):
        n = sum(x >= P.SPILL_MIN for x in sp); row = {"ep": e, "i": i, "gate_spill": meta[(e, i)]["spill"], "spill": n, "new_spilled": sp}
        for name, X in (("latent", z), ("grey", grey)):
            for j, f in enumerate(("h10", "h30")):
                s = hm.split_stats(torch.as_tensor(X[:, j][None], device="cuda"))
                row[f"{name}_{f}"] = {"ok": bool(s["ok"][0]), "D": float(s["D"][0]), "gain": float(s["gain"][0])}
        out.append(row)
    (OUT / "diag1_rows.json").write_text(json.dumps(out))
    fork = np.array([0 < r["spill"] < COPIES for r in out]); clean = np.array([r["spill"] == 0 for r in out])
    res = {"protocol": "results/pour/pour_protocol.json diag1", "states": len(out), "forks": int(fork.sum()), "clean": int(clean.sum()),
           "all_spill": int(sum(r["spill"] == COPIES for r in out))}
    for name in ("latent", "grey"):
        D30 = np.array([r[f"{name}_h30"]["D"] for r in out]); G30 = np.array([r[f"{name}_h30"]["gain"] for r in out])
        fl = np.array([r[f"{name}_h10"]["ok"] and r[f"{name}_h30"]["ok"] for r in out])
        m = fork | clean
        res[name] = {"auroc_D30_fork_vs_clean": round(float(roc_auc_score(fork[m], D30[m])), 4),
                     "auroc_gain30_fork_vs_clean": round(float(roc_auc_score(fork[m], G30[m])), 4),
                     "flag_forks": round(float(fl[fork].mean()), 4), "flag_clean": round(float(fl[clean].mean()), 4)}
    a = res["latent"]
    res["verdict"] = ("representation_ok" if a["auroc_D30_fork_vs_clean"] >= 0.80 and a["flag_clean"] <= 0.20 else
                      "representation_blind" if a["auroc_D30_fork_vs_clean"] < 0.70 else "both")
    (OUT / "diag1_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


def summarize(out, path, extra=None):
    from sklearn.metrics import roc_auc_score
    fork = np.array([0 < r["spill"] < COPIES for r in out]); clean = np.array([r["spill"] == 0 for r in out]); m = fork | clean
    res = {"protocol": "results/pour/pour_protocol.json stage0b", "variant": P.VARIANT or "base", "view": W.VIEW, "bowl_mm": W.BOWL_MM,
           **(extra or {}), "states": len(out), "forks": int(fork.sum()), "clean": int(clean.sum()), "all_spill": int(sum(r["spill"] == COPIES for r in out))}
    for name in ("latent", "grey"):
        D30 = np.array([r[f"{name}_h30"]["D"] for r in out]); fl = np.array([r[f"{name}_h10"]["ok"] and r[f"{name}_h30"]["ok"] for r in out])
        ok = 0 < fork.sum() < m.sum()
        res[name] = {"auroc_D30_fork_vs_clean": round(float(roc_auc_score(fork[m], D30[m])), 4) if ok else None,
                     "flag_forks": round(float(fl[fork].mean()), 4) if fork.any() else None,
                     "flag_clean": round(float(fl[clean].mean()), 4) if clean.any() else None}
    a = res["latent"]
    res["C1_auroc_ge_0.80"] = bool(a["auroc_D30_fork_vs_clean"] is not None and a["auroc_D30_fork_vs_clean"] >= 0.80)
    res["C2_clean_flag_le_0.20"] = bool(a["flag_clean"] is not None and a["flag_clean"] <= 0.20)
    path.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)
    print(f"CEIL_PASS={int(res['C1_auroc_ge_0.80'] and res['C2_clean_flag_le_0.20'])}", flush=True)


def ceiling0b(tag):
    """stage 0b representation check: every recorded full-tilt decision of <tag>, labels from the same 32 copies"""
    import torch
    import hj_margin as hm
    jobs = []
    for p in sorted((W.RUNS / tag).glob("ep*.npz")):
        with np.load(p) as S:
            for i in range(len(S["chunk_index"])):
                if window({"moving": bool(S["moving"][i]), "phase_k": int(S["phase_k"][i])}):
                    jobs.append((int(p.stem[2:]), i, tag))
    print("states", len(jobs), flush=True)
    out = []
    for e, i, sp, z, grey in P.pool_map(ceiling_job, jobs, procs=int(os.environ.get("POUR_WORKERS", 16))):
        row = {"ep": e, "i": i, "spill": sum(x >= P.SPILL_MIN for x in sp), "new_spilled": sp}
        for name, X in (("latent", z), ("grey", grey)):
            for j, f in enumerate(("h10", "h30")):
                s = hm.split_stats(torch.as_tensor(X[:, j][None], device="cuda"))
                row[f"{name}_{f}"] = {"ok": bool(s["ok"][0]), "D": float(s["D"][0]), "gain": float(s["gain"][0])}
        out.append(row)
    P.OUT.mkdir(parents=True, exist_ok=True)
    (P.OUT / f"ceiling_{W.VIEW}_rows.json").write_text(json.dumps(out))
    summarize(out, P.OUT / f"ceiling_{W.VIEW}.json", {"tag": tag})


if __name__ == "__main__":
    if sys.argv[1] == "ceiling":
        ceiling()
    elif sys.argv[1] == "ceiling0b":
        ceiling0b(sys.argv[2])
