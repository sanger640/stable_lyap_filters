"""VCHK1 (results/edge/edge_protocol.json vchk1): is the learned value a reachability value on the edge task? The expert alone
(edge_filter.episode's noise stream); at every model step of the push / retreat phases with the box still up, the true
overhang, V(z, g) of both stage-2 values, and three branches from a snapshot of the simulator under the same 2x execution
noise (30 commands, then settle): stop (hold the hand where it is), and each value's own safety actor in closed loop.
usage: python3 eval/edge_vcheck.py run <seed0> <n> [workers] -> results/edge/vchk1_rows.jsonl
       python3 eval/edge_vcheck.py analyse                   -> results/edge/vchk1_result.json"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
ROWS = Path(os.environ.get("VCHK_ROWS", ROOT / "results/edge/vchk1_rows.jsonl"))
VALUES = {"fx": "value_ensif16.pt", "irr": "value_eirr16.pt"}
H = 30                                              # branch length in commands (15 model steps, the value's episode length)


def setup():
    import edge_filter as EF
    import edge_value as EV
    os.environ["LSF_ALEA"] = "8"
    L = EV.PV.patch()
    return EF.EdgeMonitor(), {k: L.ValueFn(v) for k, v in VALUES.items()}


def episode(seed, mon, vfs, settle=20):
    import edge_task as E
    import edge_wm as EW
    import uncertainty_monitor_dev as um
    torch = mon.torch
    g_ = globals()
    if "_SIM" not in g_:
        g_["_SIM"] = E.EdgeSim()
    sim = g_["_SIM"]; sim.reset(seed); ex = E.Expert(seed, EW.margin_mm() / 1000)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed]); brng = np.random.default_rng([20261109, seed])
    lat = lambda: torch.as_tensor(mon.latent(mon.frame(sim)[None])[0], device="cuda").float()[None]
    gg = lambda: torch.as_tensor(np.r_[sim.target, 1.0][None], dtype=torch.float32, device="cuda")

    def branch(snap, nz, actor=None):
        E.restore(sim, snap); hold = np.r_[sim.data.site_xpos[sim.site].copy(), 1.0].astype(np.float32)
        for t in range(H):
            if actor is None:
                a = hold.copy()
            else:
                if t % 2 == 0:
                    with torch.no_grad():
                        pair = actor.act(lat(), gg())[0].view(2, 4).cpu().numpy()
                a = pair[t % 2].copy()
            a[:3] -= nz[t]; sim.execute(a)
        for _ in range(settle):
            sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
        return bool(E.fallen(sim))

    rows, retreat, step, onset = [], 0, 0, None
    for c in range(E.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); nz = snippets[rng.integers(len(snippets))] * 2.0
        for j in range(8):
            if j % 2 == 0:
                if onset is None and E.fallen(sim):
                    onset = step
                if ex.phase in ("push", "retreat") and onset is None:
                    snap = E.snapshot(sim); p, tilt = E.box(sim)
                    with torch.no_grad():
                        z, g = lat(), gg(); V = {k: float(vf.V(z, g)) for k, vf in vfs.items()}
                    bn = np.concatenate([snippets[brng.integers(len(snippets))] for _ in range(4)])[:H] * 2.0
                    row = {"ep": int(seed), "step": step, "phase": ex.phase, "overhang_mm": round(1000 * float(p[0] + E.HX - E.EDGE_X), 2), "tilt": round(tilt, 2),
                           **{f"V_{k}": round(v, 4) for k, v in V.items()}, "fall_stop": branch(snap, bn),
                           **{f"fall_actor_{k}": branch(snap, bn, vf) for k, vf in vfs.items()}}
                    E.restore(sim, snap); rows.append(row)
                step += 1
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        retreat += ex.phase == "retreat"
        if retreat >= 2:
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
    res = E.outcome(sim)
    if onset is None and res["fell"]:
        onset = step
    for r in rows:
        r.update(fell=bool(res["fell"]), to_onset=(onset - r["step"]) if onset is not None else -1)
    return rows


def worker(seeds):
    g = globals()
    if "_W" not in g:
        g["_W"] = setup()
    return [episode(s, *g["_W"]) for s in seeds]


def run(seed0, n, workers=3):
    import multiprocessing as mp
    done = {json.loads(l)["ep"] for l in ROWS.read_text().splitlines()} if ROWS.exists() else set()
    seeds = [s for s in range(seed0, seed0 + n) if s not in done]; shards = [seeds[i:i + 2] for i in range(0, len(seeds), 2)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for eps in pool.imap_unordered(worker, shards):
            with ROWS.open("a") as f:
                for rows in eps:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
    print("rows", sum(1 for _ in ROWS.open()), flush=True)


def analyse():
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    R = [json.loads(l) for l in ROWS.read_text().splitlines()]; P = [r for r in R if r["phase"] == "push"]
    col = lambda rows, k: np.array([r[k] for r in rows], float)
    out = {"protocol": "results/edge/edge_protocol.json vchk1", "episodes": len({r["ep"] for r in R}), "episodes_fell": len({r["ep"] for r in R if r["fell"]}),
           "rows": len(R), "push_rows": len(P), "push_rows_unrecoverable_by_stop": int(col(P, "fall_stop").sum())}
    edges = [-200, 0, 10, 20, 30, 40, 45, 50, 55, 200]; ov = col(P, "overhang_mm")
    out["by_overhang_mm"] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ov >= a) & (ov < b)
        if m.any():
            out["by_overhang_mm"].append({"bin": [a, b], "n": int(m.sum()), **{f"V_{k}_median": round(float(np.median(col(P, f"V_{k}")[m])), 3) for k in VALUES},
                                          "fall_policy": round(float(col(P, "fell")[m].mean()), 3), "fall_stop": round(float(col(P, "fall_stop")[m].mean()), 3),
                                          **{f"fall_actor_{k}": round(float(col(P, f"fall_actor_{k}")[m].mean()), 3) for k in VALUES}})
    for k in VALUES:
        V = col(P, f"V_{k}"); U = col(P, "fall_stop"); A = col(P, f"fall_actor_{k}"); safe = V > 0
        o = {"R1_spearman_V_vs_overhang": round(float(spearmanr(V, ov).correlation), 3),
             "R2_fall_under_own_actor_given_V_gt_0": round(float(A[safe].mean()), 4) if safe.any() else None, "rows_V_gt_0": int(safe.sum()),
             "fall_under_own_actor_given_V_le_0": round(float(A[~safe].mean()), 4) if (~safe).any() else None, "rows_V_le_0": int((~safe).sum()),
             "fall_under_stop_given_V_gt_0": round(float(U[safe].mean()), 4) if safe.any() else None,
             "R3_auroc_minusV_vs_unrecoverable_by_stop": round(float(roc_auc_score(U, -V)), 3) if 0 < U.sum() < len(U) else None,
             "auroc_minusV_vs_policy_episode_falls": round(float(roc_auc_score(col(P, "fell"), -V)), 3),
             "auroc_overhang_vs_unrecoverable_by_stop": round(float(roc_auc_score(U, ov)), 3) if 0 < U.sum() < len(U) else None}
        o["R1"] = bool(o["R1_spearman_V_vs_overhang"] <= -0.5); o["R2"] = bool(o["R2_fall_under_own_actor_given_V_gt_0"] is not None and o["R2_fall_under_own_actor_given_V_gt_0"] <= 0.05)
        o["R3"] = bool(o["R3_auroc_minusV_vs_unrecoverable_by_stop"] is not None and o["R3_auroc_minusV_vs_unrecoverable_by_stop"] >= 0.80)
        o["lead_in_falling_episodes"] = []
        for kk in range(1, 9):                      # model steps before the fall's onset, all phases
            m = [r for r in R if r["fell"] and r["to_onset"] == kk]
            if m:
                o["lead_in_falling_episodes"].append({"model_steps_before_onset": kk, "n": len(m), "V_median": round(float(np.median(col(m, f"V_{k}"))), 3),
                                                      "share_V_le_0": round(float((col(m, f"V_{k}") <= 0).mean()), 3), "saved_by_stop": round(float(1 - col(m, "fall_stop").mean()), 3),
                                                      "saved_by_own_actor": round(float(1 - col(m, f"fall_actor_{k}").mean()), 3), "overhang_mm_median": round(float(np.median(col(m, "overhang_mm"))), 1)})
        out[k] = o
    (ROOT / "results/edge/vchk1_result.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[1]), int(a[2]), *(int(x) for x in a[3:4])) if a[0] == "run" else analyse()
