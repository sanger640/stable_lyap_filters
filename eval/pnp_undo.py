"""PNP5 stage 1 amendment 3: simulator undo-test label, offline check against the fork truth (results/pnp/pnp_protocol.json).

Per gate decision and noisy copy (fresh perception draw as a shifted world + execution snippet x 1):
  do-undo branch: the recorded 8-command chunk with the snippet, then the same targets back in reverse order to the start
                  target (gripper commands reversed too, no noise), then the 30-command hold
  hold branch   : the same shifted world, hold for the same 46 commands
  u[object]     = pose distance (1 cm / 10 deg units) between the two branches' end poses of that object
A copy has moved an object irreversibly when u > TOL. Per object c = number of the 16 copies that did. The decision carries
irreversible fragility when some object has M <= c <= N - M (some futures, not all). Score = max over objects min(c, N - c) / N.

  python eval/pnp_undo.py run [n_episodes_per_config]     (CPU pool; resumable per episode)
  python eval/pnp_undo.py analyse
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P
import pnp_wm as W

N, TOL, M, CHUNK = 16, 1.0, 2, 8
OUT = W.V1 / "undo" / "gate"
PRE = ("approach", "grasp", "lift", "carry")


def obj_dist(a, b):
    import pnp_stage0 as S0
    dp = np.linalg.norm(a[:, :3] - b[:, :3], axis=-1); da = S0.quat_angle(a[:, 3:], b[:, 3:])
    return np.sqrt((dp / S0.R_POS) ** 2 + (da / S0.R_DEG) ** 2)


def job(args):
    e, config = args
    out = OUT / f"ep{e}_{config}.npz"
    if out.exists():
        return "exists"
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gate", e, config))); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261112, 3, P.CONFIGS.index(config), int(e)]); U = []
    for i in range(len(S["chunk_index"])):
        plan = S["plan16"][i].astype(np.float32); start, chunk = plan[0], plan[1:1 + CHUNK]
        back = [np.r_[t[:3], g] for t, g in zip(list(chunk[-2::-1, :3]) + [start[:3]], list(chunk[-2::-1, 3]) + [start[3]])]
        u = []
        for c in range(N):
            seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed))
            for j in range(CHUNK):
                a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
            for a in back:
                sim.execute(a.astype(np.float32))
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            pa = P.poses(sim)
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed))
            for _ in range(2 * CHUNK + P.HOLD):
                sim.execute(P.hold_action(sim))
            u.append(obj_dist(pa, P.poses(sim)))
        U.append(u)
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, u=np.array(U, np.float32)); tmp.replace(out)
    return "ok"


def run(n=None):
    t0 = time.time(); eps = [(e, c) for e, c, _ in W.episodes("gate")]
    if n:
        eps = [x for x in eps if x[0] < min(e for e, _ in eps) + n]
    W.pool_map(job, eps, W.CPU_WORKERS, 20, "undo"); W.log("undo", len(eps), "wall_s", round(time.time() - t0, 1))


def score(u, tol=TOL, m=M):
    """u (N, objects) -> (score, flagged)"""
    c = (u > tol).sum(0); return float(np.minimum(c, len(u) - c).max()) / len(u), bool(((c >= m) & (c <= len(u) - m)).any())


def analyse():
    D = W.decisions("gate"); H = dict(np.load(W.V1 / "lsf" / "irrm2_held_nl16.npz")); old = H["r"][H["pol"].astype(bool)]
    T_old = json.loads((W.RES / "irr_thr.json").read_text())["thr"]; U = []
    for e, c, _ in W.episodes("gate"):
        U += list(np.load(OUT / f"ep{e}_{c}.npz")["u"])
    assert len(U) == len(D["fork"])
    fork, cfg, ph, live = D["fork"], D["config"], D["phase"], ~D["fail0"]

    def table(tol, m):
        sc, fl = map(np.array, zip(*[score(u, tol, m) for u in U])); pre = np.isin(ph, PRE) & ~fork & live
        return sc, fl, {"fork_auroc": W.fork_auroc(D, sc), "recall_forks": round(float(fl[fork].mean()), 4),
                        "flag_rate_non_forks": round(float(fl[~fork & live].mean()), 4),
                        "pre_lower_non_fork_flag_rate": {"pooled": round(float(fl[pre].mean()), 4),
                                                         **{c: round(float(fl[pre & (cfg == n)].mean()), 4) for n, c in enumerate(P.CONFIGS)}},
                        "by_phase": {c: {p: {"n": int(k.sum()), "forks": int(fork[k].sum()), "flagged": round(float(fl[k].mean()), 3),
                                             "old_label_flagged": round(float((old[k] > T_old).mean()), 3)}
                                         for p in ("approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done")
                                         for k in [(cfg == n) & (ph == p) & live] if k.sum()} for n, c in enumerate(P.CONFIGS)}}
    sc, fl, main = table(TOL, M); a = main["fork_auroc"]
    L1 = a["auroc"] >= 0.85 and all(v["auroc"] is not None and v["auroc"] >= 0.75 for v in a["per_config"].values())
    L2 = all(main["pre_lower_non_fork_flag_rate"][c] <= 0.10 for c in P.CONFIGS); L3 = main["recall_forks"] >= 0.70
    umax = np.array([u.max(1) for u in U])                                # (decisions, N) largest object distance per copy
    out = {"protocol": "results/pnp/pnp_protocol.json stage1_amendment3", "time": W.now(), "N": N, "TOL": TOL, "M": M, "decisions": len(U),
           "forks": int(fork.sum()), "main": main, "L1": bool(L1), "L2": bool(L2), "L3": bool(L3), "PASS": bool(L1 and L2 and L3),
           "old_label_fork_auroc": W.fork_auroc(D, old)["auroc"],
           "copy_distance_quantiles_50_90_98_by_phase": {p: [round(float(v), 3) for v in np.quantile(umax[(ph == p) & ~fork & live], [0.5, 0.9, 0.98])]
                                                         for p in ("approach", "grasp", "lift", "carry", "lower", "release") if ((ph == p) & ~fork & live).any()},
           "sensitivity": {f"tol{t}_m{m}": {k: (v["auroc"] if k == "fork_auroc" else v) for k, v in table(t, m)[2].items() if k != "by_phase"}
                           for t, m in ((0.5, 2), (2.0, 2), (1.0, 1), (1.0, 3))}}
    (W.RES / "undo_label_check.json").write_text(json.dumps(out, indent=1))
    np.savez(W.RES / "undo_label_rows.npz", score=sc, flagged=fl, fork=fork, config=cfg, phase=ph, umax=umax)
    print(json.dumps({k: v for k, v in out.items() if k != "main"}, indent=1)); print(json.dumps(main, indent=1)[:6000])


# ---------------------------------------------------------------------------------- amendment 4: model-step (2-command) label
SUB = W.V1 / "undo" / "gate_sub"


def undo_step(sim, snap, start, cmds, seed, nz):
    """one copy of the 2-command undo test from a simulator snapshot -> u (objects,)"""
    P.restore(sim, snap); W.perception_shift(sim, np.random.default_rng(seed))
    for j in range(2):
        a = cmds[j].copy(); a[:3] -= nz[j]; sim.execute(a)
    sim.execute(np.r_[cmds[0][:3], cmds[0][3]].astype(np.float32)); sim.execute(np.r_[start[:3], start[3]].astype(np.float32))
    for _ in range(P.HOLD):
        sim.execute(P.hold_action(sim))
    pa = P.poses(sim)
    P.restore(sim, snap); W.perception_shift(sim, np.random.default_rng(seed))
    for _ in range(4 + P.HOLD):
        sim.execute(P.hold_action(sim))
    return obj_dist(pa, P.poses(sim))


def job_sub(args):
    """per gate decision, the chunk's 4 model steps: the sub-state is reached by the recorded plan without noise; at each, 16
    copies of the 2-command undo test on the plan's next 2 commands -> u (decisions, 4, N, objects)"""
    e, config = args
    out = SUB / f"ep{e}_{config}.npz"
    if out.exists():
        return "exists"
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gate", e, config))); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261112, 4, P.CONFIGS.index(config), int(e)]); U = []
    for i in range(len(S["chunk_index"])):
        plan = S["plan16"][i].astype(np.float32); W.restore_rec(sim, S, i); us = []
        for j in range(4):
            snap = sim.snapshot(); start, cmds = plan[2 * j], plan[2 * j + 1:2 * j + 3]; u = []
            for c in range(N):
                u.append(undo_step(sim, snap, start, cmds, int(rng.integers(2 ** 31)), la.noise_for(snippets, int(rng.integers(64))) * W.NOISE))
            us.append(u); P.restore(sim, snap)
            for a in cmds:
                sim.execute(a.copy())
        U.append(us)
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, u=np.array(U, np.float32)); tmp.replace(out)
    return "ok"


def sub_eps():
    return [(e, c) for e, c, _ in W.episodes("gate") if e < 84020]


def run_sub():
    t0 = time.time(); W.pool_map(job_sub, sub_eps(), W.CPU_WORKERS, 20, "undo_sub"); W.log("undo_sub wall_s", round(time.time() - t0, 1))


def analyse_sub():
    D = W.decisions("gate"); keep = D["ep"] < 84020; U4, U8 = [], []
    for e, c, _ in W.episodes("gate"):
        if e < 84020:
            U4 += list(np.load(SUB / f"ep{e}_{c}.npz")["u"]); U8 += list(np.load(OUT / f"ep{e}_{c}.npz")["u"])
    D = {k: v[keep] for k, v in D.items()}; fork, cfg, ph, live = D["fork"], D["config"], D["phase"], ~D["fail0"]
    assert len(U4) == len(fork)
    S4 = np.array([[score(u)[0] for u in us] for us in U4]); F4 = np.array([[score(u)[1] for u in us] for us in U4])
    sc, fl = S4.max(1), F4.any(1); sc8, fl8 = map(np.array, zip(*[score(u) for u in U8])); pre = np.isin(ph, PRE) & ~fork & live
    rate = lambda f: {"pooled": round(float(f[pre].mean()), 4), **{c: round(float(f[pre & (cfg == n)].mean()), 4) for n, c in enumerate(P.CONFIGS)}}
    a = W.fork_auroc(D, sc); r = rate(fl)
    L1 = a["auroc"] >= 0.85 and all(v["auroc"] is not None and v["auroc"] >= 0.75 for v in a["per_config"].values())
    L2 = all(r[c] <= 0.10 for c in "ABDE"); L3 = float(fl[fork].mean()) >= 0.70
    out = {"protocol": "results/pnp/pnp_protocol.json stage1_amendment4 (i)", "time": W.now(), "decisions": int(len(fork)), "forks": int(fork.sum()),
           "model_step_label": {"fork_auroc": a, "recall_forks": round(float(fl[fork].mean()), 4), "flag_rate_non_forks": round(float(fl[~fork & live].mean()), 4),
                                "pre_lower_non_fork_flag_rate": r,
                                "recall_forks_first_model_step_only": round(float(F4[:, 0][fork].mean()), 4),
                                "flagged_model_step_of_fork_decisions": [int(F4[fork][:, j].sum()) for j in range(4)],
                                "first_flagged_model_step_of_fork_decisions": [int((F4[fork].argmax(1)[F4[fork].any(1)] == j).sum()) for j in range(4)],
                                "by_phase": {c: {p: {"n": int(k.sum()), "forks": int(fork[k].sum()), "flagged": round(float(fl[k].mean()), 3), "chunk_label_flagged": round(float(fl8[k].mean()), 3)}
                                                 for p in ("approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done") for k in [(cfg == n) & (ph == p) & live] if k.sum()}
                                             for n, c in enumerate(P.CONFIGS)}},
           "chunk_label_same_decisions": {"fork_auroc": W.fork_auroc(D, sc8)["auroc"], "recall_forks": round(float(fl8[fork].mean()), 4), "pre_lower_non_fork_flag_rate": rate(fl8)},
           "L1": bool(L1), "L2_ABDE": bool(L2), "L3": bool(L3), "PROCEED": bool(L1 and L2 and L3)}
    (W.RES / "undo_step_check.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:7000])


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else None), "analyse": analyse, "run_sub": run_sub, "analyse_sub": analyse_sub}[sys.argv[1]]()
