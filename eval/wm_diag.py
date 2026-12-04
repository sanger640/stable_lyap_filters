"""Why does the learned state world model freeze leaning blocks? (pnp_protocol state_filter_v2 wm_topple_diagnosis, user 2026-11-27:
world-model route, step 1; diagnosis only, not RSS)
  record    Fig. A grid (eval/sep_phase.py: layout B tall neighbour on its +x edge, THETA x OMEGA, copy 0's perturbation of the truth run),
            hand holding still 2 s in the REAL simulator; state (pnp_sdata) every 2 commands = the model's 0.2 s step, and the commands
            -> results/program_b/wm_diag/traj.npz
  analyse   D1 coverage of the training data, D2 one-step (teacher forced) tilt change vs real, D3 pure model rollouts started at
            t = 0 ... 1.0 s of real topples; for wm_c10g.pt and wm_stm.pt -> diag.json, diag.png
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/wm_diag.py record|analyse"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import sep_phase as SP  # noqa: E402

OUT = ROOT / "results/program_b/wm_diag"
MODELS = {"wm_c10g": ROOT / "results/program_b/wm_play/wm_c10g.pt", "wm_stm": ROOT / "results/program_b/wm_stm/wm_stm.pt"}
TAG = os.environ.get("WMDIAG_TAG", "")      # WMDIAG_TAG (2026-11-27 overfit test): "_overfit" -> wm_c10g vs wm_overfit, outputs diag_overfit.*
if TAG == "_overfit":
    MODELS = {"wm_c10g": MODELS["wm_c10g"], "wm_overfit": OUT / "wm_overfit.pt"}
elif TAG == "_lean":
    MODELS = {"wm_c10g": MODELS["wm_c10g"], "wm_lean": OUT / "wm_lean.pt"}
elif TAG == "_shape":
    MODELS = {"wm_c10g": MODELS["wm_c10g"], "wm_shape": OUT / "wm_shape.pt"}
elif TAG == "_round2":
    MODELS = {"wm_err": OUT / "wm_err.pt", "wm_err12": OUT / "wm_err12.pt", "wm_err8k": OUT / "wm_err8k.pt"}
elif TAG == "_share":      # 2026-11-27 bigger_share: 128 new per batch, 40000 steps
    MODELS = {"wm_err": OUT / "wm_err.pt", "wm_err12s": OUT / "wm_err12s.pt", "wm_err8ks": OUT / "wm_err8ks.pt"}
elif TAG == "_round3":     # 2026-11-28 round 3 (bigger-share recipe)
    MODELS = {"wm_err": OUT / "wm_err.pt", "wm_err12s": OUT / "wm_err12s.pt", "wm_err123s": OUT / "wm_err123s.pt"}
elif TAG == "_errcmp":
    MODELS = {"wm_shape": OUT / "wm_shape.pt", "wm_err": OUT / "wm_err.pt", "wm_rnd": OUT / "wm_rnd.pt"}
NB = 1                       # the tall neighbour's token (sim.bodies[1])
STEPS = SP.HOLD_CMDS // 2    # 10 model steps of 0.2 s


def tilt_of(x, n=NB):
    """tilt (deg) of object token n from states (..., DIM); quaternion w, x, y, z"""
    o = x[..., n * 13:(n + 1) * 13]; qx, qy = o[..., 4], o[..., 5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1)))


def rec_row(i):
    IB, J, P, SD = SP._mods()
    sim, snap, b, half, xy0 = SP.base_sim()
    X = np.zeros((SP.NW, STEPS + 1, SD.DIM), np.float32); U = np.zeros((SP.NW, SP.HOLD_CMDS, 4), np.float32); top = np.zeros(SP.NW)
    for j in range(SP.NW):
        rng = np.random.default_rng([20261122, i, j])                        # copy 0 of sep_phase.truth_row
        th = SP.THETA[i] + rng.uniform(-SP.D_THETA, SP.D_THETA); w = SP.OMEGA[j] + rng.uniform(-SP.D_OMEGA, SP.D_OMEGA)
        SP.set_state(sim, snap, b, half, xy0, th, w); X[j, 0] = SD.state(sim)
        for c in range(SP.HOLD_CMDS):
            u = P.hold_action(sim); U[j, c] = np.asarray(u, np.float32)[:4]; sim.execute(u)
            if c % 2 == 1:
                X[j, c // 2 + 1] = SD.state(sim)
        _, kinds = P.failure(sim); top[j] = float(kinds["neighbour_toppled"] or kinds["neighbour_off_table"])
    return i, X, U, top


def record():
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(int(os.environ.get("DIAG_PROCS", 8))) as pool:
        rows = {i: (X, U, t) for i, X, U, t in pool.imap_unordered(rec_row, range(SP.NT))}
    X = np.stack([rows[i][0] for i in range(SP.NT)]); U = np.stack([rows[i][1] for i in range(SP.NT)]); T = np.stack([rows[i][2] for i in range(SP.NT)])
    np.savez(OUT / "traj.npz", X=X, U=U, toppled=T, theta=SP.THETA, omega=SP.OMEGA)
    print("recorded", X.shape, "toppled share", T.mean(), flush=True)


def coverage():
    """D1: object-states in the world model's training data (wm_play, seeds < VAL_FROM) by tilt and angular speed"""
    import wm_imag as WI
    import pnp_sdata as SD
    import pnp_task as P
    tl, sp, n_top = [], [], 0
    for seed, ci, s, a in WI.load_play():
        if seed >= WI.VAL_FROM:
            continue
        ex = SD.static(P.ALL_CONFIGS[ci])[:, 5] > 0.5
        for n in np.flatnonzero(ex):
            t = tilt_of(s, n); w = np.linalg.norm(s[:, n * 13 + 10:n * 13 + 13], axis=1)
            tl.append(t); sp.append(w)
            n_top += int((t[0] < 10) and (t.max() > 60))
    tl, sp = np.concatenate(tl), np.concatenate(sp)
    band = (tl > 5) & (tl < 45)
    return {"object_states": int(len(tl)), "tilt_5_45": int(band.sum()), "tilt_5_45_share_pct": round(100 * float(band.mean()), 3),
            "tilt_5_45_slow(<1rad/s)": int((band & (sp < 1)).sum()), "tilt_over_60": int((tl > 60).sum()),
            "objects_starting_upright_that_topple(>60)": n_top}


def analyse():
    import torch
    import pnp_task as P
    import wm_imag as WI
    d = np.load(OUT / "traj.npz"); X, U, top = d["X"], d["U"], d["toppled"]
    NT, NW = top.shape; ci = P.ALL_CONFIGS.index(SP.CONFIG)
    Xf = X.reshape(NT * NW, STEPS + 1, -1); Uf = U.reshape(NT * NW, SP.HOLD_CMDS, 4); topf = top.ravel().astype(bool)
    real_t = tilt_of(Xf)                                                 # (N, 11)
    res = {"real_share_toppled": round(float(topf.mean()), 4), "D1_coverage": coverage(), "models": {}}
    curves = {}
    for name, path in MODELS.items():
        wm = WI.load_wm(path, "cpu"); N = len(Xf); cf = torch.full((N,), ci)
        with torch.no_grad():
            # D2: one step from every real state
            one = np.stack([wm.step(torch.as_tensor(Xf[:, t]), cf, torch.as_tensor(Uf[:, 2 * t:2 * t + 2])).numpy() for t in range(STEPS)], 1)
            # D3: rollouts started from the real state at step t0
            ends = {}
            for t0 in range(0, 6):
                x = torch.as_tensor(Xf[:, t0])
                for t in range(t0, STEPS):
                    x = wm.step(x, cf, torch.as_tensor(Uf[:, 2 * t:2 * t + 2]))
                ends[t0] = tilt_of(x.numpy())
        dr = real_t[:, 1:] - real_t[:, :-1]; dp = tilt_of(one) - real_t[:, :-1]
        fall = topf[:, None] & (real_t[:, :-1] > 5) & (real_t[:, :-1] < 60) & (dr > 0)
        slope = float((dp[fall] * dr[fall]).sum() / (dr[fall] ** 2).sum())
        rest = (real_t[:, :-1] < 2) & (np.abs(dr) < 0.2)                   # resting upright: should stay
        by_tilt = {}
        for lo, hi in ((5, 15), (15, 30), (30, 45), (45, 60)):
            m = fall & (real_t[:, :-1] >= lo) & (real_t[:, :-1] < hi)
            by_tilt[f"{lo}-{hi}"] = {"n": int(m.sum()), "real_dtilt_deg": round(float(dr[m].mean()), 2) if m.any() else None,
                                     "model_dtilt_deg": round(float(dp[m].mean()), 2) if m.any() else None}
        D3 = {}
        for t0, e in ends.items():
            D3[f"start_{t0 * 0.2:.1f}s"] = {"real_topplers": int(topf.sum()), "model_ends_toppled(>=P.TOPPLE_DEG)": round(float((e[topf] >= P.TOPPLE_DEG).mean()), 3),
                                            "start_tilt_median_deg": round(float(np.median(real_t[topf, t0])), 1),
                                            "model_end_tilt_median_deg": round(float(np.median(e[topf])), 1)}
        D3["start_0.0s_all_cells_toppled_share"] = round(float((ends[0] >= P.TOPPLE_DEG).mean()), 4)
        res["models"][name] = {"D2_one_step": {"falling_steps": int(fall.sum()), "slope_model_vs_real_dtilt": round(slope, 3), "by_tilt": by_tilt,
                                               "resting_steps": int(rest.sum()), "resting_model_abs_dtilt_deg": round(float(np.abs(dp[rest]).mean()), 3)},
                               "D3_rollout_from_real_start": D3}
        curves[name] = (dr[fall], dp[fall], real_t[:, :-1][fall])
    (OUT / f"diag{TAG}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.8), sharey=True)
    for a, (name, (r, p_, t)) in zip(np.atleast_1d(ax), curves.items()):
        sc = a.scatter(r, p_, c=t, s=4, cmap="viridis", vmin=5, vmax=60); lim = [0, max(1.0, float(r.max()))]
        a.plot(lim, lim, "k--", lw=1); a.set_xlabel("real tilt change in 0.2 s (deg)"); a.set_title(f"{name}: one step on real topples", fontsize=10)
    np.atleast_1d(ax)[0].set_ylabel("model tilt change (deg)"); fig.colorbar(sc, ax=ax, label="tilt at start of step (deg)")
    fig.savefig(OUT / f"diag{TAG}.png", dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    {"record": record, "analyse": analyse}[sys.argv[1]]()
