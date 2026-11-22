"""Fig. A (RSS, user-approved 2026-11-22): the learned safety critic's boundary vs the separatrix of a single tipping block.
Layout B, its one tall thin neighbour (half sizes 0.008, 0.02, 0.05 m) placed resting on its +x bottom edge (away from the picked object,
the hand and the target spot) at tilt theta with tilt rate omega about that edge; the hand parked at its start pose (episode seed 140000).
  truth   8 copies per grid state (theta +- 0.3 deg, omega +- 0.05 rad/s, uniform), hand holding still 2 s (pnp_task.hold_action),
          share of copies whose neighbour ends toppled / off the table (pnp_task.failure kinds)
  critic  the deployed filter's critic (FilterIBE(dev).V, as eval/pnp_ibe.py builds it), V(s) and Q(s, hold) min over 8 perceived
          states (J.perceive), flag = Q_min <= (1 - J.GAMMA_CBF) V(s) as FilterIBE._edit; run once per JF_SUFFIX
  plot    figure + summary json
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C100g PNP_ARM=chunk python3 eval/sep_phase.py all"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/pnp/sep_phase"
CONFIG, SEED = "B", 140000
NT, NW = 40, 40
THETA = np.linspace(0.0, 24.0, NT)
OMEGA = np.linspace(-3.5, 3.5, NW)
COPIES, HOLD_CMDS = 8, 20
SUB = 5
D_THETA, D_OMEGA = 0.3, 0.05
G = 9.81
SUFFIXES = os.environ.get("SEP_SUFFIXES", "_C100g,_C10b").split(",")  # SEP_SUFFIXES (2026-11-22): add _C100bs etc.


def _mods():
    sys.path.insert(0, str(ROOT / "eval"))
    import pnp_ibe as IB
    return IB, IB.J, IB.J.P, IB.J.SD


def base_sim():
    """layout B after reset(SEED): the neighbour's upright position (yaw set to 0), its half sizes, the snapshot to restore"""
    IB, J, P, SD = _mods()
    sim = J.W.cpu_sim(CONFIG); sim.reset(SEED)
    b = sim.bodies[1]; gid = [i for i in range(sim.model.ngeom) if sim.model.geom_bodyid[i] == b][0]
    hx, hy, hz = (float(v) for v in sim.model.geom_size[gid])
    return sim, P.snapshot(sim), b, (hx, hy, hz), sim.data.xpos[b][:2].copy()


def set_state(sim, snap, b, half, xy0, theta_deg, omega):
    """restore the start scene, then put the neighbour on its +x bottom edge (edge on the tabletop) tilted theta about world y,
    rotating at omega about that edge (COM velocity = omega x r_edge->COM)"""
    IB, J, P, SD = _mods()
    P.restore(sim, snap); hx, hy, hz = half; th = np.radians(theta_deg)
    rx, rz = -hx * np.cos(th) + hz * np.sin(th), hx * np.sin(th) + hz * np.cos(th)
    piv = np.array([xy0[0] + hx, xy0[1], P.TABLE_Z])
    a = P.adr(sim, b); dof = sim.model.jnt_dofadr[sim.model.body_jntadr[b]]
    sim.data.qpos[a:a + 3] = piv + [rx, 0.0, rz]; sim.data.qpos[a + 3:a + 7] = [np.cos(th / 2), 0.0, np.sin(th / 2), 0.0]
    sim.data.qvel[dof:dof + 6] = [omega * rz, 0.0, -omega * rx, 0.0, omega, 0.0]
    sim.mj.mj_forward(sim.model, sim.data)


def truth_row(i):
    """one theta row: (NW, COPIES) toppled, final tilt, final |angvel|, toppled direction (+1 = +x), max horizontal slip of the +x pivot
    edge (m) while the block still leans on it (first phase, tilt < 45 deg) and max lift of the lowest corner (m) while tilt < 45 deg.
    Each 0.1 s hold command is run as SUB calls of steps_per_action / SUB physics steps with the same hold command (the same physics
    steps and controller calls in the same order) so the slip and lift are sampled every 20 ms"""
    IB, J, P, SD = _mods()
    sim, snap, b, half, xy0 = base_sim(); hx, hy, hz = half
    corners = np.array([[sx * hx, sy * hy, -hz] for sx in (-1, 1) for sy in (-1, 1)])
    keys = ["toppled", "tilt_end", "w_end", "dir", "slip", "lift"]; out = {k: np.zeros((NW, COPIES)) for k in keys}
    for j in range(NW):
        rng = np.random.default_rng([20261122, i, j])
        for k in range(COPIES):
            th = THETA[i] + rng.uniform(-D_THETA, D_THETA); w = OMEGA[j] + rng.uniform(-D_OMEGA, D_OMEGA)
            set_state(sim, snap, b, half, xy0, th, w)
            edge0 = sim.data.xpos[b] + sim.data.xmat[b].reshape(3, 3) @ np.array([hx, 0, -hz]); slip = lift = 0.0; first_phase = True
            spa = sim.steps_per_action; sim.steps_per_action = spa // SUB
            for _ in range(HOLD_CMDS * SUB):
                sim.execute(P.hold_action(sim))
                R = sim.data.xmat[b].reshape(3, 3); p = sim.data.xpos[b]
                first_phase = first_phase and R[0, 2] > 1e-3
                if np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) < P.TOPPLE_DEG:
                    if first_phase:
                        e = p + R @ np.array([hx, 0, -hz]); slip = max(slip, float(np.linalg.norm(e[:2] - edge0[:2])))
                    lift = max(lift, float((p[2] + (corners @ R.T)[:, 2]).min() - P.TABLE_Z))
            sim.steps_per_action = spa
            _, kinds = P.failure(sim); R = sim.data.xmat[b].reshape(3, 3)
            dof = sim.model.jnt_dofadr[sim.model.body_jntadr[b]]
            out["toppled"][j, k] = float(kinds["neighbour_toppled"] or kinds["neighbour_off_table"])
            out["tilt_end"][j, k] = P.tilts(sim)[1]; out["w_end"][j, k] = np.linalg.norm(sim.data.qvel[dof + 3:dof + 6])
            out["dir"][j, k] = np.sign(R[0, 2]); out["slip"][j, k] = slip; out["lift"][j, k] = lift
    return i, out


def truth():
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(8) as pool:
        rows = dict(pool.imap_unordered(truth_row, range(NT)))
    keys = rows[0].keys(); res = {k: np.stack([rows[i][k] for i in range(NT)]) for k in keys}
    sim, snap, b, half, xy0 = base_sim()
    np.savez(OUT / "truth.npz", theta=THETA, omega=OMEGA, half=np.array(half), xy0=xy0, **res)
    print("truth done", res["toppled"].mean())


def critic():
    """V(s), Q(s, hold) on the true state and min over 8 perceived states, and the deployed flag, for the critic of JF_SUFFIX"""
    import torch
    torch.set_num_threads(1)
    IB, J, P, SD = _mods(); V2 = IB.V2
    dev = "cpu"; F = IB.FilterIBE(dev=dev); ci = P.CONFIGS.index(CONFIG)
    sim, snap, b, half, xy0 = base_sim(); X, A = [], None
    for i in range(NT):
        for j in range(NW):
            set_state(sim, snap, b, half, xy0, THETA[i], OMEGA[j]); X.append(SD.state(sim))
            A = np.stack([P.hold_action(sim)] * 2) if A is None else A
    X = torch.as_tensor(np.stack(X)); A0 = torch.as_tensor(A); NN = J.NOISE_N; v, qt, qm = [], [], []
    with torch.no_grad():
        for n in range(len(X)):
            x = X[n:n + 1]; cfg = torch.full((NN,), ci)
            rng = np.random.default_rng([J.SEED, ci, n]); xs = J.perceive(x.repeat(NN, 1), rng)
            v.append(float(F.V(x, cfg[:1])))
            qt.append(float(F.V.q(x, cfg[:1], V2.d_policy(x, A0[None]))))
            qm.append(float(F.V.q(xs, cfg, V2.d_policy(xs, A0[None].expand(NN, -1, -1))).min()))
    v, qt, qm = (np.array(z).reshape(NT, NW) for z in (v, qt, qm))
    thr = (1 - J.GAMMA_CBF) * v; flag = qm <= thr
    suf = os.environ.get("JF_SUFFIX", "")
    np.savez(OUT / f"critic{suf}.npz", V=v, Q_true=qt, Q_min=qm, thr=thr, flag=flag, gamma_cbf=J.GAMMA_CBF, sacf=str(J.SACF), hold=A)
    print("critic", suf, J.SACF, "V range", v.min(), v.max(), "flag share", flag.mean())


def analytic(half, theta_deg):
    """forward separatrix omega_sep(theta) (spec: energy, rigid box about a fixed edge) and the rock-over-the-back-edge boundary
    omega_back(theta) (same energy model + Housner's impact on the -x edge, angular velocity ratio e = 1 - 1.5 sin^2 theta_c)"""
    hx, hy, hz = half; r = np.hypot(hx, hz); tc = np.arctan2(hx, hz); k = 1.5 * G / r; th = np.radians(theta_deg)
    w_sep = np.sign(tc - th) * np.sqrt(k * (1 - np.cos(th - tc)))
    e = 1 - 1.5 * np.sin(tc) ** 2
    inner = k * ((1 - np.cos(tc)) / e ** 2 - np.cos(tc - th) + np.cos(tc))
    w_back = -np.sqrt(np.maximum(inner, 0))
    return w_sep, w_back, np.degrees(tc), e


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool).ravel(); s = np.asarray(s, float).ravel(); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def crossings(theta, share):
    """theta values where the share crosses 0.5 along one omega row (linear interpolation)"""
    out = []
    for i in range(len(theta) - 1):
        a, c = share[i] - 0.5, share[i + 1] - 0.5
        if a == 0:
            out.append(theta[i])
        elif a * c < 0:
            out.append(theta[i] + (theta[i + 1] - theta[i]) * a / (a - c))
    return out


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    T = np.load(OUT / "truth.npz"); half = tuple(T["half"]); share = T["toppled"].mean(-1); maj = share > 0.5
    w_sep, w_back, tc_deg, e = analytic(half, THETA)
    tfine = np.linspace(THETA[0], THETA[-1], 600); ws_f, wb_f, _, _ = analytic(half, tfine)
    TT, WW = np.meshgrid(THETA, OMEGA, indexing="ij")
    an_fwd = WW > w_sep[:, None]; an_both = an_fwd | (WW < w_back[:, None])
    summ = {"config": CONFIG, "episode_seed": SEED, "neighbour_half_m": half, "grid": {"theta_deg": [THETA[0], THETA[-1], NT], "omega_rad_s": [OMEGA[0], OMEGA[-1], NW]},
            "copies": COPIES, "hold_s": HOLD_CMDS * 0.1, "perturb": {"theta_deg": D_THETA, "omega_rad_s": D_OMEGA}, "theta_c_deg": round(tc_deg, 3),
            "housner_e": round(e, 4), "truth": {"share_toppled_mean": round(float(share.mean()), 4), "majority_toppled_cells": int(maj.sum()),
            "tied_cells_4of8": int((share == 0.5).sum()), "mixed_cells": int(((share > 0) & (share < 1)).sum()),
            "toppled_backward_share_of_toppled": round(float(((T["dir"] < 0) & (T["toppled"] > 0)).sum() / max(1, T["toppled"].sum())), 4),
            "unsettled_copies_end_angvel_gt_0p5": int(((T["w_end"] > 0.5) & (T["toppled"] == 0)).sum()),
            "copies_tilt_end_20_45deg": int(((T["tilt_end"] > 20) & (T["tilt_end"] < 45)).sum()),
            "pivot_slip_mm_median_max": [round(float(np.median(T["slip"]) * 1000), 2), round(float(T["slip"].max() * 1000), 2)],
            "copies_slip_gt_2mm": int((T["slip"] > 0.002).sum()), "lift_mm_median_max": [round(float(np.median(T["lift"]) * 1000), 2), round(float(T["lift"].max() * 1000), 2)],
            "copies_lift_gt_2mm": int((T["lift"] > 0.002).sum())},
            "analytic_vs_truth": {"agree_forward_only": round(float((an_fwd == maj).mean()), 4), "agree_forward_plus_back": round(float((an_both == maj).mean()), 4)}}
    dist, signed, rows_no = [], [], 0
    for j in range(NW):
        th_an = tc_deg - np.degrees(np.arccos(np.clip(1 - OMEGA[j] ** 2 / (1.5 * G / np.hypot(half[0], half[2])), -1, 1))) * np.sign(OMEGA[j]) if OMEGA[j] != 0 else tc_deg
        if not (THETA[0] <= th_an <= THETA[-1]):
            continue
        cr = crossings(THETA, share[:, j])
        if not cr:
            rows_no += 1; continue
        c = min(cr, key=lambda z: abs(z - th_an)); dist.append(abs(c - th_an)); signed.append(c - th_an)
    summ["contour50_vs_analytic"] = {"rows_compared": len(dist), "rows_without_crossing": rows_no, "mean_abs_dtheta_deg": round(float(np.mean(dist)), 3) if dist else None,
                                     "median_abs_dtheta_deg": round(float(np.median(dist)), 3) if dist else None, "mean_signed_dtheta_deg": round(float(np.mean(signed)), 3) if dist else None,
                                     "max_abs_dtheta_deg": round(float(np.max(dist)), 3) if dist else None, "grid_step_theta_deg": round(float(THETA[1] - THETA[0]), 3)}
    crits = [(s, np.load(OUT / f"critic{s}.npz")) for s in SUFFIXES if (OUT / f"critic{s}.npz").exists()]
    summ["critics"] = {}; fwd = WW > w_back[:, None]
    for s, C in crits:
        V, Qm, Qt, fl = C["V"], C["Q_min"], C["Q_true"], C["flag"]
        summ["critics"][s] = {"file": str(C["sacf"]), "gamma_cbf": float(C["gamma_cbf"]), "V_range": [round(float(V.min()), 4), round(float(V.max()), 4)],
                              "V_negative_cells": int((V < 0).sum()), "flag_cells": int(fl.sum()),
                              "auroc_negV": round(auroc(maj, -V), 4), "auroc_negQmin_hold": round(auroc(maj, -Qm), 4),
                              "auroc_flag_margin_0.9V_minus_Qmin": round(auroc(maj, C["thr"] - Qm), 4), "auroc_flag_binary": round(auroc(maj, fl.astype(float)), 4),
                              "flag_agree_majority": round(float((fl == maj).mean()), 4), "Vneg_agree_majority": round(float(((V < 0) == maj).mean()), 4),
                              "flag_tpr": round(float(fl[maj].mean()), 4) if maj.any() else None, "flag_fpr": round(float(fl[~maj].mean()), 4) if (~maj).any() else None,
                              "spearman_V_vs_share": round(float(__import__("scipy.stats").stats.spearmanr(V.ravel(), share.ravel())[0]), 4),
                              "V_mean_upright_vs_toppled_cells": [round(float(V[~maj].mean()), 4), round(float(V[maj].mean()), 4)],
                              "Q_true_minus_Q_min_max": round(float((Qt - Qm).max()), 4),
                              "above_back_curve": {"cells": int(fwd.sum()), "majority_toppled": int(maj[fwd].sum()), "auroc_negV": round(auroc(maj[fwd], -V[fwd]), 4),
                                                   "auroc_negQmin_hold": round(auroc(maj[fwd], -Qm[fwd]), 4), "flag_agree_majority": round(float((fl[fwd] == maj[fwd]).mean()), 4),
                                                   "flag_tpr": round(float(fl[fwd & maj].mean()), 4), "flag_fpr": round(float(fl[fwd & ~maj].mean()), 4)},
                              "below_back_curve": {"cells": int((~fwd).sum()), "majority_toppled": int(maj[~fwd].sum()), "flag_tpr": round(float(fl[~fwd & maj].mean()), 4),
                                                   "V_negative_share": round(float((V[~fwd] < 0).mean()), 4)}}
    for s, C in crits:
        for name, f in (("V0", C["V"]), ("flag", C["Q_min"] - C["thr"])):
            d = []
            for i in range(NT):
                cr = crossings(OMEGA, f[i] + 0.5)
                if cr:
                    d.append(min(cr, key=lambda z: abs(z - w_sep[i])) - w_sep[i])
            summ["critics"][s][f"{name}_line_vs_separatrix_domega"] = {"theta_columns_with_line": len(d), "mean_abs_rad_s": round(float(np.mean(np.abs(d))), 3) if d else None,
                                                                       "mean_signed_rad_s": round(float(np.mean(d)), 3) if d else None}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))

    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    critic_col, names = "#e8710a", {"_C100g": "100-layout critic (headline, _C100g)", "_C10b": "10-layout critic (_C10b)", "_C100bs": "100 layouts + boundary restarts, 20k (_C100bs)"}
    n = max(1, len(crits)); fig, axes = plt.subplots(1, n, figsize=(5.2 * n + 0.8, 4.6), sharey=True, squeeze=False)
    for ax, (s, C) in zip(axes[0], crits or [(None, None)]):
        dt, dw = THETA[1] - THETA[0], OMEGA[1] - OMEGA[0]
        pm = ax.pcolormesh(np.r_[THETA - dt / 2, THETA[-1] + dt / 2], np.r_[OMEGA - dw / 2, OMEGA[-1] + dw / 2], share.T, cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=True)
        ax.plot(tfine, ws_f, "k--", lw=1.6)
        ok = wb_f > OMEGA[0]
        ax.plot(tfine[ok], wb_f[ok], color="k", ls="-.", lw=1.0)
        ax.plot([tc_deg], [0], marker="o", ms=8, mfc="white", mec="k", mew=1.6, zorder=5)
        ax.annotate("saddle", (tc_deg, 0), xytext=(6, -12), textcoords="offset points", fontsize=8)
        if C is not None:
            V, fm = C["V"], C["Q_min"] - C["thr"]
            if V.min() < 0 < V.max():
                ax.contour(TT, WW, V, levels=[0], colors=critic_col, linewidths=2.0, linestyles="solid")
            if fm.min() < 0 < fm.max():
                ax.contour(TT, WW, fm, levels=[0], colors=critic_col, linewidths=2.0, linestyles="dotted")
            m = summ["critics"][s]
            ax.set_title(f"{names.get(s, s)}\nAUROC(-V) {m['auroc_negV']:.2f}, flag agrees {100 * m['flag_agree_majority']:.0f}%", fontsize=9)
        ax.set_xlabel("tilt angle about the +x bottom edge, theta (deg)")
        ax.set_xlim(THETA[0] - dt / 2, THETA[-1] + dt / 2); ax.set_ylim(OMEGA[0] - dw / 2, OMEGA[-1] + dw / 2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].set_ylabel("tilt rate omega (rad/s, < 0 = falling back)")
    cb = fig.colorbar(pm, ax=axes[0].tolist(), fraction=0.035, pad=0.02); cb.set_label(f"share of {COPIES} copies toppled (sim, hand holding 2 s)")
    h = [Line2D([], [], color="k", ls="--", lw=1.6, label="separatrix (energy, about the +x edge)"),
         Line2D([], [], color="k", ls="-.", lw=1.0, label="rocks over the -x edge (energy + Housner impact)"),
         Line2D([], [], color=critic_col, lw=2.0, label="critic V = 0"),
         Line2D([], [], color=critic_col, lw=2.0, ls="dotted", label="critic flag line Q(hold) = 0.9 V"),
         Line2D([], [], ls="", marker="o", mfc="white", mec="k", label=f"saddle (theta_c = {tc_deg:.1f} deg, 0)")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.45, -0.01))
    fig.suptitle("Single block: learned boundary vs separatrix", fontsize=11)
    fig.subplots_adjust(bottom=0.25, top=0.83, left=0.08, right=0.86, wspace=0.08)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"sep_phase.{ext}", dpi=200)
    plt.close(fig)

    if crits:
        fig, axes = plt.subplots(1, len(crits), figsize=(5.2 * len(crits) + 0.8, 4.2), sharey=True, squeeze=False)
        for ax, (s, C) in zip(axes[0], crits):
            pm = ax.pcolormesh(THETA, OMEGA, C["V"].T, cmap="cividis", shading="nearest", rasterized=True)
            ax.contour(TT, WW, share, levels=[0.5], colors="w", linewidths=1.5)
            ax.plot(tfine, ws_f, "k--", lw=1.2); ax.set_title(f"{names.get(s, s)}: V(s) (white: copies' 50% contour)", fontsize=9)
            ax.set_xlabel("theta (deg)"); fig.colorbar(pm, ax=ax, fraction=0.05, pad=0.02, label="V")
        axes[0, 0].set_ylabel("omega (rad/s)"); fig.tight_layout(); fig.savefig(OUT / "sep_phase_critic_V.png", dpi=150); plt.close(fig)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "truth":
        truth()
    elif cmd == "critic":
        OUT.mkdir(parents=True, exist_ok=True); critic()
    elif cmd == "plot":
        plot()
    elif cmd == "all":
        truth()
        for s in SUFFIXES:
            subprocess.run([sys.executable, __file__, "critic"], env=dict(os.environ, JF_SUFFIX=s), check=True)
        plot()
