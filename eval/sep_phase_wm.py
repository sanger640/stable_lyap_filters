"""Fig. A, real simulator vs the learned world model (user 2026-11-25: "can u make fig a for real vs world model"; exploratory, not in RSS).
Same grid, states and per-copy perturbations as eval/sep_phase.py truth (layout B's tall neighbour on its +x bottom edge at tilt theta,
tilt rate omega, 8 copies, hand holding still 2 s), but the objects are moved by the world model exactly as in WM imagination
(eval/wm_imag.py install: the simulator runs the robot; after every 2 commands every object's pose / velocity is overwritten with the
model's prediction from the state at the start of the pair). Records topple (failure kinds as sep_phase), final tilt, final |angvel|.
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 MUJOCO_GL=egl JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/sep_phase_wm.py run|plot"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import sep_phase as SP  # noqa: E402

OUT = SP.OUT
TAG = os.environ.get("SEP_WM_TAG", "")                 # SEP_WM_TAG (2026-11-25): output name suffix, e.g. _stm for wm_stm.pt (model via WMI_MODEL)


def wm_wrap(s, wm, P, SD):
    """the WM-imagination execute of eval/wm_imag.py install (same logic), on one simulator"""
    import torch
    ex0 = type(s).execute; ci = P.ALL_CONFIGS.index(s.config); s._wm_buf = None; NO = SD.NOBJ

    def ex(u, _s=s):
        if _s._wm_buf is None:
            _s._wm_buf = (SD.state(_s), [np.asarray(u, np.float32)[:4].copy()]); return ex0(_s, u)
        x0, us = _s._wm_buf; us.append(np.asarray(u, np.float32)[:4].copy()); r = ex0(_s, u); _s._wm_buf = None
        with torch.no_grad():
            y = wm.step(torch.as_tensor(x0[None]), torch.as_tensor([ci]), torch.as_tensor(np.stack(us)[None])).numpy()[0]
        o = y[:NO * 13].reshape(NO, 13); m, d = _s.model, _s.data
        for n, b in enumerate(_s.bodies[:NO]):
            a = P.adr(_s, b); dof = m.jnt_dofadr[m.body_jntadr[b]]
            d.qpos[a:a + 3] = o[n, :3]; d.qpos[a + 3:a + 7] = o[n, 3:7] / np.linalg.norm(o[n, 3:7]); d.qvel[dof:dof + 6] = o[n, 7:13]
        _s.mj.mj_forward(m, d)
        return r
    s.execute = ex


def wm_row(i):
    import torch
    torch.set_num_threads(1)
    import wm_imag as WI
    IB, J, P, SD = SP._mods()
    wm = WI.load_wm(WI.MODEL, "cpu")
    sim, snap, b, half, xy0 = SP.base_sim(); wm_wrap(sim, wm, P, SD)
    out = {k: np.zeros((SP.NW, SP.COPIES)) for k in ("toppled", "tilt_end", "w_end", "dir")}
    for j in range(SP.NW):
        rng = np.random.default_rng([20261122, i, j])                       # the same per-copy perturbations as sep_phase.truth_row
        for k in range(SP.COPIES):
            th = SP.THETA[i] + rng.uniform(-SP.D_THETA, SP.D_THETA); w = SP.OMEGA[j] + rng.uniform(-SP.D_OMEGA, SP.D_OMEGA)
            SP.set_state(sim, snap, b, half, xy0, th, w); sim._wm_buf = None
            for _ in range(SP.HOLD_CMDS):
                sim.execute(P.hold_action(sim))
            _, kinds = P.failure(sim); R = sim.data.xmat[b].reshape(3, 3); dof = sim.model.jnt_dofadr[sim.model.body_jntadr[b]]
            out["toppled"][j, k] = float(kinds["neighbour_toppled"] or kinds["neighbour_off_table"])
            out["tilt_end"][j, k] = P.tilts(sim)[1]; out["w_end"][j, k] = np.linalg.norm(sim.data.qvel[dof + 3:dof + 6])
            out["dir"][j, k] = np.sign(R[0, 2])
    return i, out


def run():
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(int(os.environ.get("SEP_PROCS", 4))) as pool:
        rows = dict(pool.imap_unordered(wm_row, range(SP.NT)))
    res = {k: np.stack([rows[i][k] for i in range(SP.NT)]) for k in rows[0]}
    np.savez(OUT / f"wm{TAG}.npz", theta=SP.THETA, omega=SP.OMEGA, **res); print("wm done", res["toppled"].mean(), flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T, M = np.load(OUT / "truth.npz"), np.load(OUT / f"wm{TAG}.npz"); half = tuple(T["half"])
    st, sm = T["toppled"].mean(-1), M["toppled"].mean(-1)
    w_sep, w_back, tc, _ = SP.analytic(half, SP.THETA); tf = np.linspace(SP.THETA[0], SP.THETA[-1], 600); ws_f, wb_f, _, _ = SP.analytic(half, tf)
    ext = [SP.THETA[0], SP.THETA[-1], SP.OMEGA[0], SP.OMEGA[-1]]
    mixed_t, mixed_m = (st > 0) & (st < 1), (sm > 0) & (sm < 1)
    tilt_t, tilt_m = T["tilt_end"].ravel(), M["tilt_end"].ravel()
    summ = {"real_share_toppled": round(float(st.mean()), 4), "wm_share_toppled": round(float(sm.mean()), 4),
            "majority_agree": round(float(((st > 0.5) == (sm > 0.5)).mean()), 4),
            "real_topple_wm_not_cells": int(((st > 0.5) & (sm <= 0.5)).sum()), "wm_topple_real_not_cells": int(((sm > 0.5) & (st <= 0.5)).sum()),
            "mixed_cells_real_wm": [int(mixed_t.sum()), int(mixed_m.sum())],
            "copies_end_tilt_10_45deg_real_wm": [int(((tilt_t > 10) & (tilt_t < 45)).sum()), int(((tilt_m > 10) & (tilt_m < 45)).sum())],
            "copies_per_cell_agree_with_real_copy": round(float((T["toppled"] == M["toppled"]).mean()), 4),
            "copies": int(T["toppled"].size)}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for a, s, name in ((ax[0], st, "Real simulator"), (ax[1], sm, "Learned world model")):
        im = a.imshow(s.T, origin="lower", extent=ext, aspect="auto", cmap="Reds", vmin=0, vmax=1)
        a.contour(SP.THETA, SP.OMEGA, st.T, levels=[0.5], colors="k", linewidths=1.2)
        a.plot(tf, ws_f, "b--", lw=1); a.set_ylim(ext[2], ext[3])
        a.set_title(f"{name}: share of 8 copies toppled", fontsize=10); a.set_xlabel("tilt (deg)"); a.set_ylabel("tilt rate (rad/s)")
    fig.colorbar(im, ax=ax[:2], fraction=0.025, pad=0.01)
    bins = np.linspace(0, 95, 39)
    ax[2].hist(tilt_t, bins, alpha=0.6, label="real", color="k"); ax[2].hist(tilt_m, bins, alpha=0.6, label="world model", color="tab:orange")
    ax[2].set_yscale("log"); ax[2].set_xlabel("neighbour tilt after 2 s (deg)"); ax[2].set_ylabel("copies"); ax[2].legend(fontsize=8)
    ax[2].set_title("Where copies end up", fontsize=10)
    fig.text(0.01, 0.01, "black line: real 50% topple contour (both panels); blue dashed: energy separatrix. Layout B tall neighbour, hand still 2 s, 8 jittered copies per cell.", fontsize=8)
    fig.savefig(OUT / f"sep_real_vs_wm{TAG}.png", dpi=150, bbox_inches="tight"); (OUT / f"wm_summary{TAG}.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]]()
