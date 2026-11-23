"""Fig. A under imperfect imagination (user 2026-11-22: "do wrong physical params make it worse because the saddle / separatrix moves?").
Re-runs eval/sep_phase.py's simulator truth (layout B's tall neighbour tilted about its +x bottom edge, theta x omega grid, 8 copies,
hand still 2 s) in a simulator with ONE wrong parameter, as the RSS imperfect-imagination arms (eval/pnp_rss.py) give the imagined copies:
  fric0.5 / fric2      sliding friction of every geom x k
  mass0.5 / mass2      the block's mass and inertia x k
  height0.8 / height1.2  the block's height x k (footprint unchanged; it is placed on its edge with the new height, same theta / omega)
  dt4                  physics timestep x 4 (cheap simulator)
Each grid cell then says what imagination would predict for that true (theta, omega). Compared with the perfect-simulator truth
(results/pnp/sep_phase/truth.npz): majority outcome differs (optimistic = imagination says stays upright but it topples; pessimistic = the
reverse), and the 50 % contour shift.
usage: SEPM=<name> python eval/sep_mismatch.py truth [workers]  -> results/pnp/sep_phase/truth_mm_<name>.npz
       python eval/sep_mismatch.py plot                           -> sep_mismatch.png / .pdf + mismatch_summary.json"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sep_phase as SP  # noqa: E402

NAMES = ["fric0.5", "fric2", "mass0.5", "mass2", "height0.8", "height1.2", "dt4"]
MM = os.environ.get("SEPM", "")
_base0 = SP.base_sim


def _base_mm():
    sim, snap, b, half, xy0 = _base0()
    m = sim.model; hx, hy, hz = half
    if MM.startswith("fric"):
        m.geom_friction[:, 0] *= float(MM[4:])
    elif MM.startswith("mass"):
        k = float(MM[4:]); m.body_mass[b] *= k; m.body_inertia[b] *= k
    elif MM.startswith("height"):
        k = float(MM[6:]); gid = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b][0]
        m.geom_size[gid, 2] = hz * k; m.geom_rbound[gid] = float(np.linalg.norm(m.geom_size[gid])); m.geom_aabb[gid, 3:] = m.geom_size[gid]
        hz = hz * k
    elif MM == "dt4":
        m.opt.timestep *= 4; sim.steps_per_action = max(1, int(round(sim.steps_per_action / 4)))
        SP.SUB = next(s for s in (5, 4, 3, 2, 1) if sim.steps_per_action % s == 0)
    return sim, snap, b, (hx, hy, hz), xy0


if MM:
    SP.base_sim = _base_mm


def row(i):
    return SP.truth_row(i)


def truth(workers):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = dict(pool.imap_unordered(row, range(SP.NT)))
    res = {k: np.stack([rows[i][k] for i in range(SP.NT)]) for k in rows[0]}
    sim, snap, b, half, xy0 = SP.base_sim()
    np.savez(SP.OUT / f"truth_mm_{MM}.npz", theta=SP.THETA, omega=SP.OMEGA, half=np.array(half), **res)
    print("truth", MM, "share toppled", res["toppled"].mean(), "half", half)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T0 = np.load(SP.OUT / "truth.npz"); s0 = T0["toppled"].mean(2); maj0 = s0 > 0.5; half0 = tuple(T0["half"])
    TH, OM = SP.THETA, SP.OMEGA; summ = {}
    names = [n for n in NAMES if (SP.OUT / f"truth_mm_{n}.npz").exists()]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True); axes = axes.ravel()
    for ax, n in zip(axes, ["perfect"] + names):
        if n == "perfect":
            s, half = s0, half0
        else:
            T = np.load(SP.OUT / f"truth_mm_{n}.npz"); s = T["toppled"].mean(2); half = tuple(T["half"])
            maj = s > 0.5; opt = (~maj & maj0).mean(); pes = (maj & ~maj0).mean()
            summ[n] = {"cells_majority_differs": round(float((maj != maj0).mean()), 4), "optimistic_share": round(float(opt), 4),
                       "pessimistic_share": round(float(pes), 4), "share_toppled": round(float(s.mean()), 4),
                       "theta_c_deg": round(float(np.degrees(np.arctan(half[0] / half[2]))), 2)}
        im = ax.pcolormesh(TH, OM, s.T, cmap="Blues", vmin=0, vmax=1, shading="nearest")
        ax.contour(TH, OM, s0.T, levels=[0.5], colors="k", linestyles="--", linewidths=1.2)
        if n != "perfect":
            ax.contour(TH, OM, s.T, levels=[0.5], colors="#e8710a", linewidths=1.6)
            d = summ[n]; ttl = f"{n}: differs {100 * d['cells_majority_differs']:.0f}% (opt {100 * d['optimistic_share']:.0f}%, pes {100 * d['pessimistic_share']:.0f}%)"
        else:
            ttl = f"perfect simulator (theta_c {np.degrees(np.arctan(half0[0] / half0[2])):.1f} deg)"
        tc = np.degrees(np.arctan(half[0] / half[2])); ax.plot([tc], [0], "o", mfc="w", mec="k", ms=6)
        ax.set_title(ttl, fontsize=9)
    for ax in axes[len(names) + 1:]:
        ax.axis("off")
    for ax in axes[4:]:
        ax.set_xlabel("tilt theta (deg)")
    for ax in axes[::4]:
        ax.set_ylabel("tilt rate omega (rad/s)")
    fig.suptitle("Where the imagined boundary moves under one wrong parameter (black dashed: true 50% boundary; orange: imagined; circle: saddle)")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="share of 8 copies toppled")
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_mismatch.{ext}", dpi=150)
    (SP.OUT / "mismatch_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"truth": lambda: truth(int(sys.argv[2]) if len(sys.argv) > 2 else 8), "plot": plot}[sys.argv[1]]()
