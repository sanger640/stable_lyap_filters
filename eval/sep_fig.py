"""Fig. A, redrawn for reading (user 2026-11-22: "make fig A prettier and clearer, hard to read and interpret").
Inputs from eval/sep_phase.py (results/pnp/sep_phase/truth.npz, critic<suffix>.npz). Two figures:
  sep_figA.{png,pdf}   (a) what the simulator says: the three outcomes of a tilted block, the separatrix through the saddle;
                       (b, c) error maps of the headline critic (final 200k) and its 100k checkpoint: caught / missed topples, false alarms
  sep_ckpt.{png,pdf}   error maps of the 20k / 50k / 100k / 200k checkpoints (why the 200k critic is worse)
  sep_V_ckpt.{png,pdf} the critic's value V(s) itself over the same grid at 20k / 50k / 100k / 200k (diverging: red = V < 0, predicted failure)
Colours: one sequential hue for the share of copies toppled; three categorical slots (validated all-pairs) for the error maps.
usage: python eval/sep_fig.py"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sep_phase as SP  # noqa: E402

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
CAUGHT, MISSED, FALSE = "#2a78d6", "#eb6834", "#1baf7a"
CKPT = [("_C10g_u20000", "20k updates"), ("_C10g_u50000", "50k updates"), ("_C10g_u100000", "100k updates"), ("_C10g", "200k updates (final, headline)")]   # headline _C10g (user 2026-11-23; was _C100g)


def style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.facecolor": "white",
                         "axes.facecolor": SURF, "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})


def load():
    T = np.load(SP.OUT / "truth.npz"); share = T["toppled"].mean(-1); maj = share > 0.5
    d = np.where(T["toppled"] > 0, T["dir"], 0).sum(-1); back = maj & (d < 0)
    return T, share, maj, back


def errmap(maj, flag):
    """0 correct pass, 1 caught topple, 2 missed topple, 3 false alarm"""
    m = np.zeros(maj.shape, int); m[maj & flag] = 1; m[maj & ~flag] = 2; m[~maj & flag] = 3
    return m


def axes_common(ax, half, show_y=True):
    th = np.linspace(SP.THETA[0], SP.THETA[-1], 400); ws, wb, tc, _ = SP.analytic(half, th)
    ax.plot(th, ws, color=INK, lw=1.4, ls=(0, (5, 3)), zorder=5)
    ax.plot([tc], [0], "o", ms=7, mfc="white", mec=INK, mew=1.4, zorder=6)
    ax.set_xlim(SP.THETA[0], SP.THETA[-1]); ax.set_ylim(SP.OMEGA[0], SP.OMEGA[-1])
    ax.set_xlabel("tilt angle (deg)")
    if show_y:
        ax.set_ylabel("tilt rate (rad/s)\n<- falling back  |  tipping over ->")
    return tc


def panel_truth(ax, plt, T, share):
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#7fb0ea", "#2a78d6", "#1b4f8f"])
    ax.pcolormesh(SP.THETA, SP.OMEGA, share.T, cmap=cm, vmin=0, vmax=1, shading="nearest", rasterized=True)
    tc = axes_common(ax, tuple(T["half"]))
    kw = dict(ha="center", va="center", fontsize=9.5)
    ax.text(5.0, 0.2, "stays upright", **kw, color=INK, fontweight="bold")
    ax.text(17.5, 2.0, "topples forward\n(over the edge it leans on)", **kw, color="white")
    ax.text(7.0, -2.85, "falls back fast and\nrocks over the far edge", **kw, color="white")
    ax.annotate(f"saddle: balanced on the edge\n({tc:.1f} deg, at rest)", xy=(tc, 0), xytext=(13.5, -0.55), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.annotate("separatrix\n(energy theory)", xy=(3.0, 1.33), xytext=(0.6, 2.75), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_title("(a) Simulator: what really happens", loc="left", pad=17)
    ax.text(0, 1.012, "8 slightly perturbed copies per cell, hand holding still 2 s", transform=ax.transAxes, fontsize=8.8, color=INK2, va="bottom")
    return cm


def panel_err(ax, plt, T, maj, back, suf, name, show_y=False, short=False):
    from matplotlib.colors import ListedColormap
    C = np.load(SP.OUT / f"critic{suf}.npz"); flag = C["flag"]; m = errmap(maj, flag)
    ax.pcolormesh(SP.THETA, SP.OMEGA, m.T, cmap=ListedColormap([SURF, CAUGHT, MISSED, FALSE]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    axes_common(ax, tuple(T["half"]), show_y)
    tpr = (maj & flag).sum() / max(1, maj.sum()); fpr = (~maj & flag).sum() / max(1, (~maj).sum())
    fwd = maj & ~back; tpr_f = (fwd & flag).sum() / max(1, fwd.sum()); tpr_b = (back & flag).sum() / max(1, back.sum())
    ax.set_title(name, loc="left", pad=17)
    sub = (f"catches {100 * tpr:.0f}% of topples · false alarms {100 * fpr:.0f}%" if short else
           f"catches {100 * tpr:.0f}% of topples (tipping over {100 * tpr_f:.0f}%, falling back {100 * tpr_b:.0f}%) · false alarms {100 * fpr:.0f}%")
    ax.text(0, 1.012, sub,
            transform=ax.transAxes, fontsize=8.3, color=INK2, va="bottom")
    return {"tpr": round(float(tpr), 3), "tpr_forward": round(float(tpr_f), 3), "tpr_back": round(float(tpr_b), 3), "fpr": round(float(fpr), 3)}


def legend(fig, y, x=0.5):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    h = [Patch(fc=CAUGHT, label="topple the critic flags (caught)"), Patch(fc=MISSED, label="topple the critic misses"),
         Patch(fc=FALSE, label="false alarm (stays upright, flagged)"), Patch(fc=SURF, ec=GRID, label="stays upright, not flagged"),
         Line2D([], [], color=INK, ls=(0, (5, 3)), label="separatrix (energy theory)"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="saddle")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(x, y), fontsize=9.5)


def main():
    import json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt); T, share, maj, back = load(); out = {}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.4), sharey=True)
    cm = panel_truth(ax[0], plt, T, share)
    out["C10g"] = panel_err(ax[1], plt, T, maj, back, "_C10g", "(b) Headline critic C10g (10 layouts, 200k)")
    out["C100g_100k"] = panel_err(ax[2], plt, T, maj, back, "_C100g_u100000", "(c) 100-layout critic, 100k updates")
    fig.suptitle("A tall block tilted on its bottom edge and let go: does it topple, and does the critic see it coming?", fontsize=12.5, color=INK, x=0.07, ha="left", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.29, wspace=0.08)
    pos = ax[0].get_position(); cax = fig.add_axes([pos.x0, 0.115, pos.width * 0.9, 0.026])
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1)); cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("(a) share of the 8 copies that topple", color=INK2); cb.outline.set_edgecolor(GRID)
    legend(fig, 0.02, x=0.68)
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_figA.{ext}", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(19, 5.6), sharey=True)
    for i, (suf, name) in enumerate(CKPT):
        out[name] = panel_err(ax[i], plt, T, maj, back, suf, name, show_y=(i == 0), short=True)
    fig.suptitle("The headline critic (C10g) during training: error maps at 20k, 50k, 100k and 200k updates", fontsize=12.5, color=INK, x=0.06, ha="left", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.25, wspace=0.07); legend(fig, 0.0)
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_ckpt.{ext}", dpi=170)
    v_evolution(plt, T, share)
    (SP.OUT / "figA_metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


def v_evolution(plt, T, share):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    cm = LinearSegmentedColormap.from_list("div", ["#8f2524", "#e34948", "#f4b9b8", "#f0efec", "#b9d2f2", "#2a78d6", "#1b4f8f"])
    fig, ax = plt.subplots(1, 4, figsize=(19, 5.6), sharey=True); norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for i, (suf, name) in enumerate(CKPT):
        V = np.load(SP.OUT / f"critic{suf}.npz")["V"]
        im = ax[i].pcolormesh(SP.THETA, SP.OMEGA, V.T, cmap=cm, norm=norm, shading="gouraud", rasterized=True)
        ax[i].contour(SP.THETA, SP.OMEGA, share.T, levels=[0.5], colors=INK, linewidths=1.0, linestyles="solid")
        ax[i].contour(SP.THETA, SP.OMEGA, V.T, levels=[0.0], colors="white", linewidths=3.2)
        ax[i].contour(SP.THETA, SP.OMEGA, V.T, levels=[0.0], colors="#8f2524", linewidths=1.6)
        axes_common(ax[i], tuple(T["half"]), show_y=(i == 0))
        neg = (V < 0).mean(); ax[i].set_title(name, loc="left", pad=17)
        ax[i].text(0, 1.012, f"V range {V.min():+.2f} to {V.max():+.2f} · {100 * neg:.0f}% of states V < 0", transform=ax[i].transAxes, fontsize=8.3, color=INK2, va="bottom")
    fig.suptitle("The headline critic's (C10g) value V(s) for the tilted block as training goes on (red = predicts failure, blue = predicts safe)", fontsize=12.5, color=INK, x=0.06, ha="left", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.92, top=0.80, bottom=0.25, wspace=0.07)
    cax = fig.add_axes([0.935, 0.25, 0.01, 0.55]); cb = fig.colorbar(im, cax=cax); cb.set_label("critic value V(s)", color=INK2); cb.outline.set_edgecolor(GRID)
    h = [Line2D([], [], color="#8f2524", lw=1.8, label="critic's V = 0 line (its predicted boundary)"), Line2D([], [], color=INK, lw=1.0, label="true boundary (simulator, 50% of copies topple)"),
         Line2D([], [], color=INK, ls=(0, (5, 3)), lw=1.4, label="separatrix (energy theory)"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="saddle")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.02), fontsize=9.5)
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_V_ckpt.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
