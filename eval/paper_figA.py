"""One-column Fig. A for the RSS Stage 1 abstract (user 2026-11-26 "yes add fig a"): the simulator's single-block outcome map and the
headline critic's flags on it (same data as eval/sep_fig.py, panels (a) and (b) of sep_figA, redrawn at print size).
usage: python eval/paper_figA.py  -> results/pnp/paper_figs/figA.{pdf,png}"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sep_fig as F  # noqa: E402
import sep_phase as SP  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results/pnp/paper_figs"


def common(ax, half, show_y):
    th = np.linspace(SP.THETA[0], SP.THETA[-1], 400); ws, _, tc, _ = SP.analytic(half, th)
    ax.plot(th, ws, color=F.INK, lw=0.9, ls=(0, (4, 2.5)), zorder=5)
    ax.plot([tc], [0], "o", ms=3.8, mfc="white", mec=F.INK, mew=0.9, zorder=6)
    ax.set_xlim(SP.THETA[0], SP.THETA[-1]); ax.set_ylim(SP.OMEGA[0], SP.OMEGA[-1])
    ax.set_xticks([0, 10, 20]); ax.set_yticks([-3, 0, 3]); ax.tick_params(labelsize=5.8, length=2, pad=1.5)
    ax.set_xlabel("tilt (deg)", fontsize=6.2, labelpad=1)
    if show_y:
        ax.set_ylabel("tilt rate (rad/s)\nfalling back  |  tipping over", fontsize=6.0, labelpad=1)
    else:
        ax.set_yticklabels([])
    for s in ax.spines.values():
        s.set_edgecolor(F.GRID); s.set_linewidth(0.6)
    return tc


def cartoon(fig, rect):
    """a tall block resting on its edge: tilt theta about the bottom edge, tipping over (rate > 0) or falling back (rate < 0)"""
    import matplotlib.patches as mp
    from matplotlib.transforms import Affine2D
    ax = fig.add_axes(rect); ax.set_xlim(-1.25, 1.35); ax.set_ylim(-0.12, 1.42); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([-1.2, 1.3], [0, 0], color=F.INK2, lw=0.8)
    w, h, th = 0.32, 1.0, 16.0
    ax.add_patch(mp.Rectangle((-w, 0), w, h, fc="none", ec=F.GRID, lw=0.7, ls=(0, (2, 1.5))))
    blk = mp.Rectangle((-w, 0), w, h, fc="#b9895a", ec=F.INK, lw=0.6)
    blk.set_transform(Affine2D().rotate_deg(-th) + ax.transData); ax.add_patch(blk)
    ax.plot([0], [0], "o", ms=2.2, color=F.INK)
    a = np.radians(np.linspace(90, 90 - th, 20)); ax.plot(1.12 * np.cos(a), 1.12 * np.sin(a), color=F.INK, lw=0.6)
    ax.text(0.17, 1.2, "$\\theta$", fontsize=6.0, color=F.INK, ha="center", va="bottom")
    tip = np.array([-w * np.cos(np.radians(th)) + h * np.sin(np.radians(th)), w * np.sin(np.radians(th)) + h * np.cos(np.radians(th))])
    ax.annotate("", xy=tip + [0.42, -0.10], xytext=tip + [0.02, 0.06], arrowprops=dict(arrowstyle="-|>", color="#2a78d6", lw=0.9, mutation_scale=6, connectionstyle="arc3,rad=-0.3"))
    ax.annotate("", xy=tip + [-0.62, -0.02], xytext=tip + [-0.12, 0.08], arrowprops=dict(arrowstyle="-|>", color="#eb6834", lw=0.9, mutation_scale=6, connectionstyle="arc3,rad=0.3"))
    ax.text(tip[0] + 0.48, tip[1] + 0.06, "tips over\n$\\dot\\theta>0$", fontsize=5.0, color="#2a78d6", va="center", ha="left", linespacing=1.0)
    ax.text(tip[0] - 0.68, tip[1] + 0.06, "falls back\n$\\dot\\theta<0$", fontsize=5.0, color="#eb6834", va="center", ha="right", linespacing=1.0)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    T, share, maj, back = F.load(); half = tuple(T["half"])
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.12))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.89, bottom=0.355, wspace=0.07)
    cm = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#7fb0ea", "#2a78d6", "#1b4f8f"])
    ax[0].pcolormesh(SP.THETA, SP.OMEGA, share.T, cmap=cm, vmin=0, vmax=1, shading="nearest", rasterized=True)
    tc = common(ax[0], half, True)
    kw = dict(ha="center", va="center", fontsize=5.6)
    ax[0].text(5.2, 0.15, "upright", **kw, color=F.INK, fontweight="bold")
    ax[0].text(16.5, 2.2, "topples forward", **kw, color="white")
    ax[0].text(8.0, -2.8, "falls back, rocks\nover the far edge", **kw, color="white")
    ax[0].annotate("saddle", xy=(tc, 0), xytext=(15.0, -0.5), fontsize=5.6, color="white", arrowprops=dict(arrowstyle="-", color="white", lw=0.6))
    ax[0].set_title("(a) Simulator: share toppled", loc="left", fontsize=6.6, fontweight="bold", color=F.INK, pad=3)
    C = np.load(SP.OUT / "critic_C10g.npz"); flag = C["flag"]; m = F.errmap(maj, flag)
    ax[1].pcolormesh(SP.THETA, SP.OMEGA, m.T, cmap=ListedColormap([F.SURF, F.CAUGHT, F.MISSED, F.FALSE]), vmin=-0.5, vmax=3.5, shading="nearest", rasterized=True)
    common(ax[1], half, False)
    fwd = maj & ~back
    tpr_f = (fwd & flag).sum() / fwd.sum(); tpr_b = (back & flag).sum() / back.sum(); fpr = (~maj & flag).sum() / (~maj).sum()
    ax[1].set_title("(b) Critic's flags", loc="left", fontsize=6.6, fontweight="bold", color=F.INK, pad=3)
    ax[1].text(17, 2.3, f"tipping over:\n{100 * tpr_f:.0f}% caught", ha="center", va="center", fontsize=5.6, color="white")
    ax[1].text(9.0, -2.8, f"falling back:\n{100 * tpr_b:.0f}% caught", ha="center", va="center", fontsize=5.6, color="white")
    h = [Patch(fc=F.CAUGHT, label="topple, flagged"), Patch(fc=F.MISSED, label="topple, missed"),
         Patch(fc=F.FALSE, label="false alarm" + (" (none)" if fpr == 0 else f" ({100 * fpr:.0f}%)")), Line2D([], [], color=F.INK, lw=0.9, ls=(0, (4, 2.5)), label="separatrix (energy)")]
    cartoon(fig, [0.04, 0.0, 0.42, 0.245])
    fig.legend(handles=h, loc="lower right", ncol=1, frameon=False, bbox_to_anchor=(1.0, -0.015), fontsize=5.5, handlelength=1.3,
               columnspacing=1.0, handletextpad=0.4, labelspacing=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figA.{ext}", dpi=300)
    print("wrote", OUT / "figA.pdf", {"tpr_forward": round(float(tpr_f), 3), "tpr_back": round(float(tpr_b), 3), "fpr": round(float(fpr), 3)})


if __name__ == "__main__":
    main()
