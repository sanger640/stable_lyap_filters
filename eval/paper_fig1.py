"""Fig. 1 of the RSS Stage 1 abstract (user 2026-11-26 "go ahead with fig 1 and writing"): one episode, three views.
  (a) the scene: layout E, seed 140018, policy alone vs policy + C10g filter, from results/pnp/videos/headline_c10g/A_E_E_140018.mp4
      (left panel policy alone, right panel filter; frames 62 = 6.2 s and 124 = end)
  (b) the filter: critic decides when to imagine, 8 noisy copies decide what is safe, trust-region edit, no fallback
  (c) the decision at the filter's first edit while lowering (eval/sep_figB.py re-run, plane "hz": along the edit and up / down):
      share of the 8 copies that go wrong per offset of the policy's next two commands, the critic's flag line, the policy's move, the edit
usage: python eval/paper_fig1.py  -> results/pnp/paper_figs/fig1.{pdf,png}"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/pnp/paper_figs"
VID = ROOT / "results/pnp/videos/headline_c10g/A_E_E_140018.mp4"
FB = ROOT / "results/pnp/sep_phase"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
FRAMES = ((62, "6.2 s"), (124, "end"))
CROP = (slice(130, 370), (slice(150, 390), slice(638, 878)))       # rows; columns of the policy-alone and the filter panel (video 968 x 620)


def frames():
    import cv2
    v = cv2.VideoCapture(str(VID)); out = []
    for i, _ in FRAMES:
        v.set(cv2.CAP_PROP_POS_FRAMES, i); ok, f = v.read(); assert ok, i
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB); out.append([f[CROP[0], c] for c in CROP[1]])
    return out


def box(ax, xy, w, h, text, fc, ec, fs=6.6, bold_first=True):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=fc, ec=ec, lw=0.9))
    head, *rest = text.split("\n")
    if rest:
        ax.text(xy[0], xy[1] + h * 0.2, head, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold_first else "normal")
        ax.text(xy[0], xy[1] - h * 0.17, "\n".join(rest), ha="center", va="center", fontsize=fs - 1.0, color=INK2, linespacing=1.15)
    else:
        ax.text(xy[0], xy[1], head, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold_first else "normal")


def arrow(ax, a, b, text=None, side="right", color=INK2, fs=6.0, rad=0.0):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7, shrinkA=0, shrinkB=0,
                                                     connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax.text(mx + (0.025 if side == "right" else -0.025), my, text, ha="left" if side == "right" else "right", va="center", fontsize=fs, color=color)


def pipeline(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    cx, W = 0.43, 0.60
    ys = {"pol": 0.93, "crit": 0.72, "imag": 0.46, "edit": 0.19}
    box(ax, (cx, ys["pol"]), W, 0.09, "policy: next two commands $a_\\pi$", "#f1f0ed", GRID)
    box(ax, (cx, ys["crit"]), W, 0.15, "critic: $Q(s,a_\\pi) > 0.9\\,V(s)$?\nlearned once from task-free play", "#e6effb", BLUE)
    box(ax, (cx, ys["imag"]), W, 0.19, "imagine 8 noisy copies\nperception + execution noise;\nrun $a_\\pi$, the policy 1 s, hold 1 s", "#e6effb", BLUE)
    box(ax, (cx, ys["edit"]), W, 0.15, "edit $a_\\pi$ in a trust region\njudged by the same copies", "#e3f5ee", GREEN)
    box(ax, (0.90, 0.06), 0.17, 0.08, "robot", "#f1f0ed", GRID)
    arrow(ax, (cx, ys["pol"] - 0.045), (cx, ys["crit"] + 0.075))
    arrow(ax, (cx, ys["crit"] - 0.075), (cx, ys["imag"] + 0.095), "flagged", "left")
    arrow(ax, (cx, ys["imag"] - 0.095), (cx, ys["edit"] + 0.075), "$\\geq$1 of 8 fail", "left")
    rail = 0.90
    for y, t in ((ys["crit"], "safe"), (ys["imag"], "0 of 8\nfail")):
        ax.plot([cx + W / 2, rail], [y, y], color=INK2, lw=0.9)
        ax.text((cx + W / 2 + rail) / 2 + 0.005, y + 0.012, t, ha="center", va="bottom", fontsize=5.6, color=INK2, linespacing=1.05)
    ax.plot([cx, cx], [ys["edit"] - 0.075, 0.06], color=INK2, lw=0.9)
    arrow(ax, (cx, 0.06), (0.90 - 0.085, 0.06))
    arrow(ax, (rail, ys["crit"]), (rail, 0.06 + 0.04))
    ax.text(0.03, ys["crit"], "when to\nimagine", rotation=90, ha="center", va="center", fontsize=6.3, color=BLUE, fontstyle="italic")
    ax.text(0.045, (ys["imag"] + ys["edit"]) / 2, "what is safe", rotation=90, ha="center", va="center", fontsize=6.3, color=GREEN, fontstyle="italic")
    ax.text(cx - 0.03, 0.06, "no fallback\ncontroller", ha="right", va="center", fontsize=5.6, color=INK2, fontstyle="italic")


def decision(ax, fig):
    from matplotlib.colors import LinearSegmentedColormap
    Z = np.load(FB / "figB_E_140018.npz"); info = json.loads((FB / "figB_E_140018.json").read_text()); g, thr = Z["g"], info["thr"]
    K, Q, e = Z["hz_K"], Z["hz_Q"], Z["hz_edit"] * 1000
    cm = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#7fb0ea", "#2a78d6", "#1b4f8f"])
    im = ax.pcolormesh(g, g, K.T / 8, cmap=cm, vmin=0, vmax=1, shading="nearest", rasterized=True)
    ax.contour(g, g, K.T / 8, levels=[0.5], colors=INK, linewidths=0.9)
    ax.contourf(g, g, Q.T, levels=[thr, 99], colors="none", hatches=["//////"], zorder=3)
    ax.contour(g, g, Q.T, levels=[thr], colors="white", linewidths=2.4)
    ax.contour(g, g, Q.T, levels=[thr], colors=ORANGE, linewidths=1.3)
    ax.plot([0], [0], "o", ms=5.5, mfc="white", mec=INK, mew=1.1, zorder=6)
    ax.annotate("", xy=(e[0], e[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3, mutation_scale=9), zorder=7)
    ax.plot([e[0]], [e[1]], "s", ms=5, mfc=GREEN, mec=INK, mew=0.9, zorder=8)
    ax.text(-2, 3, f"policy: {info['k_policy_cl']} of 8 fail", ha="right", va="bottom", fontsize=6, color=INK,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=9)
    ax.text(e[0] + 2.5, e[1] - 3.5, f"edit: {info['k_edit_cl']} of 8", ha="left", va="top", fontsize=6, color=INK,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=9)
    ax.set_xlim(-40, 40); ax.set_ylim(-40, 40); ax.set_aspect("equal")
    ax.set_xticks([-40, -20, 0, 20, 40]); ax.set_yticks([-40, -20, 0, 20, 40])
    ax.tick_params(labelsize=6, length=2, pad=1.5)
    ax.set_xlabel("offset along the edit (mm)", fontsize=6.4, labelpad=1); ax.set_ylabel("offset up / down (mm)", fontsize=6.4, labelpad=0)
    for s in ax.spines.values():
        s.set_edgecolor(GRID)
    return im


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titlesize": 7.4, "axes.titleweight": "bold", "axes.titlecolor": INK})
    F = frames()
    fig = plt.figure(figsize=(7.16, 2.55))
    # (a) scene: 2 x 2
    x0, y0, w, h, gap = 0.005, 0.10, 0.158, 0.36, 0.008
    for r, ((_, tl), pair) in enumerate(zip(FRAMES, F)):
        for c, img in enumerate(pair):
            a = fig.add_axes([x0 + c * (w + gap), y0 + (1 - r) * (h + 0.02), w, h]); a.imshow(img); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_edgecolor(GRID); s.set_linewidth(0.6)
            if r == 0:
                a.set_title(("policy alone", "policy + filter")[c], fontsize=7, pad=2.5, color=INK)
            a.text(0.03, 0.96, tl, transform=a.transAxes, va="top", fontsize=5.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.8))
            if r == 1:
                ok = c == 1
                a.text(0.97, 0.04, "success" if ok else "neighbour toppled", transform=a.transAxes, ha="right", fontsize=5.8,
                       color="white", bbox=dict(fc=GREEN if ok else RED, ec="none", pad=0.9))
    fig.text(x0, 0.965, "(a) One episode, two runs", fontsize=7.4, fontweight="bold", color=INK)
    fig.text(x0, 0.03, "layout E, same seed in both runs", fontsize=5.6, color=INK2)
    # (b) pipeline
    pa = fig.add_axes([0.335, 0.04, 0.30, 0.86]); pipeline(pa)
    fig.text(0.34, 0.965, "(b) The filter, every 0.2 s", fontsize=7.4, fontweight="bold", color=INK)
    # (c) decision map
    ca = fig.add_axes([0.695, 0.215, 0.235, 0.66]); im = decision(ca, fig)
    fig.text(0.66, 0.965, "(c) The decision when the critic flags", fontsize=7.4, fontweight="bold", color=INK)
    cax = fig.add_axes([0.94, 0.215, 0.009, 0.66]); cb = fig.colorbar(im, cax=cax); cb.outline.set_edgecolor(GRID)
    cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(labelsize=5.6, length=2, pad=1); cb.set_label("share of the 8 copies that fail", fontsize=5.8, color=INK2, labelpad=2)
    hnd = [Line2D([], [], color=INK, lw=0.9, label="4 of 8 fail"), Line2D([], [], color=ORANGE, lw=1.3, label="critic's flag line"),
           Patch(fc="white", ec=INK2, hatch="//////", lw=0.5, label="critic: safe"),
           Line2D([], [], marker="o", ls="", ms=4.5, mfc="white", mec=INK, label="policy's move"), Line2D([], [], marker="s", ls="", ms=4, mfc=GREEN, mec=INK, label="filter's edit")]
    fig.legend(handles=hnd, loc="lower left", bbox_to_anchor=(0.655, -0.01), ncol=3, frameon=False, fontsize=5.6, handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1.{ext}", dpi=300)
    print("wrote", OUT / "fig1.pdf")


if __name__ == "__main__":
    main()
