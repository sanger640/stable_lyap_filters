"""Fig. 1 v3 for the RSS Stage 1 abstract: v2 (eval/paper_fig1v2.py, unchanged) split into two figures (supervisor comment 2026-12-02:
"Use two separate figures for each of (a) and (b)"; "these subtitles do not seem to match well with Fig. 1b").
  fig1a: one episode, two runs, one row (policy alone 6.2 s / end, policy + filter 6.2 s / end), one column wide
  fig1b: the filter at one decision, v2's panel (b) with the steps numbered as the Method subsections: 1 when to imagine (critic),
         2 what is safe (imagination), 3 edit (trust region)
Same recorded states and copies as v2 (results/pnp/paper_figs/fig1_states_B_140002.npz, copies_B_140002.*), nothing re-simulated.
usage: MUJOCO_GL=egl python eval/paper_fig1v3.py   -> results/pnp/paper_figs/fig1a.{pdf,png}, fig1b.{pdf,png}"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_fig1v2 as F  # noqa: E402

OUT, INK, INK2, BLUE, GREEN, RED, SC, FR = F.OUT, F.INK, F.INK2, F.BLUE, F.GREEN, F.RED, F.SC, F.FR


def fig_a(plt, Rr):
    fig = plt.figure(figsize=(3.5, 0.98))
    n, gap, mid, x0 = 4, 0.008, 0.03, 0.004
    w = (1 - 2 * x0 - (n - 2) * gap - mid) / n; h = 0.80; y = 0.02
    for r, k in enumerate(("pol", "flt")):
        for c, f in enumerate(FR):
            x = x0 + (2 * r + c) * w + (r * (gap + mid)) + c * gap
            im = Rr["a"][(k, f)]; a = F.img_ax(fig, [x, y, w, h], F.crop(im, 0.12, 0.84, 0.10, 0.90))
            if f is None:
                H_, W_ = im.shape[:2]
                for kk, col in (("pol", RED), ("flt", GREEN)):
                    p_ = Rr["path"][kk][SC["p0"]:SC["p1"]] - [W_ * 0.10, H_ * 0.12]
                    a.plot(p_[:, 0], p_[:, 1], color=col, lw=1.3 if kk == k else 1.0, ls="-" if kk == k else (0, (2.2, 1.4)), alpha=0.95, zorder=4)
                    a.plot(*p_[-1], "o", ms=2.6, color=col, zorder=5)
                a.set_xlim(-0.5, W_ * 0.80 - 0.5); a.set_ylim(H_ * 0.72 - 0.5, -0.5)
            a.text(0.04, 0.96, f"{f / 10:.1f} s" if f else "end", transform=a.transAxes, va="top", fontsize=5.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
            if f is None:
                ok = k == "flt"; a.text(0.96, 0.04, "success" if ok else "toppled", transform=a.transAxes, ha="right", fontsize=5.6,
                                       color="white", bbox=dict(fc=GREEN if ok else RED, ec="none", pad=0.8))
        xl = x0 + 2 * r * w + r * (gap + mid) + w + gap / 2
        fig.text(xl, y + h + 0.025, ("policy alone", "policy + filter")[r], ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=RED if r == 0 else GREEN)
    return fig


def fig_b(plt, Rr, info):
    """v2's panel (b), same coordinates on a 7.16 in canvas, saved cropped to the panel; the edit is numbered as step 3"""
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(7.16, 2.62)); bx = 0.278

    def lane(y0, y1, fc, label, col):
        fig.patches.append(FancyBboxPatch((bx - 0.004, y0), 0.998 - bx, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure, fc=fc, ec="none", zorder=-5))
        fig.text(bx + 0.004, y1 - 0.02, label, ha="left", va="top", fontsize=6.8, fontweight="bold", color=col)

    def box(x, y, w_, h_, text, ec, fs=6.6, fc="white"):
        fig.patches.append(FancyBboxPatch((x, y), w_, h_, boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure, fc=fc, ec=ec, lw=0.9))
        fig.text(x + w_ / 2, y + h_ / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold")

    def path(pts, color, lw=1.0):
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            fig.lines.append(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure, color=color, lw=lw, solid_capstyle="butt"))
        F.arrow(fig, pts[-2], pts[-1], color=color, lw=lw)
    lane(0.52, 0.985, "#f3f7fd", "1  When to imagine: critic", BLUE); lane(0.02, 0.50, "#f2f9f5", "2  What is safe: imagination", GREEN)
    c1 = 0.72
    F.img_ax(fig, [bx + 0.006, c1 - 0.13, 0.08, 0.26], F.crop(Rr["now"], 0.04, 0.80, 0.08, 0.92))
    fig.text(bx + 0.010, c1 + 0.122, "now", ha="left", va="top", fontsize=5.8, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    cx0 = bx + 0.118; F.critic_icon(fig, [cx0, c1 - 0.075, 0.075, 0.15])
    F.arrow(fig, (bx + 0.089, c1), (cx0 + 0.014, c1), text="$s, a_\\pi$", toff=(0, 0.012), tc=INK)
    fig.text(cx0 + 0.040, c1 + 0.09, "critic", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=BLUE)
    gx0, gw_, gh_ = 0.505, 0.165, 0.15
    box(gx0, c1 - gh_ / 2, gw_, gh_, "$Q(s,a_\\pi) > \\beta\\,V(s)$ ?", BLUE, fs=7.0)
    F.arrow(fig, (cx0 + 0.080, c1), (gx0 - 0.003, c1))
    g1w, g2w, gh, by = 0.19, 0.19, 0.30, 0.05; g1x = bx + 0.012; g2x = 0.992 - g2w; ew = 0.235; ex = (g1x + g1w + g2x) / 2 - ew / 2
    rbw = 0.085; rbx = g2x + g2w / 2 - rbw / 2
    box(rbx, c1 - 0.05, rbw, 0.10, "robot", INK2, fs=7.4, fc="#f1f0ed")
    F.arrow(fig, (gx0 + gw_ + 0.003, c1), (rbx - 0.003, c1), text="yes: send $a_\\pi$", toff=(0, 0.012), tc=INK2, fs=6.4)
    gcx = gx0 + gw_ / 2; top2 = by + gh + 0.06
    path([(gcx, c1 - gh_ / 2 - 0.002), (gcx, 0.44), (g1x + g1w / 2, 0.44), (g1x + g1w / 2, top2 + 0.002)], RED)
    fig.text(gcx + 0.006, 0.49, "no (flagged): imagine", ha="left", va="bottom", fontsize=6.4, color=RED, fontweight="bold")
    F.grid8(fig, g1x, by, g1w, gh, Rr["pol"], Rr["pol_bad"], f"$a_\\pi$: {info['k_policy']} of 8 copies fail", RED)
    F.edit_panel(fig, [ex, by + 0.04, ew * 0.46, gh - 0.02], Rr["side"])
    F.tr_panel(fig, [ex + ew * 0.47, by + 0.03, ew * 0.53, gh - 0.01], Rr["tries"], info["tr_dbest"])
    fig.text(ex + ew / 2, by + gh + 0.018, "3  Edit the move in a trust region", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    F.arrow(fig, (g1x + g1w + 0.004, by + gh / 2), (ex - 0.004, by + gh / 2))
    F.grid8(fig, g2x, by, g2w, gh, Rr["edit"], Rr["edit_bad"], f"edit: {info['k_edit']} of 8 copies fail", GREEN)
    F.arrow(fig, (ex + ew + 0.004, by + gh / 2), (g2x - 0.004, by + gh / 2))
    F.arrow(fig, (g2x + g2w / 2, top2), (g2x + g2w / 2, c1 - 0.053), color=GREEN, lw=1.0)
    fig.text(g2x + g2w / 2 - 0.006, 0.49, "send the edit", ha="right", va="bottom", fontsize=6.4, color=GREEN, fontweight="bold")
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    S = F.states(None); Rr = F.renders(S); info = json.loads((OUT / f"copies_{F.TAG}.json").read_text())
    fa = fig_a(plt, Rr); fb = fig_b(plt, Rr, info)
    for ext in ("pdf", "png"):
        fa.savefig(OUT / f"fig1a.{ext}", dpi=400)
        fb.savefig(OUT / f"fig1b.{ext}", dpi=400, bbox_inches=Bbox([[0.268 * 7.16, 0.0], [7.16, 2.62]]))
    print("wrote", OUT / "fig1a.pdf", OUT / "fig1b.pdf")


if __name__ == "__main__":
    main()
