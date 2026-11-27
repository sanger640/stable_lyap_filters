"""RSS Stage 1 figures from the C10g batch (user 2026-11-24 "go with that plan"; development seeds 140000-140199, Rorqual).
  robust   (a) wrong imagination, nominal world: protection kept = (policy - arm) / (policy - C10g) per arm, A-E and clutter
           (b) wrong world, the filter not told: failures per 1000 with nominal imagination, the adapter's posterior, and the true physics (oracle)
  compute  failures per 1000 vs imagined rollouts per episode: critic only, 2 / 4 / 8 / 16 copies, imagine at every check (no critic gate)
usage: python eval/paper_figs.py robust|compute|all  -> results/pnp/paper_figs/fig_{robust,compute}.{pdf,png}"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rss_analyze import summ, v2  # noqa: E402

OUT = Path("results/pnp/paper_figs"); RQ = Path("results/pnp/rss_rorqual"); AD = Path("results/pnp/adapt_rorqual"); LOC = Path("results/pnp/vary/state/rollouts")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
BLUE, ORANGE, GREEN, GREY, RED = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893", "#d03b3b"
SETS = {"fresh": ("A-E", BLUE), "clut": ("clutter", ORANGE)}


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())}


def style():
    """clean print style shared by the paper's plots (user 2026-11-27: cleaner figures): sized for one 3.45 in column, white, light grid"""
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 6.6, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.2, "ytick.labelsize": 6.4, "axes.labelsize": 6.6,
                         "axes.titlesize": 7.0, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "xtick.major.size": 2, "ytick.major.size": 0, "axes.linewidth": 0.6,
                         "mathtext.fontset": "dejavusans"})
    return plt


def per1000(R, ks):
    return 1000 * np.mean([v2(R[k]) for k in ks])


def both(fn):
    out = {}
    for st in SETS:
        out.update(load(fn(st)))
    return out


def robust():
    """A-E and clutter pooled (user 2026-11-27); same arms and pairing as before, one value per arm"""
    plt = style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 2.95), gridspec_kw={"height_ratios": [2.5, 1]})
    arms = [("dt4", "sim step ×4"), ("mass0.5", "mass ×0.5"), ("mass2", "mass ×2"), ("fric0.5", "friction ×0.5"), ("fric2", "friction ×2"),
            ("height1.2", "heights ×1.2"), ("height0.8", "heights ×0.8"), ("pos1cm_nb", "positions 1 cm off"), ("pos2cm_nb", "positions 2 cm off")]
    ref, pol = both(lambda st: RQ / f"rq_{st}_c10g.jsonl"), both(lambda st: LOC / f"vary_{st}_policy.jsonl"); kept = []
    for arm, _ in arms:
        A = both(lambda st: RQ / f"rq_{st}_c10g_{arm}.jsonl"); ks = sorted(set(A) & set(ref) & set(pol))
        P, F, R0 = (per1000(X, ks) for X in (pol, A, ref)); kept.append(min(100.0, 100 * (P - F) / (P - R0)))
    y = np.arange(len(arms))[::-1]
    for g in (0, 25, 50, 75, 100):
        a.axvline(g, color="#eeede9", lw=0.6, zorder=0)
    for yi, v in zip(y, kept):
        c = BLUE if v >= 70 else ORANGE
        a.plot([0, v], [yi, yi], color=c, lw=2.2, solid_capstyle="butt", alpha=0.35, zorder=1); a.plot(v, yi, "o", ms=4, color=c, zorder=3)
    a.set_yticks(y, [lab for _, lab in arms]); a.set_xlim(0, 112); a.set_ylim(-0.6, len(arms) - 0.4); a.set_xticks([0, 50, 100])
    a.set_xlabel("protection kept (% of the filter's)", labelpad=1.5); a.set_title("(a) Imagination wrong, world right", x=-0.37, ha="left", pad=4)
    a.spines["left"].set_visible(False)
    cases = [("fric0.5", "slippery"), ("mass2", "heavy")]; yb = np.arange(len(cases))[::-1]
    for i, (t, lab) in enumerate(cases):
        R = {a_: both(lambda st: AD / f"ad_{st}_{t}_{a_}.jsonl") for a_ in ("nominal", "posterior", "oracle")}
        ks = sorted(set.intersection(*(set(x) for x in R.values()))); v = {a_: per1000(x, ks) for a_, x in R.items()}
        b.plot([v["oracle"], v["nominal"]], [yb[i]] * 2, color="#e4e3df", lw=4, solid_capstyle="round", zorder=1)
        b.plot(v["nominal"], yb[i], "o", ms=4.2, color=GREY, zorder=3, label="nominal physics" if i == 0 else None)
        b.plot(v["oracle"], yb[i], "o", ms=4.2, color=GREEN, zorder=3, label="true physics (oracle)" if i == 0 else None)
        b.plot(v["posterior"], yb[i], "o", ms=4.6, color=BLUE, mec="white", mew=0.6, zorder=4, label="adapter (posterior)" if i == 0 else None)
        g = 100 * (v["nominal"] - v["posterior"]) / (v["nominal"] - v["oracle"])
        b.text(v["nominal"] + 6, yb[i], f"{g:.0f}% of gap", fontsize=5.8, color=INK2, va="center")
    b.set_yticks(yb, [c[1] for c in cases]); b.set_ylim(-0.7, len(cases) - 0.3); b.set_xlim(260, 500); b.spines["left"].set_visible(False)
    b.set_xlabel("failures per 1000 episodes", labelpad=1.5); b.set_title("(b) World wrong, filter not told", x=-0.37, ha="left", pad=4)
    b.legend(loc="upper center", bbox_to_anchor=(0.32, -0.62), ncol=3, fontsize=5.6, handletextpad=0.1, columnspacing=0.7, handlelength=1.0)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.93, bottom=0.2, hspace=0.75)
    save(fig, "fig_robust")


def compute():
    """failures vs imagined rollouts, A-E and clutter pooled (user 2026-11-27)"""
    plt = style()
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ref = both(lambda st: RQ / f"rq_{st}_c10g.jsonl"); pts = {}
    for arm in ("criticonly", "copies2", "copies4", "ref", "copies16", "always"):
        A = ref if arm == "ref" else both(lambda st: RQ / f"rq_{st}_c10g_{arm}.jsonl"); s = summ(A)
        pts[arm] = (s["rolls_per_ep"], 1000 * s["fail"] / s["n"])
    P = 1000 * np.mean([v2(r) for r in both(lambda st: LOC / f"vary_{st}_policy.jsonl").values()])
    for g in (0, 100, 200, 300):
        ax.axhline(g, color="#eeede9", lw=0.6, zorder=0)
    ax.axhline(P, color=INK2, lw=0.8, ls=(0, (4, 3))); ax.text(640, P + 6, "policy alone", fontsize=5.8, color=INK2, va="bottom", ha="right")
    line = [pts[k] for k in ("copies2", "copies4", "ref", "copies16")]
    ax.plot(*zip(*line), color=BLUE, lw=1.4, marker="o", ms=4, mec="white", mew=0.6, zorder=3)
    for (x, y_), n in zip(line, (2, 4, 8, 16)):
        ax.text(x, y_ + 13, f"{n}", fontsize=5.8, color=BLUE, ha="center", va="bottom", fontweight="bold")
    ax.text(line[-1][0] + 14, line[-1][1], "copies", fontsize=5.8, color=BLUE, va="center")
    ax.plot(*pts["always"], "s", ms=4, color=ORANGE, zorder=3); ax.text(pts["always"][0], pts["always"][1] + 14, "imagine at every\ncheck (no gate)", fontsize=5.6, color=ORANGE, ha="center", va="bottom", linespacing=1.05)
    ax.plot(*pts["criticonly"], "X", ms=5, color=RED, zorder=3); ax.text(pts["criticonly"][0] + 16, pts["criticonly"][1] - 4, "critic only (no imagination)", fontsize=5.6, color=RED, va="top")
    ax.set_xlabel("imagined rollouts per episode", labelpad=1.5); ax.set_ylabel("failures per 1000 episodes", labelpad=2)
    ax.set_ylim(0, 310); ax.set_xlim(-20, 660); ax.set_yticks([0, 100, 200, 300])
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.18)
    save(fig, "fig_compute")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400)


if __name__ == "__main__":
    w = sys.argv[1]
    if w in ("robust", "all"):
        robust()
    if w in ("compute", "all"):
        compute()
