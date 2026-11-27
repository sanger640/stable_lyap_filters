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
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893"
SETS = {"fresh": ("A-E", BLUE), "clut": ("clutter", ORANGE)}


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())}


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                         "figure.facecolor": "white", "axes.facecolor": SURF, "savefig.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    return plt


def per1000(R, ks):
    return 1000 * np.mean([v2(R[k]) for k in ks])


def robust():
    plt = style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.5), gridspec_kw={"height_ratios": [1.95, 1]})   # one column (user 2026-11-27)
    arms = [("dt4", "4 ms sim step"), ("height1.2", "heights ×1.2"), ("mass0.5", "mass ×0.5"), ("mass2", "mass ×2"), ("fric0.5", "friction ×0.5"),
            ("fric2", "friction ×2"), ("height0.8", "heights ×0.8"), ("pos1cm_nb", "positions 1 cm off"), ("pos2cm_nb", "positions 2 cm off")]
    kept = {}
    for st in SETS:
        ref = load(RQ / f"rq_{st}_c10g.jsonl"); pol = load(LOC / f"vary_{st}_policy.jsonl")
        for arm, _ in arms:
            A = load(RQ / f"rq_{st}_c10g_{arm}.jsonl"); ks = sorted(set(A) & set(ref) & set(pol))
            P, F, R0 = (per1000(X, ks) for X in (pol, A, ref)); kept[st, arm] = 100 * (P - F) / (P - R0)
    y = np.arange(len(arms))[::-1]
    for i, (arm, lab) in enumerate(arms):
        a.plot([kept["fresh", arm], kept["clut", arm]], [y[i] + 0.13, y[i] - 0.13], color=GRID, lw=1.5, zorder=1)
    for st, (lab, c) in SETS.items():
        a.scatter([kept[st, arm] for arm, _ in arms], y + (0.13 if st == "fresh" else -0.13), s=26, color=c, edgecolor="white", linewidth=0.8, zorder=3, label=lab)
    a.axvline(100, color=INK2, lw=0.8, ls=(0, (4, 3))); a.text(98, -0.45, "no loss", fontsize=7.5, color=INK2, va="center", ha="right")
    a.set_yticks(y, [lab for _, lab in arms]); a.set_xlim(0, 112); a.set_ylim(-0.7, len(arms) - 0.2)
    a.set_xlabel("protection kept (%)", fontsize=8.5); a.set_title("(a) Imagination wrong, world right", x=-0.5, ha="left")
    a.legend(loc="upper left", fontsize=8, handletextpad=0.2, borderaxespad=0.2)
    cases = [("fric0.5", "fresh", "slippery, A-E"), ("fric0.5", "clut", "slippery, clutter"), ("mass2", "fresh", "heavy, A-E"), ("mass2", "clut", "heavy, clutter")]
    yb = np.arange(len(cases))[::-1]
    for i, (t, st, lab) in enumerate(cases):
        R = {a_: load(AD / f"ad_{st}_{t}_{a_}.jsonl") for a_ in ("nominal", "posterior", "oracle")}
        ks = sorted(set.intersection(*(set(x) for x in R.values()))); v = {a_: per1000(x, ks) for a_, x in R.items()}
        b.plot([v["oracle"], v["nominal"]], [yb[i]] * 2, color=GRID, lw=5, solid_capstyle="round", zorder=1)
        b.scatter(v["nominal"], yb[i], s=30, color=GREY, zorder=3, label="nominal physics" if i == 0 else None)
        b.scatter(v["oracle"], yb[i], s=30, color=GREEN, zorder=3, label="true physics (oracle)" if i == 0 else None)
        b.scatter(v["posterior"], yb[i], s=34, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4, label="adapter (posterior)" if i == 0 else None)
        g = 100 * (v["nominal"] - v["posterior"]) / (v["nominal"] - v["oracle"])
        b.text(v["nominal"] + 8, yb[i], f"{g:.0f}% of gap", fontsize=7.5, color=INK2, va="center")
    b.set_yticks(yb, [c[2] for c in cases]); b.set_ylim(-0.7, len(cases) - 0.1); b.set_xlim(230, 560)
    b.set_xlabel("failures per 1000 episodes", fontsize=8.5); b.set_title("(b) World wrong, filter not told", x=-0.5, ha="left")
    b.legend(loc="upper center", bbox_to_anchor=(0.30, -0.48), ncol=2, fontsize=7.2, handletextpad=0.1, columnspacing=0.8)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_robust")


def compute():
    plt = style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for st, (lab, c) in SETS.items():
        ref = load(RQ / f"rq_{st}_c10g.jsonl"); pts = {}
        for arm in ("criticonly", "copies2", "copies4", "ref", "copies16", "always"):
            A = ref if arm == "ref" else load(RQ / f"rq_{st}_c10g_{arm}.jsonl"); s = summ(A)
            pts[arm] = (s["rolls_per_ep"], 1000 * s["fail"] / s["n"])
        line = [pts[k] for k in ("copies2", "copies4", "ref", "copies16")]
        ax.plot(*zip(*line), color=c, lw=1.6, marker="o", ms=4.5, mec="white", mew=0.7, label=f"{lab}: 2 / 4 / 8 / 16 copies")
        ax.scatter(*pts["always"], marker="s", s=24, color=c, edgecolor="white", linewidth=0.7, zorder=3)
        ax.scatter(*pts["criticonly"], marker="X", s=36, color=c, edgecolor="white", linewidth=0.7, zorder=3)
        pol = load(LOC / f"vary_{st}_policy.jsonl"); P = 1000 * np.mean([v2(r) for r in pol.values()])
        ax.axhline(P, color=c, lw=0.8, ls=(0, (4, 3)), alpha=0.8)
    ax.text(600, 276, "policy alone", fontsize=7.5, color=INK2, va="bottom", ha="right")
    ax.annotate("critic only\n(no imagination)", xy=(10, 290), xytext=(45, 160), fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.annotate("imagine at every\ncheck (no gate)", xy=(560, 50), xytext=(400, 115), fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("imagined rollouts per episode"); ax.set_ylabel("failures per 1000 episodes"); ax.set_ylim(0, 320); ax.set_xlim(-15, 620)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.79), fontsize=7.2)
    fig.tight_layout()
    save(fig, "fig_compute")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=220)


if __name__ == "__main__":
    w = sys.argv[1]
    if w in ("robust", "all"):
        robust()
    if w in ("compute", "all"):
        compute()
