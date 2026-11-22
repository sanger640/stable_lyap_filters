"""Fig. C for RSS (user 2026-11-22): one episode over time, read from the evaluation logs (no new simulation). Per 0.2 s check: Q of the
policy's move (worst of 8 perceived states) vs the flag bar 0.9 V; when flagged, how many of the 8 imagined copies went wrong (tr_k0; 0 when imagination cleared it) and after the chosen edit (tr_kbest) (near the
separatrix the copies split, past it all 8 go wrong); edits marked. Two panels: the same episode under two critics.
usage: python eval/sep_timeline.py <out.png> <config:seed> <rollouts tag 1> <label 1> <rollouts tag 2> <label 2>"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROLL = Path("results/pnp/vary/state/rollouts")


def series(tag, config, seed):
    for r in map(json.loads, (ROLL / f"{tag}.jsonl").open()):
        if r["config"] == config and r["ep"] == seed:
            rows = []
            for ch in r["log"]:
                for j, c in enumerate(ch["checks"]):
                    rows.append(dict(t=0.8 * ch["chunk"] + 0.2 * j, phase=ch["phase"], **c))
            v2 = r["neighbour_toppled"] or r["neighbour_off_table"] or r["object_off_table"] or r["obj_tilt"] >= 45
            return rows, ("failed: " + ("neighbour toppled" if r["neighbour_toppled"] else "failure") if v2 else ("placed, nothing disturbed" if r["success"] else "safe, not placed"))
    raise KeyError((tag, config, seed))


def main(out, spec, *pairs):
    config, seed = spec.split(":"); seed = int(seed); runs = [(pairs[i], pairs[i + 1]) for i in range(0, len(pairs), 2)]
    fig, axes = plt.subplots(len(runs), 1, figsize=(8, 2.6 * len(runs)), sharex=True)
    for ax, (tag, lab) in zip(np.atleast_1d(axes), runs):
        rows, outc = series(tag, config, seed); t = np.array([r["t"] for r in rows])
        ax.plot(t, [r["v0"] for r in rows], color="#1f77b4", lw=1.8, label="Q of the policy's move")
        ax.plot(t, [r["thr"] for r in rows], color="#555555", lw=1.2, ls="--", label="flag bar 0.9 V")
        ph = [r["phase"] for r in rows]
        for k in range(len(rows)):
            if ph[k] == "lower":
                ax.axvspan(t[k] - 0.1, t[k] + 0.1, color="#f2e6c9", lw=0, zorder=0)
        ax2 = ax.twinx(); fl = [(r["t"], r.get("tr_k0", 8 * int(r["ibe_wrong"]))) for r in rows if "ibe_wrong" in r]
        ed = [(r["t"], r["tr_kbest"]) for r in rows if r.get("edited") and "tr_kbest" in r]
        if fl:
            ax2.bar([a for a, _ in fl], [b for _, b in fl], width=0.12, color="#d62728", alpha=0.55, label="copies wrong, policy's move (of 8)")
        if ed:
            ax2.plot([a for a, _ in ed], [b for _, b in ed], "o", color="#ff7f0e", ms=5, label="copies wrong, after the edit")
        ax2.set_ylim(0, 8.5); ax2.set_ylabel("copies wrong", color="#d62728")
        for r in rows:
            if r.get("edited"):
                ax.plot(r["t"], r["v0"], marker="v", color="#2ca02c", ms=8, ls="none")
        ax.set_ylabel("critic score"); ax.set_title(f"{lab}: {outc}", fontsize=10, loc="left")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2 + [plt.Line2D([], [], marker="v", color="#2ca02c", ls="none")], l1 + l2 + ["move edited"], fontsize=7, loc="lower left")
    np.atleast_1d(axes)[-1].set_xlabel("time (s); shaded = lowering phase")
    fig.suptitle(f"Layout {config}, seed {seed}: the same episode under two critics", fontsize=11); fig.tight_layout(); fig.savefig(out, dpi=150); fig.savefig(str(out).replace(".png", ".pdf"))


if __name__ == "__main__":
    main(*sys.argv[1:])
