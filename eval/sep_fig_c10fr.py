"""Fig. A error maps for split idea (c) (pnp_protocol state_filter_v2.frac_label_c): the fraction-of-copies label critic (_C10fr) next to
the same recipe with the any-copy label (_C10g) and the held-out headline (_C100g's 100k checkpoint). Inputs: eval/sep_phase.py critic grids.
usage: python eval/sep_fig_c10fr.py  -> results/pnp/sep_phase/sep_c10fr.{png,pdf}, sep_c10fr_metrics.json"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sep_fig as F  # noqa: E402
import sep_phase as SP  # noqa: E402

ARMS = [("_C10g", "(a) C10g: label -1 if any copy fails"), ("_C10fr", "(b) C10fr: label from the share of copies that fail"),
        ("_C100g_u100000", "(c) Held-out headline: 100 layouts, 100k")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F.style(plt); T, share, maj, back = F.load(); out = {}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.6), sharey=True)
    for i, (suf, name) in enumerate(ARMS):
        out[suf] = F.panel_err(ax[i], plt, T, maj, back, suf, name, show_y=(i == 0))
    fig.suptitle("Split idea (c): does a graded label move the critic's boundary toward the separatrix?", fontsize=12.5, color=F.INK, x=0.06, ha="left", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.25, wspace=0.07); F.legend(fig, 0.0)
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_c10fr.{ext}", dpi=170)
    (SP.OUT / "sep_c10fr_metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
