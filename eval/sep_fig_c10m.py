"""Fig. A error maps for the states-that-matter critic (pnp_protocol state_filter_v2.states_that_matter; side comparison, not RSS):
_C10m (half the start states are pre-failure states from the failing copies of eval/wm_stm.py) next to _C10g (play starts only) and
_C10s0 (first state of each play episode only). Inputs: eval/sep_phase.py critic grids.
usage: python eval/sep_fig_c10m.py  -> results/pnp/sep_phase/sep_c10m.{png,pdf}, sep_c10m_metrics.json"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sep_fig as F  # noqa: E402
import sep_phase as SP  # noqa: E402

ARMS = [("_C10g", "(a) C10g: play start states"), ("_C10m", "(b) C10m: half play, half about-to-fail states")]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F.style(plt); T, share, maj, back = F.load(); out = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for i, (suf, name) in enumerate(ARMS):
        out[suf] = F.panel_err(ax[i], plt, T, maj, back, suf, name, show_y=(i == 0))
    fig.suptitle("States that matter: does training on about-to-fail states teach the critic the fall-back boundary?", fontsize=12, color=F.INK, x=0.06, ha="left", y=0.985)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.80, bottom=0.25, wspace=0.07); F.legend(fig, 0.0)
    for ext in ("png", "pdf"):
        fig.savefig(SP.OUT / f"sep_c10m.{ext}", dpi=170)
    (SP.OUT / "sep_c10m_metrics.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
