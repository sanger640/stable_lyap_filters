"""Does the labels' error model reproduce the stored fork truth? Per gate decision: share of copies of the driver's own move
(move 0, chunk + 30-command hold, no undo: warp_label.py --plain -> plain_fail = pnp_task.failure) against the truth share
bad / 32 of pnp_wm.decisions("gate"). Spearman correlation within the lowering phase (phase == "lower", fail0 False), pooled
and per layout, and the mean failing shares. (dp_venv: needs scipy.)
  python -B eval/warp_label/gate_truth_check.py <name>=<label dir> [<name>=<label dir> ...] [--json out.json]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import pnp_chunk as C  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402


def main():
    from scipy.stats import spearmanr
    D = W.decisions("gate"); truth = D["bad"] / W.COPIES; n = len(truth); out = {}
    low = (D["phase"] == "lower") & ~D["fail0"].astype(bool)
    dirs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a and not a.startswith("--")]
    share = {}
    for name, d in dirs:
        s = np.full(n, np.nan)
        for r in range(n):
            f = Path(d) / C.label_file((int(D["ep"][r]), P.CONFIGS[int(D["config"][r])], int(D["k"][r]))).name
            if f.exists():
                with np.load(f) as L:
                    s[r] = L["plain_fail"].mean()
        share[name] = s
    print(f"gate decisions {n}; lowering phase with fail0 False: {int(low.sum())}  (per layout {[int((low & (D['config'] == c)).sum()) for c in range(5)]})")
    print(f"{'':10s} {'n':>5s} {'mean truth':>10s} " + " ".join(f"{'mean ' + nm:>14s} {'rho ' + nm:>12s}" for nm, _ in dirs) + "   (rho = Spearman with the truth share)")
    for g, m in [("pooled", low)] + [(P.CONFIGS[c], low & (D["config"] == c)) for c in range(5)] + [("all phases", ~D["fail0"].astype(bool))]:
        row = dict(n=int(m.sum()), mean_truth=float(truth[m].mean())); cells = []
        for nm, _ in dirs:
            ok = m & ~np.isnan(share[nm]); rho = float(spearmanr(share[nm][ok], truth[ok]).correlation) if ok.sum() > 2 else float("nan")
            row[nm] = dict(n=int(ok.sum()), mean=float(share[nm][ok].mean()), spearman=rho, mean_abs_diff=float(np.abs(share[nm][ok] - truth[ok]).mean()))
            cells.append(f"{row[nm]['mean']:14.3f} {rho:12.3f}")
        out[g] = row; print(f"{g:10s} {row['n']:5d} {row['mean_truth']:10.3f} " + " ".join(cells))
    if len(dirs) > 1:
        a, b = dirs[0][0], dirs[1][0]; ok = low & ~np.isnan(share[a]) & ~np.isnan(share[b])
        print(f"Spearman {a} vs {b} within lowering: {spearmanr(share[a][ok], share[b][ok]).correlation:.3f}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
