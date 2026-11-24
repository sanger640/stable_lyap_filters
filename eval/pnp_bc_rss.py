"""The learned BC policy through eval/pnp_rss.py (cluster CPU path, RSS_* switches), for the BC + headline-critic runs (user 2026-11-23:
"run unseen learned policy with c10g"). Importing pnp_bc with PNP_BC set swaps the task policy for BCPolicy; pnp_rss then applies its patches.
Both imports are at module level, so every spawn worker (which re-imports this file as __mp_main__) gets them.
usage: PNP_BC=results/pnp/bc/bc_v1.pt <the usual pnp_rss env> python eval/pnp_bc_rss.py run <tag> <seed0> <n> [procs]"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_bc  # noqa: E402,F401
import pnp_rss as R  # noqa: E402

if __name__ == "__main__":
    a = sys.argv[1:]
    R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
