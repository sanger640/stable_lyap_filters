"""Data-scaling curve for the in-context world model v1 recipe (pnp_protocol state_filter_v2.wm_gso.in_context_wm 'data scaling curve';
user 2026-12-03 "yes queue the scaling curve and do the shape check"). Exactly wm_icwm.train (v3 start, sampling, loss, AdamW 3e-4 cosine,
279,932 steps, checkpoints every 69,983) on a subset of v1's 1,000 generated scenes: the first n/2 box / cylinder (g) and the first n/2
scanned-object (m) layouts, linked into results/program_b/wm_gso/icwm_scale/s<n>/scenes. Read: context-zeroed (wm_icwm_bake nocontext)
offline fit on the 9 site layouts next to v1 (n = 1000) at the same steps.
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm_scale.py <n> <out.pt> 279932 69983"""
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm as IC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    d = ROOT / f"results/program_b/wm_gso/icwm_scale/s{n}/scenes"; d.mkdir(parents=True, exist_ok=True)
    for t in ("g", "m"):
        for i in range(n // 2):
            f = IC.SC / f"{t}{i:03d}.npz"; ln = d / f.name
            if not ln.exists():
                ln.symlink_to(f)
    assert len(list(d.glob("*.npz"))) == n, len(list(d.glob("*.npz")))
    IC.SC = d
    IC.train(out, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
