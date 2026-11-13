"""PNP5 stage 1 amendment 10: ground-truth ceiling arm. Identical to the count-based chunk filter (pnp_chunk.py, amendment 6)
except for the label: per (state, move), c = how many of the 16 noisy copies END IN A REGISTERED SIDE-EFFECT FAILURE (neighbour
toppled / off the table, object off the table) after the chunk + 30-command hold. Same states, shifts and noise draws, same
network, target tanh(1.5 - c), same check and edit. States that have already failed get c = 0 (nothing new to cause).
usage: python3 eval/pnp_chunk_gt.py <labels | margin | mgate | editgate | run tag seed0 n [workers] | compare p f name>"""
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

# set at import time so spawned workers (which re-import this file as their main module) use the same files
C1.LAB = W.V1 / "labels_chunk_gt"
C1.MARGIN = W.V1 / "lsf" / "margin_chunk_gt.pt"
C1.unintended = lambda c: c[:, 0]
W.RES = W.RES / "gt"; W.RES.mkdir(parents=True, exist_ok=True)


def label_job(key):
    out = C1.label_file(key)
    if out.exists():
        return "exists"
    import lookahead_check as la
    import uncertainty_monitor_dev as um
    e, config, k = key
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([C1.SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32); snippets = np.load(um.BENCH)["snippets"]
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-C1.SHIFT, C1.SHIFT, (C1.K_SHIFT, 3))]).astype(np.float32)      # the same shifts as amendment 6
    c = np.zeros((len(d), 1), int); fail0 = bool(S["fail0"][i])
    for _ in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE          # the same draws as amendment 6
        if fail0:
            continue
        for j, x in enumerate(d):
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(seed)); ch = C1.shifted(plan[1:9], x)
            for t in range(8):
                a = ch[t].copy(); a[:3] -= nz[t]; sim.execute(a)
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            c[j, 0] += P.failure(sim)[0]
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=d, c=c, g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=fail0); tmp.replace(out)
    return "ok"


def labels():
    import time
    C1.LAB.mkdir(parents=True, exist_ok=True); t0 = time.time(); keys = sorted(k for k, v in W.load_selection().items() if v == "train")
    W.pool_map(label_job, keys, W.CPU_WORKERS, 250, "gt labels"); W.log("gt labels", len(keys), "wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    a = sys.argv[2:]
    {"labels": labels, "margin": C1.margin, "mgate": C1.mgate, "editgate": C1.editgate,
     "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
