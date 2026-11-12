"""PNP5 stage 1 amendment 5 (results/pnp/pnp_protocol.json): the chunk-level filter. The unit everywhere is the policy's
8-command chunk (1.6 s), the move on which the simulator undo-test label was checked (amendment 3).

  labels     per world-model train state: the expert's chunk + K_SHIFT shifted copies of it (one xyz offset for all 8 commands,
             uniform in +-1.5 cm) -> 16 copies each (perception draw + execution snippet, the same draws for every action and
             for the hold branch): do the chunk, reverse it, 30-command hold, vs hold; r = max over objects of min(c, 16 - c),
             c = copies in which the object ends > TOL away. CPU pool -> labels_chunk/ep*_s*.npz. Hold row: r = 0 by construction.
  margin     m(z, g, A): Trunk on the camera latent + hand target / gripper + the chunk (xyz relative to the target, gripper
             commands); target tanh(1.5 - r) (positive when at most 1 copy disagrees) -> lsf/margin_chunk.pt
  mgate      M1 on the gate decisions (expert's chunk; the undo label of amendment 3 as reference)
  editgate   M2: the filter's edit (one xyz shift of the chunk, |.| <= 1 cm per axis, gradient ascent on m) on the gate
             decisions the margin flags; original vs edited chunk in the SIMULATOR, 16 copies, share ending in a failure
  run        closed loop, one check per chunk: m > 0 -> the policy's chunk; else the edited chunk (best edit found; no
             safety actor, no fallback). PNP_ARM = policy | chunk
usage: python3 eval/pnp_chunk.py <step> [args]"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

LAB = W.V1 / "labels_chunk"
MARGIN = W.V1 / "lsf" / "margin_chunk.pt"
K_SHIFT, SHIFT, EDIT_MAX, SEED = 3, 0.015, 0.01, 20261950
A_SCALE = 0.04


def shifted(chunk, d):
    c = chunk.copy(); c[:, :3] += d; return c


def do_undo(sim, start, chunk, nz):
    """from the current (already perturbed) simulator state: the chunk with execution error, back in reverse, hold -> poses"""
    for j in range(len(chunk)):
        a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
    for t, g in zip(list(chunk[-2::-1, :3]) + [start[:3]], list(chunk[-2::-1, 3]) + [start[3]]):
        sim.execute(np.r_[t, g].astype(np.float32))
    for _ in range(P.HOLD):
        sim.execute(P.hold_action(sim))
    return P.poses(sim)


def undo_counts(sim, restore, start, chunks, rng, snippets):
    """chunks (K, 8, 4) from one state -> c (K, objects): copies (of U.N) in which each object ends > U.TOL from the hold branch"""
    import lookahead_check as la
    c = np.zeros((len(chunks), len(sim.bodies)), int)
    for _ in range(U.N):
        seed = int(rng.integers(2 ** 31)); nz = la.noise_for(snippets, int(rng.integers(64))) * W.NOISE
        restore(); W.perception_shift(sim, np.random.default_rng(seed))
        for _ in range(2 * len(chunks[0]) + P.HOLD):
            sim.execute(P.hold_action(sim))
        ph = P.poses(sim)
        for k, ch in enumerate(chunks):
            restore(); W.perception_shift(sim, np.random.default_rng(seed))
            c[k] += U.obj_dist(do_undo(sim, start, ch, nz), ph) > U.TOL
    return c


def frag(c):
    """c (..., objects) -> r (...,) = max over objects of min(c, N - c)"""
    return np.minimum(c, U.N - c).max(-1)


# ------------------------------------------------------------------------------------------------ labels (CPU)
def label_file(key):
    e, c, k = key
    return LAB / f"ep{e}_{c}_s{k}.npz"


def label_job(key):
    out = label_file(key)
    if out.exists():
        return "exists"
    import uncertainty_monitor_dev as um
    e, config, k = key
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == k)[0])
    rng = np.random.default_rng([SEED, P.CONFIGS.index(config), e, k]); plan = S["plan16"][i].astype(np.float32)
    d = np.vstack([np.zeros((1, 3)), rng.uniform(-SHIFT, SHIFT, (K_SHIFT, 3))]).astype(np.float32)
    c = undo_counts(sim, lambda: W.restore_rec(sim, S, i), plan[0], [shifted(plan[1:9], x) for x in d], rng, np.load(um.BENCH)["snippets"])
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=d, c=c, g=plan[0], chunk=plan[1:9], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]))
    tmp.replace(out)
    return "ok"


def labels(n=None):
    LAB.mkdir(parents=True, exist_ok=True); t0 = time.time()
    keys = sorted(k for k, v in W.load_selection().items() if v == "train")[:n]
    W.pool_map(label_job, keys, W.CPU_WORKERS, 250, "chunk labels"); W.log("chunk labels", len(keys), "wall_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    step = sys.argv[1]
    {"labels": lambda: labels(int(sys.argv[2]) if len(sys.argv) > 2 else None)}[step]()
