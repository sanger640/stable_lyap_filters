"""Key lists shared by the mujoco_warp labeller and its validation (numpy only; works in dp_venv and in the probe env)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]


def train_keys():
    import pnp_wm as W
    return sorted(k for k, v in W.load_selection().items() if v == "train")


def subset(n_per_layout, keys=None):
    """a fixed random subset: the first n_per_layout keys of a fixed permutation per layout (nested: subset(20) is inside subset(200))"""
    import pnp_task as P
    keys = train_keys() if keys is None else keys; out = []
    for ci, c in enumerate(P.CONFIGS):
        ks = [k for k in keys if k[1] == c]
        out += [ks[i] for i in np.random.default_rng([20261113, ci]).permutation(len(ks))[:n_per_layout]]
    return sorted(out)


def parse(spec):
    """'all' | 'sub:<n per layout>' | a file with one 'episode:layout:chunk' per line"""
    if spec == "all":
        return train_keys()
    if spec.startswith("sub:"):
        return subset(int(spec[4:]))
    return [(int(a), b, int(c)) for a, b, c in (line.split(":") for line in Path(spec).read_text().split())]
