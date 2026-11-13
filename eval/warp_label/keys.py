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


def stratified(n_per_cell, label_dir=None):
    """a fixed sample of train keys: up to n_per_cell per (layout, phase), phases read from the CPU chunk labels"""
    import pnp_task as P
    import pnp_wm as W
    label_dir = Path(label_dir) if label_dir else W.V1 / "labels_chunk"; cells = {}
    for e, c, k in train_keys():
        f = label_dir / f"ep{e}_{c}_s{k}.npz"
        if f.exists():
            with np.load(f) as L:
                cells.setdefault((c, str(L["phase"])), []).append((e, c, k))
    out = []
    for (c, ph), ks in sorted(cells.items()):
        out += [ks[i] for i in np.random.default_rng([20261113, 2, P.CONFIGS.index(c), len(ph), ord(ph[0]), ord(ph[-1])]).permutation(len(ks))[:n_per_cell]]
    return sorted(out)


if __name__ == "__main__":                         # python keys.py stratified <n> <out file>
    if sys.argv[1] == "stratified":
        Path(sys.argv[3]).write_text("\n".join("%d:%s:%d" % k for k in stratified(int(sys.argv[2]))) + "\n")
