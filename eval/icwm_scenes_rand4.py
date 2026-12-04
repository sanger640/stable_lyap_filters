"""In-context world model v4 data: several hidden draws per layout (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v3 'several draws
per layout'; user 2026-12-03 "yes go ahead with the multiple draws recording"). v3 recorded each layout under ONE hidden draw (COM offset,
mass, friction per object), so recognising the layout was as good as knowing its physics and the context path memorised scenes
(no-op fix result). Here each of the first 100 box / cylinder layouts (g000-g099) appears under 4 draws: d0 = v3's draw (its recording
is reused, copied as <layout>_d0.npz), d1-d3 = new draws from the same distribution (icwm_scenes_rand draw v2), same episode seeds
(v1's recorder, so two draws of a layout differ only in the hidden physics). The layout no longer predicts the physics; only context can.
Scene name <layout>_d<k> is registered as an alias of <layout>.
-> results/program_b/wm_gso/icwm4/scenes/<layout>_d<k>.npz   (draw, static_nom as icwm_scenes_rand)
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/icwm_scenes_rand4.py record 20 <procs>   (ICWM3_OUT: smoke elsewhere; ICWM4_ONLY comma list)"""
import os
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("ICWM3_OUT", str(ROOT / "results/program_b/wm_gso/icwm4"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import icwm_scenes_rand as R  # noqa: E402

IS, P = R.IS, R.P
V3SC = ROOT / "results/program_b/wm_gso/icwm3/scenes"
LAYOUTS, NDRAW = [f"g{i:03d}" for i in range(100)], 4
_draw0 = R.draw


def base(config):
    return config.split("_d")[0]


def draw(config):
    """d0 (or a plain layout name) = v3's draw; d1.. = independent draws of the same distribution"""
    b = base(config); k = int(config.split("_d")[1]) if "_d" in config else 0
    if k == 0:
        return _draw0(b)
    r = np.random.default_rng([20261203, 3, zlib.crc32(b.encode()), k]); n = R.NOBJ
    return np.c_[np.exp(r.uniform(R.LO, R.HI, (n, 2))), r.uniform(0, R.SIDE, n), r.uniform(0, 2 * np.pi, n), r.uniform(-0.3, 0.3, n)]


R.draw = draw
ALL = [f"{g}_d{k}" for g in LAYOUTS for k in range(NDRAW)]
for c in ALL:                                                             # aliases share the layout's config
    P.CFG[c] = P.CFG[base(c)]
    if c not in P.ALL_CONFIGS:
        P.ALL_CONFIGS = P.ALL_CONFIGS + [c]
_index0 = P._Layouts.index
P._Layouts.index = lambda self, c, *a: _index0(self, base(c) if isinstance(c, str) else c, *a)   # every random stream keyed on the
                                                         # layout index (gaps, policy noise, start jitter) = the base layout's
only = os.environ.get("ICWM4_ONLY")
IS.NAMES = only.split(",") if only else ALL


def reuse_d0():
    """copy v3's recordings as the d0 scenes (same draw: checked)"""
    IS.SC.mkdir(parents=True, exist_ok=True); n = 0
    for g in LAYOUTS:
        src, dst = V3SC / f"{g}.npz", IS.SC / f"{g}_d0.npz"
        if src.exists() and not dst.exists() and (not only or f"{g}_d0" in IS.NAMES):
            d = np.load(src); dd = np.zeros((len(d["static"]), 5), np.float32); dr = draw(f"{g}_d0"); ex = d["static"][:, 12] > 0.5
            assert np.allclose(d["draw"][ex, :2], dr[ex, :2], atol=1e-5), g
            shutil.copy(src, dst); n += 1
    print("reused d0 scenes", n, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        reuse_d0(); IS.record(int(a[1]), int(a[2]))
