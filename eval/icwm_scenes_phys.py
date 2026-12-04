"""In-context world model v2, Stage B data (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v2 'stage B draft v2 (after stage A)';
user 2026-12-02 23:4x: "yes approve stage B, add context dropout, record after v1"). The v1 training scenes (same layouts, same episode seeds,
same recorder wm_site.job via icwm_scenes._job, neither edited), but the RECORDED world has per-scene, per-object physics:
  friction x f (all geoms of the object), mass and inertia x m, f and m log-uniform in [0.5, 2] (pnp_randphys ranges)
  draw = a fixed function of the layout name (same for all 20 episodes and their near-miss bundles of a scene)
The recorder's static descriptors therefore hold the TRUE values; each scene file also gets
  draw (NOBJ, 2) = (f, m) per object slot (1 for padding) and static_nom = the descriptors with mass / friction divided back to nominal.
Gyration and centre of mass do not change under a mass scale, so only mass (column 9) and friction (column 11) differ.
-> results/program_b/wm_gso/icwm2b/scenes/<layout>.npz
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/icwm_scenes_phys.py record <episodes per scene> <procs>   (ICWM2B_OUT: smoke elsewhere; ICWM2B_ONLY: comma list)"""
import os
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "results/program_b/wm_gso/icwm"
OUTB = Path(os.environ.get("ICWM2B_OUT", ROOT / "results/program_b/wm_gso/icwm2b"))
OUTB.mkdir(parents=True, exist_ok=True)
for fn in ("layouts_icwm.json", "trainobj_objects.json"):                 # same layouts and objects as v1
    if not (OUTB / fn).exists():
        shutil.copy(V1 / fn, OUTB / fn)
os.environ["ICWM_OUT"] = str(OUTB)                                          # icwm_scenes reads its layouts / writes scenes here
sys.path.insert(0, str(Path(__file__).resolve().parent))
import icwm_scenes as IS  # noqa: E402
import pnp_task as P  # noqa: E402

NOBJ = int(os.environ.get("PNP_NOBJ", 8))
LO, HI = np.log(0.5), np.log(2.0)


def draw(config):
    """(NOBJ, 2) friction and mass factors for a layout; slot order = sim.bodies = static2's rows"""
    r = np.random.default_rng([20261203, zlib.crc32(config.encode())])
    return np.exp(r.uniform(LO, HI, (NOBJ, 2))).astype(np.float64)


def apply(sim, config):
    m = sim.model; dr = draw(config)
    for n, b in enumerate(sim.bodies[:NOBJ]):
        f, k = dr[n]
        g0, ng = m.body_geomadr[b], m.body_geomnum[b]
        m.geom_friction[g0:g0 + ng, 0] *= f
        m.body_mass[b] *= k; m.body_inertia[b] *= k
    sim._phys_draw = dr
    return sim


_Orig = P.PnpSim
_job0 = IS._job


class PnpSimPhys:
    def __new__(cls, config="A", clear=None):
        return apply(_Orig(config, clear), config)


def _job_phys(args):
    P.PnpSim = PnpSimPhys                                                   # only the recorded world (wm_site.job builds one sim per episode)
    try:
        return _job0(args)
    finally:
        P.PnpSim = _Orig


_save0 = IS._save


def _save_phys(config, got):
    s = _save0(config, got)
    f = IS.SC / f"{config}.npz"
    if f.exists():
        d = dict(np.load(f)); dr = draw(config); st = d["static"].astype(np.float32); nom = st.copy()
        ex = st[:, 12] > 0.5
        nom[ex, 11] = st[ex, 11] / dr[ex, 0]; nom[ex, 9] = st[ex, 9] / dr[ex, 1]
        dd = np.ones((len(st), 2), np.float32); dd[ex] = dr[ex]
        d.update(draw=dd, static_nom=nom)
        tmp = IS.SC / f"{config}.tmp.npz"; np.savez(tmp, **d); tmp.replace(f)
        s["draw_f"] = [round(float(v), 3) for v in dd[ex, 0]]; s["draw_m"] = [round(float(v), 3) for v in dd[ex, 1]]
    return s


IS._job, IS._save = _job_phys, _save_phys
if os.environ.get("ICWM2B_ONLY"):
    IS.NAMES = [n for n in IS.NAMES if n in os.environ["ICWM2B_ONLY"].split(",")]

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        IS.record(int(a[1]), int(a[2]))
