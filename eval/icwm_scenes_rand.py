"""In-context world model v3 data (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v3; user 2026-12-03 "yes go ahead with all three,
btw why are we deciding what to infer ... the model should figure it out itself"). Like icwm_scenes_phys (Stage B) but several hidden
properties vary at once and the model is told none of them; it must work out from context which ones matter in a scene:
  per object (fixed function of the layout name, same for all 20 episodes and their near-miss bundles):
    centre of mass offset: up/down U(-0.3, 0.3) x half-height, sideways U(0, 0.3) x the smaller half-width in a random direction
        (diagnostic 2: a random per-object COM offset flips the copies' verdict on ~25% of near-object decisions, floor 4%)
    mass (and inertia) x logU[0.5, 2]
    friction (all its geoms) x logU[0.5, 2], with the object's geoms given contact priority 1, so its OWN friction acts against the
        table and the fingers (MuJoCo otherwise uses the larger of the two, and every geom has 1.0: lowering only the object did nothing)
  MuJoCo ignores body_ipos for bodies flagged body_sameframe (primitive objects), so those flags are cleared for the shifted bodies.
Scenes: the first 100 box/cylinder (g000-g099) and 100 scanned-object (m000-m099) layouts of v1, v1's episode seeds and recorder
(wm_site.job via icwm_scenes._job, neither edited). Each scene file adds draw (NOBJ, 5) = (f, m, dx, dy, dz) and static_nom = the
descriptors with COM / mass / friction set back to nominal (the model's input); 'static' keeps the TRUE values.
-> results/program_b/wm_gso/icwm3/scenes/<layout>.npz
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/icwm_scenes_rand.py record <episodes per scene> <procs>   (ICWM3_OUT: smoke elsewhere; ICWM3_ONLY)"""
import os
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "results/program_b/wm_gso/icwm"
OUTB = Path(os.environ.get("ICWM3_OUT", ROOT / "results/program_b/wm_gso/icwm3"))
OUTB.mkdir(parents=True, exist_ok=True)
for fn in ("layouts_icwm.json", "trainobj_objects.json"):
    if not (OUTB / fn).exists():
        shutil.copy(V1 / fn, OUTB / fn)
os.environ["ICWM_OUT"] = str(OUTB)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import icwm_scenes as IS  # noqa: E402
import pnp_task as P  # noqa: E402

NOBJ = int(os.environ.get("PNP_NOBJ", 8))
LO, HI = np.log(0.7), np.log(1.4)               # draw v2 (2026-12-03 14:2x): x0.5-2 made grasps fail (success 323 vs 678 / 740)
SIDE = 0.15                                           # draw v2: sideways 0-30% made scanned objects drift / tilt on their own
SUBSET = [f"g{i:03d}" for i in range(200)]     # draw v2: box / cylinder layouts only (a COM offset makes scanned meshes creep ~3 mm/s untouched: sim artifact)


def draw(config):
    """(NOBJ, 6) per object slot: friction factor, mass factor, side fraction, side angle, up fraction (raw, scaled by size at apply)"""
    r = np.random.default_rng([20261203, 3, zlib.crc32(config.encode())])
    return np.c_[np.exp(r.uniform(LO, HI, (NOBJ, 2))), r.uniform(0, SIDE, NOBJ), r.uniform(0, 2 * np.pi, NOBJ), r.uniform(-0.3, 0.3, NOBJ)]


def apply(sim, config):
    import wm_gso as G
    m = sim.model; dr = draw(config); st = G.static2(sim); off = np.zeros((NOBJ, 3))
    for n, b in enumerate(sim.bodies[:NOBJ]):
        f, k, sf, ang, up = dr[n]; he = st[n, 0:3]
        g0, ng = m.body_geomadr[b], m.body_geomnum[b]
        m.geom_friction[g0:g0 + ng, 0] *= f; m.geom_priority[g0:g0 + ng] = 1
        m.body_mass[b] *= k; m.body_inertia[b] *= k
        off[n] = [sf * min(he[0], he[1]) * np.cos(ang), sf * min(he[0], he[1]) * np.sin(ang), up * he[2]]
        m.body_ipos[b] += off[n]
        m.body_sameframe[b] = 0; m.body_simple[b] = 0; m.dof_simplenum[m.body_dofadr[b]:m.body_dofadr[b] + m.body_dofnum[b]] = 0
    sim._rand_draw = np.c_[dr[:, :2], off]
    return sim


_Orig = P.PnpSim
_job0 = IS._job


class PnpSimRand:
    def __new__(cls, config="A", clear=None):
        return apply(_Orig(config, clear), config)


def _job_rand(args):
    P.PnpSim = PnpSimRand
    try:
        return _job0(args)
    finally:
        P.PnpSim = _Orig


_save0 = IS._save


def _save_rand(config, got):
    s = _save0(config, got)
    f = IS.SC / f"{config}.npz"
    if f.exists():
        d = dict(np.load(f)); st = d["static"].astype(np.float32); nom = st.copy(); ex = st[:, 12] > 0.5
        dr = draw(config); he = st[:, 0:3]
        off = np.c_[dr[:, 2] * np.minimum(he[:, 0], he[:, 1]) * np.cos(dr[:, 3]), dr[:, 2] * np.minimum(he[:, 0], he[:, 1]) * np.sin(dr[:, 3]),
                    dr[:, 4] * he[:, 2]]
        nom[ex, 6:9] = st[ex, 6:9] - off[ex]; nom[ex, 9] = st[ex, 9] / dr[ex, 1]; nom[ex, 11] = st[ex, 11] / dr[ex, 0]
        dd = np.zeros((len(st), 5), np.float32); dd[:, :2] = 1; dd[ex] = np.c_[dr[ex, :2], off[ex]]
        d.update(draw=dd, static_nom=nom)
        tmp = IS.SC / f"{config}.tmp.npz"; np.savez(tmp, **d); tmp.replace(f)
        s["draw"] = np.round(dd[ex], 4).tolist()
    return s


IS._job, IS._save = _job_rand, _save_rand
IS.NAMES = [n for n in IS.NAMES if n in (os.environ["ICWM3_ONLY"].split(",") if os.environ.get("ICWM3_ONLY") else SUBSET)]

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        IS.record(int(a[1]), int(a[2]))
