"""Split idea (a), randomised physics across the copies (user 2026-11-22: "start with b first then a"). Wraps eval/pnp_rss.py (neither it nor
pnp_ibe is edited). Each imagined copy k gets its own physics draw, so a split among the 8 copies also reflects uncertainty about the
physical parameters, not only execution and perception noise:
  friction  x f, f log-uniform in [1/RSS_RAND_FRIC, RSS_RAND_FRIC]   (sliding friction of every geom)
  mass      x m, m log-uniform in [1/RSS_RAND_MASS, RSS_RAND_MASS]   (mass and inertia of the picked object and the neighbours)
  height    x h, h uniform in [1 - RSS_RAND_HEIGHT, 1 + RSS_RAND_HEIGHT]  (picked object and neighbours; footprint unchanged, bottoms stay put)
Defaults 2 / 2 / 0.2 cover the single wrong values tested in rss_batch (x0.5, x2, x0.8, x1.2).
The draws multiply the imagination's own (possibly wrong) nominal values, so RSS_IMAG_FRIC=0.5 + randomisation = a wrong belief with
spread around it. Draw for copy k = a fixed function of (check key, k): every candidate the trust region compares at one check sees the
same 8 worlds (common random numbers, as the execution noise already does). The real world is never changed.
usage: <the usual pnp_ibe env> + RSS_RAND=1 [RSS_RAND_FRIC=2 RSS_RAND_MASS=2 RSS_RAND_HEIGHT=0.2] [RSS_*] python eval/pnp_randphys.py run <tag> <seed0> <n> [procs]"""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_rss as R  # noqa: E402

I, P, J = R.I, R.P, R.J
ON = "RSS_RAND" in os.environ
RF, RM, RH = (float(os.environ.get(k, d)) for k, d in (("RSS_RAND_FRIC", 2), ("RSS_RAND_MASS", 2), ("RSS_RAND_HEIGHT", 0.2)))


def _prep(s):
    """remember the scratch simulator's true parameters (before any static mismatch), then apply the static mismatch as pnp_rss does"""
    if not hasattr(s, "_rp_base"):
        m = s.model; hg = {}
        for b in s.bodies:
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                ax = 2 if m.geom_type[g] == s.mj.mjtGeom.mjGEOM_BOX else 1 if m.geom_type[g] == s.mj.mjtGeom.mjGEOM_CYLINDER else None
                if ax is not None:
                    hg[g] = (b, ax)
        s._rp_base = dict(fric=m.geom_friction[:, 0].copy(), mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), size=m.geom_size.copy(), hg=hg)
        s._rp_key, s._rp_i = None, 0
    return R._perturb_model(s) if R.MISMATCH else s


def _draw(s):
    """set copy physics = true x static mismatch x this copy's draw; returns the height offset per body"""
    m, B = s.model, s._rp_base; k = s._rp_fixed if getattr(s, "_rp_fixed", None) is not None else max(s._rp_i, 0)
    rng = np.random.default_rng(list(s._rp_key) + [555, k])
    f = np.exp(rng.uniform(-np.log(RF), np.log(RF))); ms = np.exp(rng.uniform(-np.log(RM), np.log(RM))); h = rng.uniform(1 - RH, 1 + RH)
    m.geom_friction[:, 0] = B["fric"] * R.FRIC * f
    for b in s.bodies:
        m.body_mass[b] = B["mass"][b] * R.MASS * ms; m.body_inertia[b] = B["inertia"][b] * R.MASS * ms
    dh = {}
    for g, (b, ax) in B["hg"].items():
        h0 = float(B["size"][g, ax]); m.geom_size[g, ax] = h0 * R.HEIGHT * h; sz = m.geom_size[g]
        m.geom_rbound[g] = float(np.linalg.norm(sz)) if ax == 2 else float(np.hypot(sz[0], sz[1]))
        m.geom_aabb[g, 3:] = sz if ax == 2 else (sz[0], sz[0], sz[1])
        dh[b] = max(dh.get(b, h0 * (R.HEIGHT * h - 1)), h0 * (R.HEIGHT * h - 1), key=abs)
    s._rp_last = (round(float(f), 3), round(float(ms), 3), round(float(h), 3))
    return dh


_restore_rss = P.restore


def _restore(sim, snap):
    if not (ON and getattr(sim, "_rp_key", None) is not None):
        return _restore_rss(sim, snap)
    dh = _draw(sim); sim._rp_i += 1
    sim._rss_dh = dh                                     # pnp_rss applies these offsets itself when its own height / position mismatch is on
    _restore_rss(sim, snap)
    if not (getattr(sim, "_rss_imag", False) and (R.HEIGHT != 1 or R.POS > 0)):
        d = sim.data
        for b, x in dh.items():
            a = P.adr(sim, b); Rm = d.xmat[b].reshape(3, 3); d.qpos[a + 2] += x * abs(Rm[2, 2])
        sim.mj.mj_forward(sim.model, d)


P.restore = _restore


class FilterRand(R.FilterDev):
    def _scratch(self, config):
        return _prep(I.FilterIBE._scratch(self, config))

    def _seed_rng(self):
        super()._seed_rng()
        key = tuple(int(x) for x in self.cur_key)
        s = self._scratch(self.cur_sim.config)         # imagine(): one scratch simulator, restored once for the start check, then once per copy
        s._rp_key, s._rp_i, s._rp_fixed = key, -1, None
        for k, q in enumerate(self.__dict__.get("_cl_sims", {}).get(self.cur_sim.config, [])):
            q._rp_key, q._rp_fixed = key, k              # imagine_cl(): copy k always lives in simulator k

    def imagine_cl(self, a):
        pool = self.__dict__.setdefault("_cl_sims", {}); cfg = self.cur_sim.config
        if cfg not in pool or len(pool[cfg]) < I.COPIES:
            ss = []
            for _ in range(I.COPIES):
                q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); ss.append(_prep(q))
            pool[cfg] = ss
        return super().imagine_cl(a)


if ON:
    J.Filter = FilterRand

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)}[sys.argv[1]]()
