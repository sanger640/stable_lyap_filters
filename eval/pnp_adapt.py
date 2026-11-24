"""Adapter in the loop (user 2026-11-24: "yes set it up after the rorqual batch"; pnp_protocol state_filter_v2 adapter_loop).
The REAL world is off-nominal; the filter is not told. Wraps pnp_randphys -> pnp_rss -> pnp_ibe (none of them edited).
  ADAPT_TRUE_FRIC=f, ADAPT_TRUE_MASS=m   the real simulator (W.cpu_sim): sliding friction of every geom x f; mass + inertia of the picked
                                         object and the neighbours x m (as adapter_obs.perturb)
  ADAPT_MODE                             what the imagination uses
     (unset)     nominal physics, or whatever RSS_IMAG_* says (RSS_IMAG_FRIC / MASS = the truth gives the oracle arm)
     point       every copy uses the adapter's best candidate (ties -> nominal)
     posterior   copy k draws its candidate from the adapter's posterior (common random numbers per check and copy, as pnp_randphys)
Adapter (as eval/adapter_obs.py, online): candidates friction x {0.5, 1, 2} x mass x {0.5, 1, 2}; at every 0.2 s check, each completed 0.5 s
window of the real episode (5 executed commands) is replayed from its start state in one scratch simulator per candidate; evidence = the
objects' end positions + perception noise N(0, pnp_task.PERC_SIGMA) per axis; running Gaussian log-likelihood, uniform prior. Uses the
executed commands (with execution noise), as the observability test did (a robot knows its own executed motion from proprioception).
Each check logs "adapt": [friction, mass, posterior probability of the best candidate].
usage: <the usual pnp_ibe env> ADAPT_TRUE_FRIC=0.5 [ADAPT_MODE=posterior] [RSS_*] python eval/pnp_adapt.py run <tag> <seed0> <n> [procs]"""
import itertools
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_randphys as RP  # noqa: E402

R = RP.R; I, P, J, W = R.I, R.P, R.J, R.W
TF, TM = float(os.environ.get("ADAPT_TRUE_FRIC", 1)), float(os.environ.get("ADAPT_TRUE_MASS", 1))
MODE = os.environ.get("ADAPT_MODE", "")
CANDS = list(itertools.product((0.5, 1.0, 2.0), (0.5, 1.0, 2.0))); NOM = CANDS.index((1.0, 1.0)); WIN = 5
I.V2.TAG = I.V2.TAG + f"_adT{TF}x{TM}" + (f"_{MODE}" if MODE else ""); I.J.TAG = I.V2.TAG
ST = {"ep": None, "ll": np.zeros(len(CANDS)), "next": 0, "post": np.full(len(CANDS), 1 / len(CANDS)), "best": NOM}


def _set_phys(s, f, m, base):
    s.model.geom_friction[:, 0] = base["fric"] * f
    for b in s.bodies:
        s.model.body_mass[b] = base["mass"][b] * m; s.model.body_inertia[b] = base["inertia"][b] * m


def _base(s):
    if not hasattr(s, "_ad_base"):
        m = s.model; s._ad_base = dict(fric=m.geom_friction[:, 0].copy(), mass=m.body_mass.copy(), inertia=m.body_inertia.copy())
    return s._ad_base


_cpu0 = W.cpu_sim


def _cpu_sim(config):
    """the real simulator: off-nominal physics, and a record of (state before, executed command) for the adapter"""
    s = _cpu0(config)
    if not getattr(s, "_ad_true", False):
        _set_phys(s, TF, TM, _base(s)); s._ad_true = True; s._ad_hist = []
        ex0, rs0 = s.execute, s.reset

        def execute(a, *k, _s=s, _e=ex0):
            _s._ad_hist.append((P.snapshot(_s), np.array(a, np.float32))); return _e(a, *k)

        def reset(seed, _s=s, _r=rs0):
            _s._ad_hist = []; return _r(seed)
        s.execute, s.reset = execute, reset
    return s


W.cpu_sim = _cpu_sim


def _positions(s):
    return np.array([s.data.qpos[P.adr(s, b):P.adr(s, b) + 3] for b in s.bodies])


def _draw(s):
    """RP's per-copy physics hook: the adapter's candidate instead of a log-uniform draw (no height change)"""
    k = s._rp_fixed if getattr(s, "_rp_fixed", None) is not None else max(s._rp_i, 0); B = s._rp_base
    if MODE == "posterior":
        c = CANDS[int(np.random.default_rng(list(s._rp_key) + [556, k]).choice(len(CANDS), p=ST["post"]))]
    else:
        c = CANDS[ST["best"]]
    s.model.geom_friction[:, 0] = B["fric"] * c[0]
    for b in s.bodies:
        s.model.body_mass[b] = B["mass"][b] * c[1]; s.model.body_inertia[b] = B["inertia"][b] * c[1]
    s._rp_last = c
    return {}


RP._draw = _draw


class FilterAdapt(RP.FilterRand):
    def _adapt(self):
        sim, key = self.cur_sim, tuple(int(x) for x in self.cur_key)
        if ST["ep"] != key[1:3]:
            ST.update(ep=key[1:3], ll=np.zeros(len(CANDS)), next=0)
        H = sim._ad_hist; ends = [h[0] for h in H] + [P.snapshot(sim)]
        cfg = sim.config; pool = self.__dict__.setdefault("_ad_sims", {})
        if cfg not in pool:
            q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); _base(q); pool[cfg] = q
        q = pool[cfg]
        while ST["next"] + WIN <= len(H):
            i = ST["next"]
            obs_rng = np.random.default_rng(list(key[:3]) + [557, i])
            q2 = _probe_end(q, ends[i + WIN]); obs = q2 + obs_rng.normal(0, P.PERC_SIGMA, q2.shape)
            for ci, (f, m) in enumerate(CANDS):
                _set_phys(q, f, m, q._ad_base); P.restore(q, ends[i])
                for k in range(WIN):
                    q.execute(H[i + k][1])
                ST["ll"][ci] -= ((_positions(q) - obs) ** 2).sum() / (2 * P.PERC_SIGMA ** 2)
            ST["next"] = i + WIN
        ll = ST["ll"] - ST["ll"].max(); p = np.exp(ll); ST["post"] = p / p.sum()
        ST["best"] = NOM if ST["ll"][NOM] >= ST["ll"].max() - 1e-9 else int(np.argmax(ST["ll"]))

    def step(self, x, config, a):
        self._adapt()
        out, info = super().step(x, config, a)
        b = CANDS[ST["best"]]
        return out, dict(info, adapt=[b[0], b[1], round(float(ST["post"][ST["best"]]), 3)])


def _probe_end(q, snap):
    """the real objects' positions in a recorded state (read through the scratch simulator; restore sets the full state)"""
    P.restore(q, snap); return _positions(q)


if MODE in ("point", "posterior"):
    J.Filter = FilterAdapt; RP.ON = True

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)}[sys.argv[1]]()
