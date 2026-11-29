"""Targeted world-model data (pnp_protocol state_filter_v2 wm_gso.filter_in_loop_data; user 2026-11-29 "go ahead with 1 and 2").
C10g with world-model imagination (env WMI2_MODEL) decides as usual. Every time the world model judges a move (open-loop first look and
every closed-loop judgement: the policy's move and each trust-region candidate, incl. the applied one), the same move is run in shadow in
plain simulator copies (same per-copy seeds, rng + inner radius restored, so decisions are unchanged). Each simulator copy runs 22
commands; its first 20 give one 10-step window (state v2 every 2 commands, commands, static descriptors) labelled by real physics, the
same layout as the bundle files (X (n, 11, D2), U (n, 20, 4), S (n, NO, NS)).
Saved per flagged check: results/program_b/wm_gso/a2/<tag>/<key>.npz with X, U, S, call (index of the judgement), role (0 open-loop first
look, 1 closed loop), wm_k / sh_k per judgement (copies of 8 failing: world model / simulator).
usage: WMI2_MODEL=... PNP_LAYOUTS=c000,...,c009 python3 -u eval/wmi_collect.py <tag> <seed0> <n> <procs>   (best_filter_env.sh, PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk)"""
import copy
import gc
import os
from pathlib import Path
import types
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import wm_v2  # noqa: E402
import wm_gso as G  # noqa: E402

R = wm_v2.install()                          # module level, so spawn workers install it too
IB, P = R.I, R.P
FW = R.J.Filter
OUT = Path("/home/corey/wksp/stable_lyap_filters/results/program_b/wm_gso/a2")
REC = {"on": False, "trajs": [], "call": -1}
NSTATE, NCMD = 11, 20

_restore_prev = P.restore


def _wrap(sim):
    if getattr(sim, "_a2", False):
        return
    inner = sim.execute

    def ex(u, *args, _s=sim, **kw):
        r = inner(u, *args, **kw); t = getattr(_s, "_traj", None)
        if REC["on"] and t is not None and len(t["U"]) < NCMD:
            t["U"].append(np.asarray(u, np.float32)[:4].copy())
            if len(t["U"]) % 2 == 0:
                t["X"].append(G.state2(_s))
        return r
    sim.execute = ex; sim._a2 = True


def restore(sim, snap):
    _restore_prev(sim, snap)
    if REC["on"] and not getattr(sim, "_wm", False):
        _wrap(sim)
        if not hasattr(sim, "_a2_static"):
            sim._a2_static = G.static2(sim)
        sim._traj = {"X": [G.state2(sim)], "U": [], "S": sim._a2_static, "call": REC["call"]}; REC["trajs"].append(sim._traj)


P.restore = restore


class FilterCollect(FW):
    def _shadow(self, fn):
        st = copy.deepcopy(self.rng.bit_generator.state); D = self.__dict__.get("_inner_D")
        saved = {k: self.__dict__.get(k) for k in ("_cl_sims", "_ibe_sims")}
        self._cl_sims = self.__dict__.setdefault("_sh_cl", {}); self._ibe_sims = self.__dict__.setdefault("_sh_ibe", {})
        self._scratch = types.MethodType(IB.FilterIBE._scratch, self)        # plain simulators, not world-model-wrapped
        REC["on"] = True
        try:
            return int(fn())
        finally:
            REC["on"] = False
            for s in [*self._sh_cl.get(self.cur_sim.config, []), self._sh_ibe.get(self.cur_sim.config)]:
                if s is not None:
                    s._traj = None
            self.__dict__.pop("_scratch", None)
            for k, v in saved.items():
                if v is None:
                    self.__dict__.pop(k, None)
                else:
                    self.__dict__[k] = v
            self.rng.bit_generator.state = st
            if D is None:
                self.__dict__.pop("_inner_D", None)
            else:
                self._inner_D = D

    def _evict(self):
        """keep cached simulator copies (world-model and shadow) for the current layout only: ~65 MB per copy, ~18 per layout,
        10 layouts x 12 workers ran the machine out of memory (2026-11-29 14:39)"""
        cfg = self.cur_sim.config
        if self.__dict__.get("_a2_cfg") == cfg:
            return
        for name in ("_cl_sims", "_ibe_sims", "_sh_cl", "_sh_ibe"):
            d = self.__dict__.get(name)
            if isinstance(d, dict):
                for k in [k for k in d if k != cfg]:
                    del d[k]
        self._a2_cfg = cfg; gc.collect()

    def _calls(self):
        return self.__dict__.setdefault("_a2_calls", [])

    def imagine(self, a, early=None):
        self._evict()
        k = super().imagine(a, early)
        REC["call"] = len(self._calls())
        ks = self._shadow(lambda: IB.FilterIBE.imagine(self, np.asarray(a, np.float32), early=False))
        self._calls().append((0, int(k), ks, early is not False))   # role 0; wm count may be early-stopped (0 vs >= 1 only)
        return k

    def imagine_cl(self, a):
        self._evict()
        k = super().imagine_cl(a); D = self.__dict__.get("_inner_D")
        REC["call"] = len(self._calls())

        def f():
            self._inner_D = D
            return IB.FilterIBE.imagine_cl(self, np.asarray(a, np.float32))
        ks = self._shadow(f)
        self._calls().append((1, int(k), ks, False))
        return k

    def _edit(self, x, config, a):
        self._evict(); REC["trajs"] = []; self._a2_calls = []
        out, res = super()._edit(x, config, a)
        T = [t for t in REC["trajs"] if len(t["U"]) == NCMD and len(t["X"]) == NSTATE]
        if T:
            key = "_".join(str(int(v)) for v in self.cur_key); d = OUT / os.environ.get("A2_TAG", "dev"); d.mkdir(parents=True, exist_ok=True)
            C = np.array(self._a2_calls, np.int16).reshape(-1, 4)
            np.savez_compressed(d / f"{self.cur_sim.config}_{key}.npz", X=np.stack([np.stack(t["X"]) for t in T]).astype(np.float32),
                                U=np.stack([np.stack(t["U"]) for t in T]).astype(np.float32), S=np.stack([t["S"] for t in T]).astype(np.float32),
                                call=np.array([t["call"] for t in T], np.int16), calls=C)
            res["a2_windows"] = len(T)
            res["a2_calls"] = [list(map(int, c)) for c in C]
        REC["trajs"] = []
        return out, res


R.J.Filter = FilterCollect

if __name__ == "__main__":
    a = sys.argv[1:]; os.environ["A2_TAG"] = a[0]
    print("targeted data collection, world model", wm_v2.MODEL, flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
