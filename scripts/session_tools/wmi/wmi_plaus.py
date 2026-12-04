"""Plausibility test (pnp_protocol state_filter_v2 wm_gso.plausibility_check). The world model (WM v2 inside C10g, env WMI2_MODEL) decides as
in wmi2_replay (episodes reproduce). At every APPLIED edit, after the replay's own judgements, the applied move is judged again twice with
the same per-copy seeds (rng + inner radius restored): world-model copies and plain simulator copies, closed loop at the applied radius.
During both, after every world-model update (every command for the simulator) MuJoCo's contacts on the copy's state give the deepest
penetration per pair class: hand_obj (robot link vs object), picked_nb (picked object vs neighbour), nb_nb, obj_table. Robot = simulator,
objects = world model, so overlap = an imagined future that breaks solidity.
Logged per edit: pl_wm / pl_sh = per copy [max mm per class (4), new scored failure 0/1]; pl_wm_k / pl_sh_k = copies failing.
usage: WMI2_MODEL=... [PNP_LAYOUTS=...] python3 -u wmi_plaus.py <tag> 140000 12 6   (best_filter_env.sh, PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk)"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wmi2_replay as WR  # noqa: E402

R, IB, FW = WR.R, WR.IB, WR.FW
P = R.P
CLS = ("hand_obj", "picked_nb", "nb_nb", "obj_table")


def contact_pen(s):
    m, d = s.model, s.data; objs = set(s.bodies); picked = s.bodies[0]; table = s.__dict__.setdefault("_tbl", m.body("table").id)
    out = [0.0, 0.0, 0.0, 0.0]
    for i in range(d.ncon):
        c = d.contact[i]; pen = -float(c.dist)
        if pen <= 0:
            continue
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]); o1, o2 = b1 in objs, b2 in objs
        if o1 and o2:
            k = 1 if picked in (b1, b2) else 2
        elif o1 or o2:
            other = b2 if o1 else b1
            k = 3 if other in (0, table) else 0
        else:
            continue
        out[k] = max(out[k], pen)
    return out


class FilterPlaus(WR.FilterReplay):
    def _recwrap(self, s):
        if getattr(s, "_plrec", False):
            return
        inner = s.execute

        def ex(u, _s=s):
            r = inner(u); rec = self.__dict__.get("_prec")
            if rec is not None and (not getattr(_s, "_wm", False) or _s._wm_buf is None):
                v = contact_pen(_s); cur = rec.setdefault(id(_s), [0.0] * 4); rec[id(_s)] = [max(a, b) for a, b in zip(cur, v)]
            return r
        s.execute = ex; s._plrec = True

    def _percopy(self, sims, start):
        rec = self._prec; rows = []
        for s in sims:
            end = IB.scored_failure(s); f = int(any(end[q] and not start[q] for q in end))
            rows.append([round(1000 * v, 2) for v in rec.get(id(s), [0.0] * 4)] + [f])
        return rows

    def _edit(self, x, config, a):
        out, res = super()._edit(x, config, a)
        if "ibe_wrong" not in res or res.get("cleared") or not res.get("edited"):
            return out, res
        cfg = self.cur_sim.config; D = res["tr_dbest"] / 1000; start = IB.scored_failure(self.cur_sim)
        for pool in (self.__dict__.get("_cl_sims", {}), self.__dict__.get("_sh_cl", {})):
            for s in pool.get(cfg, []):
                self._recwrap(s)
        st = copy.deepcopy(self.rng.bit_generator.state); D0 = self.__dict__.get("_inner_D")
        try:
            self._prec = {}; self._inner_D = D; res["pl_wm_k"] = int(FW.imagine_cl(self, np.asarray(out, np.float32)))
            res["pl_wm"] = self._percopy(self._cl_sims[cfg], start)
        finally:
            self.rng.bit_generator.state = st; self._inner_D = D0
        self._prec = {}; res["pl_sh_k"] = self._cl(out, D); res["pl_sh"] = self._percopy(self.__dict__["_sh_cl"][cfg], start); self._prec = None
        return out, res


R.J.Filter = FilterPlaus

if __name__ == "__main__":
    a = sys.argv[1:]; print("plausibility test, world model v2", WR.wm_v2.MODEL, flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
