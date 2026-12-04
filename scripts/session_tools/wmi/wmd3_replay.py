"""World model v3 (hand predicted, imagination without physics stepping) inside C10g + the replay check's shadow judgements (pnp_protocol state_filter_v2 wm_gso). Copy of wmi_replay.py with
wm_v2.install() instead of wm_imag (env WMI2_MODEL). The world model decides as before,
and at every critic-flagged check the simulator copies judge in shadow (plain simulators, same per-copy seeds; rng + inner radius restored).
Logged per check: sh_k_policy (cleared at first look: policy move, open loop, 8 copies), sh_k_policy_cl (policy move, closed loop, start radius),
sh_k_out + wm_k_out (applied edited move: simulator vs world-model count), sh_ms.
usage: WMI3_MODEL=... [PNP_LAYOUTS=...] python3 -u wmi2_replay.py <tag> 140000 12 6   (best_filter_env.sh, PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk)"""
import copy
import os
import types
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ.pop("WMI_RUN", None)
import wm_d3  # noqa: E402,F401  (selects WM_ARCH before wm_v3.install)
import wm_v3  # noqa: E402

R = wm_v3.install()                          # module level, so spawn workers install it too
IB = R.I
FW = R.J.Filter


class FilterReplay(FW):
    def _shadow(self, fn):
        st = copy.deepcopy(self.rng.bit_generator.state); D = self.__dict__.get("_inner_D")
        saved = {k: self.__dict__.get(k) for k in ("_cl_sims", "_ibe_sims")}
        self._cl_sims = self.__dict__.setdefault("_sh_cl", {}); self._ibe_sims = self.__dict__.setdefault("_sh_ibe", {})
        self._scratch = types.MethodType(IB.FilterIBE._scratch, self)        # plain simulators, not world-model-wrapped
        try:
            return int(fn())
        finally:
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

    def _cl(self, a, D):
        def f():
            self._inner_D = D
            return IB.FilterIBE.imagine_cl(self, np.asarray(a, np.float32))
        return self._shadow(f)

    def _edit(self, x, config, a):
        out, res = super()._edit(x, config, a)
        if "ibe_wrong" not in res:
            return out, res
        t0 = time.time()
        if res.get("cleared"):
            res["sh_k_policy"] = self._shadow(lambda: IB.FilterIBE.imagine(self, np.asarray(a, np.float32), early=False))
        else:
            res["sh_k_policy_cl"] = self._cl(a, self._d0)
            if res.get("edited"):
                keep = res.get("grip") == "keep"
                res["wm_k_out"] = res["grip_wrong_keep"] if keep else res["tr_kbest"]
                res["sh_k_out"] = self._cl(out, res["tr_dbest"] / 1000)
        res["sh_ms"] = round(1000 * (time.time() - t0))
        return out, res


R.J.Filter = FilterReplay

if __name__ == "__main__":
    a = sys.argv[1:]; print("replay, world model v3 (hand predicted, no physics stepping)", wm_v3.MODEL, flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
