"""Critic-in-imagination shadow test (pnp_protocol state_filter_v2 wm_imagination.critic_in_imagination_test). The WM decides as before
(SHADOW_VER=2: wmi2_replay / WM v2, env WMI2_MODEL; SHADOW_VER=1: wmi_replay / WM v1, env WMI_MODEL). At every flagged check where the WM
saw a failing copy, the policy's move (and at every edit the applied move) is judged 4 ways with the same seeds: WM / simulator x closed /
open loop; during closed loop the critic's V per copy and nudge and the nudge size are recorded.
Logged per check: q_<move>_<wm|sim>_<cl|ol> counts, q_<move>_V_<wm|sim> (mean V over copies x nudges), q_<move>_Vgap (mean |paired gap|),
q_<move>_nudge_<wm|sim> (mean nudge mm), move in {pol, app}.
usage: SHADOW_VER=2 WMI2_MODEL=... [PNP_LAYOUTS=...] python3 -u wmi_shadow2.py <tag> 140000 12 6"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("SHADOW_VER", "2") == "2":
    import wmi2_replay as WR  # noqa: E402
else:
    import wmi_replay as WR  # noqa: E402

R, IB, FW = WR.R, WR.IB, WR.FW


class FilterShadow2(WR.FilterReplay):
    def _nudge_batch(self, X, ci, A):
        out = super()._nudge_batch(X, ci, A)
        rec = self.__dict__.get("_rec")
        if rec is not None:
            t = self.t
            with t.no_grad():
                v = self.V(t.as_tensor(np.asarray(X, np.float32), device=self.dev), t.full((len(X),), ci, device=self.dev)).cpu().numpy()
            rec.append((v, np.linalg.norm(np.asarray(out)[..., :3] - np.asarray(A)[..., :3], axis=-1).max(-1) * 1000))
        return out

    def _wm_cl(self, a, D):
        st = copy.deepcopy(self.rng.bit_generator.state); D0 = self.__dict__.get("_inner_D")
        try:
            self._inner_D = D; return int(FW.imagine_cl(self, np.asarray(a, np.float32)))
        finally:
            self.rng.bit_generator.state = st; self._inner_D = D0

    def _four(self, a, D, tag, res):
        self._rec = []; wcl = self._wm_cl(a, D); rw = self._rec
        self._rec = []; scl = self._cl(a, D); rs = self._rec; self._rec = None
        wol = int(IB.FilterIBE.imagine(self, np.asarray(a, np.float32), early=False))
        sol = self._shadow(lambda: IB.FilterIBE.imagine(self, np.asarray(a, np.float32), early=False))
        res.update({f"q_{tag}_wm_cl": wcl, f"q_{tag}_sim_cl": scl, f"q_{tag}_wm_ol": wol, f"q_{tag}_sim_ol": sol})
        if rw and rs and len(rw) == len(rs):
            vw = np.stack([r[0] for r in rw]); vs = np.stack([r[0] for r in rs])
            res.update({f"q_{tag}_V_wm": round(float(vw.mean()), 4), f"q_{tag}_V_sim": round(float(vs.mean()), 4),
                        f"q_{tag}_Vgap": round(float(np.abs(vw - vs).mean()), 4),
                        f"q_{tag}_nudge_wm": round(float(np.mean([r[1].mean() for r in rw])), 2), f"q_{tag}_nudge_sim": round(float(np.mean([r[1].mean() for r in rs])), 2)})

    def _edit(self, x, config, a):
        out, res = super()._edit(x, config, a)
        if "ibe_wrong" not in res or res.get("cleared"):
            return out, res
        t0 = time.time()
        self._four(a, self._d0, "pol", res)
        if res.get("edited"):
            self._four(out, res["tr_dbest"] / 1000, "app", res)
        res["q_ms"] = round(1000 * (time.time() - t0))
        return out, res


R.J.Filter = FilterShadow2

if __name__ == "__main__":
    a = sys.argv[1:]; print("critic-in-imagination shadow test, WM version", os.environ.get("SHADOW_VER", "2"), flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
