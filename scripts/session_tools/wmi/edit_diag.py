"""Edit-search diagnostic (pnp_protocol state_filter_v2.wm_gso.edit_search_diagnostic; user 2026-12-02: "yes run the edit-search diagnostic").
Question: does the filter's edit search pick the moves the world model gets most wrong (selection on model error)?
Same run as the site replay (wmt_replay + wmd3_replay: world model decides, simulator copies judge in shadow; decisions unchanged), plus at
every applied edit (trust-region edit, gripper not switched to 'keep'):
  dg_tried = every candidate the search judged: [world-model count of 8, simulator count of 8 (shadow, same copies / seeds / inner radius),
             chosen 0/1, largest per-command offset mm]
  dg_rand  = N_RAND random offsets of the SAME size as the chosen edit (same per-command norms, random directions), judged by both:
             [world-model count, simulator count]
The world model's judgements of the random offsets restore the filter's rng and inner radius, so the episode continues exactly as without them.
usage: <best_filter_env> PNP_NOBJ=8 PNP_VARY=1 JF_SUFFIX=_C10g PNP_ARM=chunk T_TIER=T0|T1|T2 T_ONLY=<L> PNP_LAYOUTS=... WM_ARCH=v3
       WMI3_MODEL=<model.pt> python3 -u edit_diag.py <tag> <seed0> <n> <procs>"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
if os.environ["T_TIER"] == "T1":
    os.environ["HELDOUT_RUN"] = "1"
    import gen_heldout as L  # noqa: E402,F401
elif os.environ["T_TIER"] == "T2":
    os.environ["HELDOBJ_RUN"] = "1"
    import pnp_heldobj as L  # noqa: E402,F401
import pnp_task as P  # noqa: E402

if os.environ.get("T_ONLY"):
    P.CONFIGS = P._Layouts([os.environ["T_ONLY"]])
import wmd3_replay as WR  # noqa: E402  (installs the world-model filter + the shadow replay class)

R = WR.R
N_RAND = int(os.environ.get("DG_RAND", "4"))


class FilterDiag(WR.FilterReplay):
    def imagine_cl(self, a):
        k = super().imagine_cl(a)
        rec = self.__dict__.get("_dg_rec")
        if rec is not None:
            rec.append((np.asarray(a, np.float32).copy(), float(self._inner_D), int(k)))
        return k

    def _tr_imagine(self, a, *args, **kw):
        self._dg_rec = []
        try:
            return super()._tr_imagine(a, *args, **kw)
        finally:
            self._dg_tried = self._dg_rec; self._dg_rec = None

    def _wm_quiet(self, cand, D):
        """world-model count for an extra candidate without disturbing the episode (rng + inner radius restored)"""
        st = copy.deepcopy(self.rng.bit_generator.state); D0 = self.__dict__.get("_inner_D")
        try:
            self._inner_D = D
            return int(super().imagine_cl(np.asarray(cand, np.float32)))
        finally:
            self.rng.bit_generator.state = st
            if D0 is None:
                self.__dict__.pop("_inner_D", None)
            else:
                self._inner_D = D0

    def _edit(self, x, config, a):
        self._dg_tried = None
        out, res = super()._edit(x, config, a)
        tried = self._dg_tried
        if not (res.get("edited") and "sh_k_out" in res and tried) or res.get("grip") == "keep":
            return out, res
        a_np = np.asarray(a, np.float32); o_np = np.asarray(out, np.float32); rows = []
        for cand, D, k in tried:
            if np.allclose(cand, a_np):                     # the policy's own move (first check), not an edit candidate
                continue
            ch = int(np.allclose(cand, o_np))
            ks = int(res["sh_k_out"]) if ch else self._cl(cand, D)
            rows.append([k, ks, ch, round(float(np.linalg.norm(cand[:, :3] - a_np[:, :3], axis=1).max()) * 1000, 2)])
        res["dg_tried"] = rows
        delta = o_np[:, :3] - a_np[:, :3]; nrm = np.linalg.norm(delta, axis=1); D = res["tr_dbest"] / 1000
        rr = np.random.default_rng([20261202] + [int(v) for v in self.cur_key] + [len(rows)])
        rand = []
        for _ in range(N_RAND):
            u = rr.normal(size=delta.shape); u /= np.linalg.norm(u, axis=1, keepdims=True)
            cand = a_np.copy(); cand[:, :3] += u * nrm[:, None]
            rand.append([self._wm_quiet(cand, D), self._cl(cand, D)])
        res["dg_rand"] = rand
        return out, res


R.J.Filter = FilterDiag

if __name__ == "__main__":
    a = sys.argv[1:]
    print("edit-search diagnostic, tier", os.environ["T_TIER"], "layouts", list(P.CONFIGS), "WM", os.environ.get("WMI3_MODEL"), "random offsets", N_RAND, flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
