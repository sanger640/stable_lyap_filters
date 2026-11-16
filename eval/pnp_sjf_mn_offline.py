"""Offline test of the minimum-size edit (user 2026-11-15) on the 776 recorded option a edits (results/pnp/vary/state/sjf2a/cf/edits.pkl):
per edit, the minnorm edit from the recorded state and policy commands (critic only: pass rate, edit size, iterations), then the same
paired counterfactual copies as pnp_sjf_cf.py (now / rest, 16 copies, same draws) for the minnorm commands; compared with the policy's
commands and the current Adam 10 x 1 mm edit (cf_rows.json).
usage: PNP_VARY=1 JF_LABEL=a JF_EDIT=minnorm|minnorm_ls python3 eval/pnp_sjf_mn_offline.py"""
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_sjf_cf as CF  # noqa: E402

V2, J = CF.V2, CF.J; P = J.P
SRC = J.BASE / "sjf2a" / "cf"; import re  # noqa: E402
_BASE = re.sub(r"_(mnlsh|mnls|mnh|mn|trs|tr)$", "", V2.TAG); PRE = {"sjf2a": "", "sjf2a_g99": "g99_"}.get(_BASE, _BASE + "_"); OUT = SRC / f"{PRE}{V2.EDIT}{'_hardgap' if V2.MN_GAP == 'hard' else ''}_offline.json"


def cf_job(args):
    i, e, cmds = args
    return i, {m: [CF.branch(e, cmds, k, m) for k in range(CF.COPIES)] for m in ("now", "rest")}


def main():
    import multiprocessing as mp
    assert V2.EDIT in ("adam", "minnorm", "minnorm_ls", "tr")
    E = pickle.load(open(SRC / "edits.pkl", "rb")); old = json.load(open(SRC / "cf_rows.json")); M = J.Monitor(); F = M.F; t0 = time.time(); crit = []
    for e in E:
        F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(e["config"]), e["ep"], e["chunk"], e["j"]])
        F.cur_snap = e["snap"]                         # the trust region's simulator check starts from the recorded exact state
        a2, info = F.step(e["x"], P.CONFIGS.index(e["config"]), e["orig"]); crit.append((a2.astype(np.float32), info))
    jobs = [(i, e, a2) for i, (e, (a2, _)) in enumerate(zip(E, crit))]; res = [None] * len(E)
    with mp.get_context("spawn").Pool(30) as pool:
        for i, r in pool.imap_unordered(cf_job, jobs, chunksize=4):
            res[i] = r
    rows = []
    for o, (a2, info), r in zip(old, crit, res):
        rows.append({**o, "mn_edited": bool(info["edited"]), "mn_passed": bool(info.get("passed", info["v0"] > info["thr"])), "mn_mm": info["edit_mm"], "mn_iters": info.get("iters", 0), "ms": info.get("ms"), "rhos": info.get("rhos"), "y_policy": info.get("y_policy"),
                     "now_mn": int(np.sum(r["now"])), "rest_mn": int(np.sum(r["rest"]))})
    def blk(rs):
        if not rs:
            return None
        f = lambda k: round(float(np.mean([r[k] for r in rs])), 2)
        mm = np.array([r["mn_mm"] for r in rs])
        return {"edits": len(rs), "minnorm_pass": round(float(np.mean([r["mn_passed"] for r in rs])), 3), "minnorm_mm_q50_q90_max": np.percentile(mm, [50, 90, 100]).round(1).tolist(),
                "minnorm_iters_mean": f("mn_iters"), "ms_mean": round(float(np.mean([r["ms"] for r in rs if r.get("ms") is not None])), 1) if any(r.get("ms") is not None for r in rs) else None,
                "rho_confirmed_share": round(float(np.mean([x > 0 for r in rs for x in (r.get("rhos") or [])])), 3) if any(r.get("rhos") for r in rs) else None,
                "now_failing_of16": {"policy": f("now_orig"), "adam10x1mm": f("now_new"), "minnorm": f("now_mn")},
                "rest_failing_of16": {"policy": f("rest_orig"), "adam10x1mm": f("rest_new"), "minnorm": f("rest_mn")},
                "minnorm_vs_policy_rest_lower_raise": [int(sum(r["rest_mn"] < r["rest_orig"] for r in rs)), int(sum(r["rest_mn"] > r["rest_orig"] for r in rs))],
                "minnorm_vs_policy_now_lower_raise": [int(sum(r["now_mn"] < r["now_orig"] for r in rs)), int(sum(r["now_mn"] > r["now_orig"] for r in rs))]}
    out = {"all": blk(rows), "by_episode": {k: blk([r for r in rows if r["episode"] == k]) for k in ("prevented", "caused", "both_fine", "both_fail")},
           "by_phase": {p: blk([r for r in rows if r["phase"] == p]) for p in P.PHASES if any(r["phase"] == p for r in rows)}, "wall_s": round(time.time() - t0)}
    json.dump(rows, open(SRC / f"{PRE}{V2.EDIT}{'_hardgap' if V2.MN_GAP == 'hard' else ''}_rows.json", "w")); json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
