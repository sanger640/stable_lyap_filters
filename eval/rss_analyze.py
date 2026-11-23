"""Summarise the RSS batch (pnp_protocol state_filter_v2.rss_batch): per arm and set, v2 failures / successes, paired vs the cluster
reference arm (fixed / caused, two-sided binomial p), copy rollouts and imagination time per episode, edited chunks per episode.
usage: python eval/rss_analyze.py [rollout dir]  -> prints a table and writes results/pnp/rss_batch.json"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results/pnp/vary/state/rollouts")
ARMS = ["ref", "fric0.5", "fric2", "mass0.5", "mass2", "height0.8", "height1.2", "pos1cm", "pos2cm", "dt4", "criticonly", "always", "fallback",
        "aggmaj", "aggsplit", "copies2", "copies4", "copies16"]


def v2(r):
    return bool(r["neighbour_toppled"] or r["neighbour_off_table"] or r["object_off_table"] or r["obj_tilt"] >= 45)


def load(tag):
    p = R / f"{tag}.jsonl"
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def summ(A, B=None):
    ks = sorted(A) if B is None else sorted(set(A) & set(B))
    fa = np.array([v2(A[k]) for k in ks]); sa = np.array([A[k]["success"] for k in ks])
    rolls = [sum(ch.get("n_roll", 0) for c in A[k]["log"] for ch in c["checks"]) for k in ks]
    ms = [sum(ch.get("roll_ms", 0) for c in A[k]["log"] for ch in c["checks"]) for k in ks]
    out = {"n": len(ks), "fail": int(fa.sum()), "success": int(sa.sum()), "rolls_per_ep": round(float(np.mean(rolls)), 1),
           "filter_s_per_ep": round(float(np.mean(ms)) / 1000, 2), "edited_chunks_per_ep": round(float(np.mean([A[k]["chunks_intervened"] for k in ks])), 2),
           "per_layout": {c: int(sum(fa[i] for i, k in enumerate(ks) if k[0] == c)) for c in sorted({k[0] for k in ks})}}
    if B is not None:
        fb = np.array([v2(B[k]) for k in ks]); sb = np.array([B[k]["success"] for k in ks])
        fix, cau = int((fb & ~fa).sum()), int((~fb & fa).sum())
        out.update(ref_fail=int(fb.sum()), ref_success=int(sb.sum()), fixed_vs_ref=fix, caused_vs_ref=cau,
                   p=float(binomtest(fix, fix + cau).pvalue) if fix + cau else 1.0)
    return out


if __name__ == "__main__":
    res = {}
    for st in ("fresh", "clut"):
        ref = load(f"rss_{st}_ref")
        for arm in ARMS + ["hl200k", "hl100k"]:
            A = load(f"rss_{st}_{arm}")
            if A is None:
                continue
            base = load(f"rss_{st}_hl200k") if arm == "hl100k" else (None if arm in ("ref", "hl200k") else ref)
            res[f"{st}/{arm}"] = s = summ(A, base)
            extra = f"vs ref {s['fixed_vs_ref']} fixed / {s['caused_vs_ref']} caused p {s['p']:.2g}" if "p" in s else ""
            print(f"{st:5} {arm:11} n {s['n']:4} fail {s['fail']:4} succ {s['success']:4} rolls/ep {s['rolls_per_ep']:7} filter s/ep {s['filter_s_per_ep']:6} edits/ep {s['edited_chunks_per_ep']:5} {extra}")
    Path("results/pnp/rss_batch.json").write_text(json.dumps(res, indent=1))
