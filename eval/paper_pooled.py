"""Pooled numbers for the RSS paper (user 2026-11-27: "just combine the two", A-E and clutter are our split, not the reader's): every result
that the paper reported per set (hand-designed A-E, clutter t0-t4) recomputed over both sets together from the same rollout files.
Failures = definition v2 (rss_analyze.v2), per 1000 episodes = 1000 * failures / episodes pooled; paired tests on the union of paired keys.
Sources: results/pnp/final_fresh (H1, fresh seeds), results/pnp/rss_rorqual (H2 / H3 arms, development seeds), results/pnp/adapt_rorqual (H4),
results/pnp/vary/state/rollouts (policy alone, development; C10s0 vs C10g).
usage: python eval/paper_pooled.py  -> prints and writes results/pnp/paper_pooled.json"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rss_analyze import summ, v2  # noqa: E402

FF, RQ, AD, LOC = Path("results/pnp/final_fresh"), Path("results/pnp/rss_rorqual"), Path("results/pnp/adapt_rorqual"), Path("results/pnp/vary/state/rollouts")
SETS = ("fresh", "clut")


def load(p):
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())}


def both(fn):
    """the two sets' rollouts merged (keys (layout, seed) never collide: A-E vs t0-t4)"""
    out = {}
    for st in SETS:
        out.update(load(fn(st)))
    return out


def rate(R, ks=None):
    ks = list(R) if ks is None else ks
    return 1000 * float(np.mean([v2(R[k]) for k in ks]))


def main():
    res = {}
    # H1, fresh seeds: scripted and BC, alone vs + C10g
    for name, pol, fil in (("scripted", "policy", "c10g"), ("bc", "bcpol", "bcc10g")):
        P, F = both(lambda st: FF / f"ff_{st}_{pol}.jsonl"), both(lambda st: FF / f"ff_{st}_{fil}.jsonl"); s = summ(F, P)
        res[f"h1/{name}"] = {k: s[k] for k in ("n", "ref_fail", "fail", "ref_success", "success", "fixed_vs_ref", "caused_vs_ref", "p", "edited_chunks_per_ep", "rolls_per_ep")}
        res[f"h1/{name}"]["reduction_pct"] = round(100 * (s["ref_fail"] - s["fail"]) / s["ref_fail"], 1)
    # development seeds: policy alone and the C10g reference (Rorqual)
    pol, ref = both(lambda st: LOC / f"vary_{st}_policy.jsonl"), both(lambda st: RQ / f"rq_{st}_c10g.jsonl")
    res["dev/policy_per1000"] = round(rate(pol), 1); res["dev/c10g"] = {"per1000": round(rate(ref), 1), "n": len(ref), "rolls_per_ep": summ(ref)["rolls_per_ep"]}
    # H2 arms and H3 arms: failures per 1000 (own episodes), rollouts per episode, and protection kept vs policy and reference
    for arm in ("criticonly", "always", "aggmaj", "aggsplit", "copies2", "copies4", "copies16", "dt4", "height1.2", "mass0.5", "mass2", "fric0.5", "fric2",
                "height0.8", "pos1cm_nb", "pos2cm_nb"):
        A = both(lambda st: RQ / f"rq_{st}_c10g_{arm}.jsonl"); ks = sorted(set(A) & set(ref) & set(pol))
        P_, F_, R0 = rate(pol, ks), rate(A, ks), rate(ref, ks); s = summ(A)
        res[f"arm/{arm}"] = {"n": len(A), "per1000": round(rate(A), 1), "rolls_per_ep": s["rolls_per_ep"], "edited_chunks_per_ep": s["edited_chunks_per_ep"],
                             "kept_pct": round(100 * (P_ - F_) / (P_ - R0), 1), "n_paired": len(ks)}
    res["arm/rolls_ratio_always"] = round(res["arm/always"]["rolls_per_ep"] / res["dev/c10g"]["rolls_per_ep"], 2)
    # heights x0.8: failures it causes vs the reference, and how many of those had no edit in the episode (the filter silent)
    A = both(lambda st: RQ / f"rq_{st}_c10g_height0.8.jsonl"); ks = sorted(set(A) & set(ref))
    caused = [k for k in ks if v2(A[k]) and not v2(ref[k])]
    res["h3/height0.8_caused"] = {"caused": len(caused), "silent": sum(1 for k in caused if A[k]["chunks_intervened"] == 0)}
    # H4: world wrong, filter not told: nominal vs posterior vs oracle imagination; gap recovered
    for t, lab in (("fric0.5", "slippery"), ("mass2", "heavy")):
        R = {a: both(lambda st: AD / f"ad_{st}_{t}_{a}.jsonl") for a in ("nominal", "posterior", "oracle")}
        ks = sorted(set.intersection(*(set(x) for x in R.values()))); v = {a: round(rate(x, ks), 1) for a, x in R.items()}
        res[f"h4/{lab}"] = dict(v, n=len(ks), gap_pct=round(100 * (v["nominal"] - v["posterior"]) / (v["nominal"] - v["oracle"]), 1))
    Rn = both(lambda st: AD / f"ad_{st}_nom_posterior.jsonl"); ks = sorted(set(Rn) & set(ref))
    res["h4/nominal_world"] = {"posterior": round(rate(Rn, ks), 1), "c10g": round(rate(ref, ks), 1), "n": len(ks)}
    # play starts only (C10s0) vs C10g, development seeds (local GPU runs)
    S0, G = both(lambda st: LOC / f"vary_{st}_C10s0.jsonl"), both(lambda st: LOC / f"vary_{st}_C10g.jsonl"); s = summ(S0, G)
    res["c10s0"] = {"n": s["n"], "c10s0_fail": s["fail"], "c10g_fail": s["ref_fail"], "per1000": [round(1000 * s["fail"] / s["n"], 1), round(1000 * s["ref_fail"] / s["n"], 1)], "p": round(s["p"], 3)}
    print(json.dumps(res, indent=1)); Path("results/pnp/paper_pooled.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
