"""Paired summary of the held-out layouts (ho_*) and jars-and-bottles (jars_*) arms (pnp_protocol state_filter_v2 heldout_layouts / jars_bottles):
v2 failures / successes on the episodes every arm finished, failure sources, paired binomial tests, per picked object. Reads results/pnp/rss_cluster/, writes results/pnp/heldout_jars.json."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, "eval")
from rss_analyze import v2
R = Path("results/pnp/rss_cluster")
def load(t): return {(r["config"], r["ep"]): r for r in map(json.loads, (R / f"{t}.jsonl").read_text().splitlines())}
def src(r): return "nb_topple" if r["neighbour_toppled"] else "off_table" if r["neighbour_off_table"] or r["object_off_table"] else "obj_tip" if r["obj_tilt"] >= 45 else None
def pair(A, B, ks):
    fa = np.array([v2(A[k]) for k in ks]); fb = np.array([v2(B[k]) for k in ks]); fix, cau = int((fb & ~fa).sum()), int((~fb & fa).sum())
    return fix, cau, binomtest(fix, fix + cau).pvalue if fix + cau else 1.0
out = {}
for name, arms in (("ho", ["policy", "C10g", "C100g", "C100g_u100k"]), ("jars", ["policy", "C10g", "C100g"])):
    D = {a: load(f"{name}_{a}") for a in arms}; ks = sorted(set.intersection(*(set(d) for d in D.values())))
    print(f"== {name}: common episodes {len(ks)}")
    o = out[name] = {"n": len(ks), "arms": {}}
    for a in arms:
        d = D[a]; f = sum(v2(d[k]) for k in ks); s = sum(d[k]["success"] for k in ks); ed = np.mean([d[k]["chunks_intervened"] for k in ks])
        srcs = {x: sum(src(d[k]) == x for k in ks) for x in ("nb_topple", "off_table", "obj_tip")}
        o["arms"][a] = {"fail": f, "success": s, "edited_chunks_per_ep": round(float(ed), 2), "sources": srcs}
        print(f"{a:12} fail {f:4} ({100*f/len(ks):.1f}%) succ {s:4} ({100*s/len(ks):.1f}%) edits/ep {ed:.2f} {srcs}")
    for a, b in [("C10g", "policy"), ("C100g", "policy"), ("C100g", "C10g")] + ([("C100g_u100k", "C10g"), ("C100g_u100k", "C100g")] if name == "ho" else []):
        fix, cau, p = pair(D[a], D[b], ks); o[f"{a}_vs_{b}"] = {"fixed": fix, "caused": cau, "p": float(p)}
        print(f"  {a} vs {b}: fixed {fix} caused {cau} p {p:.2g}")
    if name == "jars":
        L = json.load(open("results/pnp/layouts_jars.json"))["layouts"]; per = {}
        for k in ks:
            m = L[k[0]]["mesh"]; per.setdefault(m, {a: [0, 0, 0] for a in arms})
            for a in arms: per[m][a][0] += 1; per[m][a][1] += v2(D[a][k]); per[m][a][2] += D[a][k]["success"]
        o["per_object"] = per
        for m, v in per.items(): print(f"  {m[:40]:40} n {v['policy'][0]:3} " + "  ".join(f"{a} {v[a][1]}f/{v[a][2]}s" for a in arms))
Path("results/pnp/heldout_jars.json").write_text(json.dumps(out, indent=1))
