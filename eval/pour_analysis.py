"""POUR stage 2 analysis (results/pour/pour_protocol.json stage2): paired comparisons on the test episodes, the statistics
of eval/h2h5_analysis.paired (one-sided 95% normal bounds on the paired difference, exact McNemar).
usage: python3 eval/pour_analysis.py [suffix] -> results/pour/stage2_result<suffix>.json (prints P1= ... P4=)
       ANALYSIS_TASK=edge: the same on results/edge (edge_protocol.json stage2; 'spill' = the box fell)"""
import json
import os
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASK = os.environ.get("ANALYSIS_TASK", "pour")
RES = ROOT / "results" / TASK
RUNS = RES / "rollouts"
SFX = sys.argv[1] if len(sys.argv) > 1 else ""
ARMS = {"policy": f"test_policy{SFX}", "fx": f"test_fx{SFX}", "irr": f"test_irr{SFX}", "uni": f"test_uni{SFX}"}


def rows(tag):
    p = RUNS / f"{tag}.jsonl"
    return {r["ep"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def paired(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); d = x - y; se = d.std(ddof=1) / np.sqrt(len(d))
    n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum()); n = n10 + n01; k = min(n10, n01)
    p2 = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    p1 = sum(comb(n, i) for i in range(n10 + 1)) / 2 ** n if n else 1.0
    return {"diff_pp": round(100 * d.mean(), 2), "lower95_pp": round(100 * (d.mean() - 1.645 * se), 2),
            "upper95_pp": round(100 * (d.mean() + 1.645 * se), 2), "a_only": n10, "b_only": n01,
            "mcnemar_p": float(f"{p2:.3g}"), "p_one_sided_a_fewer": float(f"{p1:.3g}")}


def main():
    V = {a: rows(t) for a, t in ARMS.items()}; V = {a: v for a, v in V.items() if v}
    eps = sorted(set.intersection(*(set(v) for v in V.values())))
    vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"protocol": f"results/{TASK}/{TASK}_protocol.json stage2", "episodes": len(eps), "not_run": [a for a in ARMS if a not in V],
           "counts": {a: {"success": int(sum(vec(a, "success"))), "spill": int(sum(vec(a, "spill"))),
                          "mean_spilled": round(float(np.mean(vec(a, "spilled"))), 3), "chunks_intervened": round(float(np.mean(vec(a, "chunks_intervened"))), 2),
                          "edit_mm_per_episode": round(float(np.mean(vec(a, "edit_mm_total"))), 1)} for a in V}, "pairs": {}}
    for a, b in (("fx", "policy"), ("fx", "uni"), ("fx", "irr"), ("irr", "policy"), ("uni", "policy")):
        if a in V and b in V:
            out["pairs"][f"{a}_vs_{b}"] = {k: paired(vec(a, k), vec(b, k)) for k in ("spill", "success")}
    P = out["pairs"]; ni = lambda p: bool(p["spill"]["upper95_pp"] < 3 and p["success"]["lower95_pp"] > -5)
    out["P1"] = bool(P["fx_vs_policy"]["spill"]["p_one_sided_a_fewer"] < 0.05) if "fx_vs_policy" in P else "not run"
    out["P2"] = bool(P["fx_vs_policy"]["success"]["lower95_pp"] > -5) if "fx_vs_policy" in P else "not run"
    out["P3"] = ni(P["fx_vs_uni"]) if "fx_vs_uni" in P else "not run"
    out["P4"] = ni(P["fx_vs_irr"]) if "fx_vs_irr" in P else "not run"
    (RES / f"stage2_result{SFX}.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
    for h in ("P1", "P2", "P3", "P4"):
        print(f"{h}={out[h] if isinstance(out[h], str) else int(out[h])}")


if __name__ == "__main__":
    main()
