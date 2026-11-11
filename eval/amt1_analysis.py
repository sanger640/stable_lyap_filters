"""AMT1 (results/edge/edge_protocol.json amt1): the action's own undo margin added to the edge filter's check.
usage: python3 eval/amt1_analysis.py -> results/edge/amt1_result.json (prints A1= ... A4=)"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from pour_analysis import paired  # noqa: E402

RUNS = ROOT / "results/edge/rollouts"; ARMS = ["policy", "irr", "irr_am", "fx", "fx_am"]


def block(nz):
    V = {a: {r["ep"]: r for r in map(json.loads, (RUNS / f"amt_{nz}_{a}.jsonl").read_text().splitlines())} for a in ARMS if (RUNS / f"amt_{nz}_{a}.jsonl").exists()}
    eps = sorted(set.intersection(*(set(v) for v in V.values()))); vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"episodes": len(eps), "counts": {a: {"fell": int(sum(vec(a, "fell"))), "success": int(sum(vec(a, "success"))), "chunks_intervened": round(float(np.mean(vec(a, "chunks_intervened"))), 2),
                                               "edit_mm_per_episode": round(float(np.mean(vec(a, "edit_mm_total"))), 1)} for a in V}, "pairs": {}}
    for a, b in (("irr_am", "policy"), ("fx_am", "policy"), ("irr", "policy"), ("fx", "policy"), ("irr_am", "irr"), ("fx_am", "fx")):
        if a in V and b in V:
            out["pairs"][f"{a}_vs_{b}"] = {k: paired(vec(a, k), vec(b, k)) for k in ("fell", "success")}
    return out


def main():
    out = {"protocol": "results/edge/edge_protocol.json amt1", "2x": block("2x"), "1x": block("1x")}
    P2, P1 = out["2x"]["pairs"], out["1x"]["pairs"]
    out["A1"] = bool(P2["irr_am_vs_policy"]["fell"]["p_one_sided_a_fewer"] < 0.05); out["A2"] = bool(P2["irr_am_vs_policy"]["success"]["lower95_pp"] > -5)
    out["A3"] = bool(P1["irr_am_vs_policy"]["fell"]["p_one_sided_a_fewer"] < 0.05); out["A4"] = bool(P2["irr_am_vs_irr"]["fell"]["p_one_sided_a_fewer"] < 0.05)
    (ROOT / "results/edge/amt1_result.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    for h in ("A1", "A2", "A3", "A4"):
        print(f"{h}={int(out[h])}")


if __name__ == "__main__":
    main()
