"""T1X (results/edge/edge_protocol.json t1x): edge filters trained at 1x noise vs the 2x-trained ones and the expert, at 1x.
usage: python3 eval/edge1x_analysis.py -> results/edge/t1x_result.json (prints Q1= ... Q5=)"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from pour_analysis import paired  # noqa: E402

RUNS = ROOT / "results/edge/rollouts"
ARMS = ["policy", "irr1", "fx1", "uni1", "irr2", "fx2", "uni2"]


def main():
    V = {a: {r["ep"]: r for r in map(json.loads, (RUNS / f"t1x_{a}.jsonl").read_text().splitlines())} for a in ARMS if (RUNS / f"t1x_{a}.jsonl").exists()}
    eps = sorted(set.intersection(*(set(v) for v in V.values()))); vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"protocol": "results/edge/edge_protocol.json t1x", "episodes": len(eps), "not_run": [a for a in ARMS if a not in V],
           "counts": {a: {"fell": int(sum(vec(a, "fell"))), "success": int(sum(vec(a, "success"))), "chunks_intervened": round(float(np.mean(vec(a, "chunks_intervened"))), 2),
                          "edit_mm_per_episode": round(float(np.mean(vec(a, "edit_mm_total"))), 1)} for a in V}, "pairs": {}}
    for a, b in [(a, "policy") for a in ARMS[1:]] + [("irr1", "irr2"), ("fx1", "fx2"), ("uni1", "uni2"), ("fx1", "irr1")]:
        if a in V and b in V:
            out["pairs"][f"{a}_vs_{b}"] = {k: paired(vec(a, k), vec(b, k)) for k in ("fell", "success")}
    P = out["pairs"]; fewer = lambda pr: bool(P[pr]["fell"]["p_one_sided_a_fewer"] < 0.05) if pr in P else "not run"
    out["Q1"] = fewer("irr1_vs_policy"); out["Q2"] = bool(P["irr1_vs_policy"]["success"]["lower95_pp"] > -5) if "irr1_vs_policy" in P else "not run"
    out["Q3"] = fewer("fx1_vs_policy"); out["Q4"] = fewer("uni1_vs_policy"); out["Q5"] = fewer("irr2_vs_policy")
    (ROOT / "results/edge/t1x_result.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    for h in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        print(f"{h}={out[h] if isinstance(out[h], str) else int(out[h])}")


if __name__ == "__main__":
    main()
