"""KONE1 stage 2 (results/edge/edge_protocol.json kone1_stage2): the edge stage-2 filters rebuilt on model_EDGE_K1 (1 future
per start) vs the same filters on model_EDGE, paired on test episodes 66000-66599 (eval/pour_analysis.paired statistics).
usage: python3 eval/kone1_analysis.py -> results/edge/kone1_stage2_result.json (prints H1= H2= H3=)"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from pour_analysis import paired  # noqa: E402

RUNS = ROOT / "results/edge/rollouts"
ARMS = {"policy": "test_policy", "fx": "test_fx", "irr": "test_irr", "uni": "test_uni",
        "k1fx": "test_k1fx", "k1irr": "test_k1irr", "k1uni": "test_k1uni"}


def rows(tag):
    p = RUNS / f"{tag}.jsonl"
    return {r["ep"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def main():
    V = {a: rows(t) for a, t in ARMS.items()}; V = {a: v for a, v in V.items() if v}
    eps = sorted(set.intersection(*(set(v) for v in V.values())))
    vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"protocol": "results/edge/edge_protocol.json kone1_stage2", "episodes": len(eps), "not_run": [a for a in ARMS if a not in V],
           "counts": {a: {"success": int(sum(vec(a, "success"))), "fell": int(sum(vec(a, "fell"))),
                          "chunks_intervened": round(float(np.mean(vec(a, "chunks_intervened"))), 2),
                          "edit_mm_per_episode": round(float(np.mean(vec(a, "edit_mm_total"))), 1)} for a in V}, "pairs": {}}
    for a, b in (("k1irr", "irr"), ("k1fx", "fx"), ("k1uni", "uni"), ("k1irr", "policy"), ("k1fx", "policy"), ("k1uni", "policy")):
        if a in V and b in V:
            out["pairs"][f"{a}_vs_{b}"] = {k: paired(vec(a, k), vec(b, k)) for k in ("fell", "success")}
    P = out["pairs"]; ni = lambda p: bool(p["fell"]["upper95_pp"] < 3 and p["success"]["lower95_pp"] > -5)
    for h, pr in (("H1", "k1irr_vs_irr"), ("H2", "k1fx_vs_fx"), ("H3", "k1uni_vs_uni")):
        out[h] = ni(P[pr]) if pr in P else "not run"
    (ROOT / "results/edge/kone1_stage2_result.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
    for h in ("H1", "H2", "H3"):
        print(f"{h}={out[h] if isinstance(out[h], str) else int(out[h])}")


if __name__ == "__main__":
    main()
