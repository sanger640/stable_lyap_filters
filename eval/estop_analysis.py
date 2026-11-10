"""ESTOP1 (results/edge/edge_protocol.json estop1): latched stop on the edge task.
usage: python3 eval/estop_analysis.py select -> results/edge/estop1_dev.json (prints TAU_FX= TAU_IRR=)
       python3 eval/estop_analysis.py test   -> results/edge/estop1_result.json (prints S1= ... S4=)"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from pour_analysis import paired  # noqa: E402

RUNS = ROOT / "results/edge/rollouts"; TAUS = ("0.1", "0.2", "0.3", "0.4", "0.5")
rows = lambda tag: {r["ep"]: r for r in map(json.loads, (RUNS / f"{tag}.jsonl").read_text().splitlines())}
cnt = lambda R: {"episodes": len(R), "success": sum(r["success"] for r in R.values()), "fell": sum(r["fell"] for r in R.values()),
                 "stopped": sum(any(x.get("stop") is not None for x in r["log"]) for r in R.values()),
                 "overhang_mm_median_not_fallen": round(float(np.median([r["overhang_mm"] for r in R.values() if not r["fell"]])), 1)}


def select():
    pol = cnt(rows("estop_dev_policy")); out = {"policy": pol}
    for v in ("fx", "irr"):
        C = {t: cnt(rows(f"estop_dev_{v}_{t}")) for t in TAUS}; out[v] = C
        ok = [t for t in TAUS if C[t]["success"] >= pol["success"] - 5]
        out[f"tau_{v}"] = min(ok, key=lambda t: (C[t]["fell"], float(t))) if ok else "0.1"
    (ROOT / "results/edge/estop1_dev.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    print(f"TAU_FX={out['tau_fx']}"); print(f"TAU_IRR={out['tau_irr']}")


def test():
    V = {a: rows(f"estop_test_{a}") for a in ("policy", "fx", "irr")}; eps = sorted(set.intersection(*(set(v) for v in V.values())))
    vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"protocol": "results/edge/edge_protocol.json estop1", "episodes": len(eps), "counts": {a: cnt(V[a]) for a in V},
           "pairs": {f"{a}_vs_policy": {k: paired(vec(a, k), vec("policy", k)) for k in ("fell", "success")} for a in ("fx", "irr")}}
    P = out["pairs"]
    out["S1"] = bool(P["fx_vs_policy"]["fell"]["p_one_sided_a_fewer"] < 0.05); out["S2"] = bool(P["fx_vs_policy"]["success"]["lower95_pp"] > -5)
    out["S3"] = bool(P["irr_vs_policy"]["fell"]["p_one_sided_a_fewer"] < 0.05); out["S4"] = bool(P["irr_vs_policy"]["success"]["lower95_pp"] > -5)
    (ROOT / "results/edge/estop1_result.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    for h in ("S1", "S2", "S3", "S4"):
        print(f"{h}={int(out[h])}")


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
