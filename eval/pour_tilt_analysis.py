"""POUR stage2_tilt (results/pour/pour_protocol.json stage2_tilt): the tilt-aware filters vs the policy and vs the xyz-only
filters of stage2_irr, paired on test episodes 55000-55599 (eval/pour_analysis.paired statistics).
usage: python3 eval/pour_tilt_analysis.py -> results/pour/stage2_tilt_result.json (prints T1= ... T4=)"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from pour_analysis import paired  # noqa: E402

RUNS = ROOT / "results/pour/rollouts"
ARMS = {"policy": "test_policy", "fx": "test_fx", "irr": "test_irr", "tfx": "test_tfx", "tirr": "test_tirr"}


def main():
    V = {a: {r["ep"]: r for r in map(json.loads, (RUNS / f"{t}.jsonl").read_text().splitlines())} for a, t in ARMS.items() if (RUNS / f"{t}.jsonl").exists()}
    eps = sorted(set.intersection(*(set(v) for v in V.values())))
    vec = lambda a, k: [V[a][e][k] for e in eps]
    out = {"protocol": "results/pour/pour_protocol.json stage2_tilt", "episodes": len(eps), "not_run": [a for a in ARMS if a not in V],
           "counts": {a: {"success": int(sum(vec(a, "success"))), "spill": int(sum(vec(a, "spill"))), "mean_spilled": round(float(np.mean(vec(a, "spilled"))), 3),
                          "chunks_intervened": round(float(np.mean(vec(a, "chunks_intervened"))), 2), "edit_mm_per_episode": round(float(np.mean(vec(a, "edit_mm_total"))), 1),
                          "tilt_edit_per_episode": round(float(np.mean([sum(x.get("edit_d4", 0.0) for x in V[a][e]["log"]) for e in eps])), 3),
                          "chunks": round(float(np.mean(vec(a, "chunks"))), 1)} for a in V}, "pairs": {}}
    for a, b in (("tfx", "policy"), ("tirr", "policy"), ("tfx", "fx"), ("tirr", "irr")):
        if a in V and b in V:
            out["pairs"][f"{a}_vs_{b}"] = {k: paired(vec(a, k), vec(b, k)) for k in ("spill", "success")}
    P = out["pairs"]
    for h, pr, f in (("T1", "tfx_vs_policy", lambda p: p["spill"]["p_one_sided_a_fewer"] < 0.05), ("T2", "tfx_vs_policy", lambda p: p["success"]["lower95_pp"] > -5),
                     ("T3", "tirr_vs_policy", lambda p: p["spill"]["p_one_sided_a_fewer"] < 0.05), ("T4", "tirr_vs_policy", lambda p: p["success"]["lower95_pp"] > -5)):
        out[h] = bool(f(P[pr])) if pr in P else "not run"
    (ROOT / "results/pour/stage2_tilt_result.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
    for h in ("T1", "T2", "T3", "T4"):
        print(f"{h}={out[h] if isinstance(out[h], str) else int(out[h])}")


if __name__ == "__main__":
    main()
