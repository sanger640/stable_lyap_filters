"""PNP5 stage 1 analysis (results/pnp/pnp_protocol.json stage1): the paired closed-loop test (statistics of
eval/pour_analysis.paired: exact McNemar, one-sided 95% normal bounds on the paired difference) per configuration and pooled,
at 1x (G1 / G2) and 2x (reported), with the gates and wall times collected -> results/pnp/stage1_result.json
usage: python3 eval/pnp_analysis.py"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
RES = Path(os.environ.get("PNP_RESULTS", ROOT / "results/pnp"))
RUNS = RES / "rollouts"
CONFIGS = "ABCDE"
KINDS = ("neighbour_toppled", "neighbour_off_table", "object_off_table")
PHASES = ("approach", "grasp", "lift", "carry", "lower", "release", "retreat", "done")


def rows(tag):
    p = RUNS / f"{tag}.jsonl"
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def compare(E, F, keys):
    from pour_analysis import paired
    vec = lambda R, k: [int(R[e][k]) for e in keys]; n = len(keys)
    fail, succ = paired(vec(F, "fail"), vec(E, "fail")), paired(vec(F, "success"), vec(E, "success"))
    ed = [F[e] for e in keys]; chunks = [x for r in ed for x in r["log"]]
    return {"episodes": n,
            "expert": {"success": sum(vec(E, "success")), "fail": sum(vec(E, "fail")), **{k: sum(vec(E, k)) for k in KINDS},
                       "chunks_mean": round(float(np.mean([E[e]["chunks"] for e in keys])), 2)},
            "filter": {"success": sum(vec(F, "success")), "fail": sum(vec(F, "fail")), **{k: sum(vec(F, k)) for k in KINDS},
                       "chunks_mean": round(float(np.mean([r["chunks"] for r in ed])), 2), "released": sum(vec(F, "released"))},
            "fail_filter_vs_expert": fail, "success_filter_vs_expert": succ,
            "failures_prevented": fail["b_only"], "new_failures_caused": fail["a_only"],
            "G1_fewer_failures_p_lt_0.05": bool(fail["p_one_sided_a_fewer"] < 0.05), "G2_success_lower95_gt_-5pp": bool(succ["lower95_pp"] > -5),
            "edits": {"episodes_with_an_edit": sum(r["chunks_intervened"] > 0 for r in ed), "edited_chunks_per_episode": round(float(np.mean([r["chunks_intervened"] for r in ed])), 3),
                      "edit_mm_per_episode": round(float(np.mean([r["edit_mm_total"] for r in ed])), 2), "safety_actor_overrides_per_episode": round(float(np.mean([r["overrides"] for r in ed])), 3),
                      "edited_chunks_by_phase": {ph: sum(x["intervened"] and x["phase"] == ph for x in chunks) for ph in PHASES},
                      "chunks_by_phase": {ph: sum(x["phase"] == ph for x in chunks) for ph in PHASES},
                      "seconds_per_episode": round(float(np.mean([r["seconds"] for r in ed])), 2)}}


def test(sfx):
    E, F = rows(f"test_expert{sfx}"), rows(f"test_filter{sfx}")
    if not E or not F:
        return "not run"
    keys = sorted(set(E) & set(F))
    return {"pooled": compare(E, F, keys), "per_config": {c: compare(E, F, [k for k in keys if k[0] == c]) for c in CONFIGS if any(k[0] == c for k in keys)}}


def walls():
    """seconds per chain step: its .start stamp to its .done marker (scripts/run_pnp1.sh)"""
    out = {}
    for d in sorted((RES / "s1").glob("*.done")):
        st = d.with_suffix(".start")
        if st.exists():
            out[d.stem] = round(d.stat().st_mtime - float(st.read_text()))
    return out


def main():
    out = {"protocol": "results/pnp/pnp_protocol.json stage1", "gates": {"W (blocking)": load("wgate.json"), "W_fork": load("wfork.json"), "M": load("mgate.json"), "V": load("vgate.json")},
           "labels": load("irr_thr.json"), "calibration": load("calib.json"), "test_1x": test(""), "test_2x (reported)": test("_2x"), "wall_s": walls()}
    t = out["test_1x"]
    out["G1"] = t["pooled"]["G1_fewer_failures_p_lt_0.05"] if isinstance(t, dict) else "not run"
    out["G2"] = t["pooled"]["G2_success_lower95_gt_-5pp"] if isinstance(t, dict) else "not run"
    (RES / "stage1_result.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("gates", "labels", "calibration")}, indent=1))
    for h in ("G1", "G2"):
        print(f"{h}={out[h] if isinstance(out[h], str) else int(out[h])}")


if __name__ == "__main__":
    main()
