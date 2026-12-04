"""Generalisation baseline analysis (pnp_protocol state_filter_v2.wm_gso.generalisation_test).
Per tier: v2 failures of policy / simulator copies / v3 / pg on the same (layout, seed) keys; R = (F_pol - F_wm) / (F_pol - F_sim);
fixed / caused vs the policy (per 100); shadow diagnostics of each world-model arm (first-look misses, accepted edits wrongly safe).
usage: python3 gen_an.py [out.json]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
from rss_analyze import v2  # noqa: E402

ROOT = Path("/home/corey/wksp/stable_lyap_filters/results/pnp")
D, C = ROOT / "vary/state/rollouts", ROOT / "rss_cluster"
TIERS = {
    "T0 A-E": {"policy": D / "td_fresh_policy", "sim": C / "rss_fresh_c10g", "v3": D / "wmi3_replay_wm_v3", "pg": D / "wmd4_replay_pglong", "end": D / "night_replay_end"},
    "T0 clutter": {"policy": D / "td_clut_policy", "sim": C / "rss_clut_c10g", "v3": D / "wmi3_replayclut_wm_v3", "pg": D / "wmd4_replayclut_pglong", "end": D / "night_replayclut_end"},
    "T1 held-out layouts": {"policy": C / "ho_policy", "sim": C / "ho_C10g", "v3": D / "gt_T1_v3", "pg": D / "gt_T1_pg", "end": D / "gt_T1_end"},
    "T2 held-out objects": {"policy": D / "gt_T2_policy", "sim": D / "gt_T2_c10g", "v3": D / "gt_T2_v3", "pg": D / "gt_T2_pg", "end": D / "gt_T2_end"},
}


def ld(p):
    p = Path(str(p) + ".jsonl")
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def shadow(rows):
    ch = [c for r in rows for x in r["log"] for c in x["checks"] if "sh_ms" in c]
    cl = [c for c in ch if "sh_k_policy" in c]; ed = [c for c in ch if "sh_k_out" in c]; z = [c for c in ed if c["wm_k_out"] == 0]
    return {"flagged checks": len(ch), "first look cleared": len(cl), "first look missed (simulator >= 1 of 8)": sum(c["sh_k_policy"] > 0 for c in cl),
            "edits": len(ed), "edits WM 0 of 8": len(z), "edits wrongly safe (simulator >= 1 of 8)": sum(c["sh_k_out"] > 0 for c in z),
            "edits making simulator count worse": sum(c["sh_k_out"] > c["sh_k_policy_cl"] for c in ed)}


out = {}
for t, arms in TIERS.items():
    A = {a: ld(p) for a, p in arms.items()}
    if any(v is None for v in A.values()):
        out[t] = {"missing": [a for a, v in A.items() if v is None]}; continue
    keys = sorted(set.intersection(*(set(v) for v in A.values())))
    F = {a: sum(v2(A[a][k]) for k in keys) for a in A}; n = len(keys); room = F["policy"] - F["sim"]
    res = {"episodes": n, "v2 failures": F}
    for a in ("sim", "v3", "pg", "end"):
        fixed = sum(v2(A["policy"][k]) and not v2(A[a][k]) for k in keys); caused = sum(v2(A[a][k]) and not v2(A["policy"][k]) for k in keys)
        res[a] = {"fixed": fixed, "caused": caused, "caused per 100": round(100 * caused / n, 1), "success": sum(A[a][k]["success"] for k in keys)}
        if a != "sim":
            res[a]["R"] = round((F["policy"] - F[a]) / room, 2) if room > 0 else None
            res[a]["shadow"] = shadow([A[a][k] for k in keys])
    out[t] = res
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
