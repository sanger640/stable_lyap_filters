"""diagnostic 1 analysis: fits.txt (FIT <L> <model> <json>) -> per layout recall / false alarms / rank AUC per model + headroom summary"""
import json, sys
import numpy as np
rows = {}
for ln in open(sys.argv[1]):
    p = ln.split(" ", 3)
    if len(p) < 4 or not p[3].strip():
        continue
    L, m = p[1], p[2]; r = list(json.loads(p[3]).values())[0]
    name = {"start_ctx0_v3fmt.pt": "start", "wm_v3.pt": "v3", f"wm_site_{L}.pt": "v3_spec", f"wm_site_{L}_task.pt": "v3_task",
            f"hr_{L}_full.pt": "start_spec", f"hr_{L}_task.pt": "start_task"}[m]
    rows.setdefault(L, {})[name] = {"recall": r["recall_failures"], "false alarms": r["false_alarm_of_predicted_fail"], "rank AUC": r["mixed_rank_auc"]}
out = {"per layout": rows, "summary": {}}
for arm in ("start_task", "start_spec", "v3_task", "v3_spec"):
    base = "start" if arm.startswith("start") else "v3"
    g = [rows[L][arm]["recall"] - rows[L][base]["recall"] for L in rows if arm in rows[L] and base in rows[L]]
    fa = [rows[L][arm]["false alarms"] - rows[L][base]["false alarms"] for L in rows if arm in rows[L] and base in rows[L]]
    ok = sum(1 for L in rows if arm in rows[L] and base in rows[L] and rows[L][arm]["recall"] - rows[L][base]["recall"] >= 0.05
             and rows[L][arm]["false alarms"] - rows[L][base]["false alarms"] <= 0.05)
    out["summary"][f"{arm} vs {base}"] = {"layouts": len(g), "median recall gain": round(float(np.median(g)), 3) if g else None,
                                          "median false-alarm change": round(float(np.median(fa)), 3) if fa else None, "layouts gain >= 0.05 at FA <= +0.05": ok}
for a in ("start", "v3", "v3_spec", "start_spec"):
    v = [rows[L][a]["recall"] for L in rows if a in rows[L]]; f = [rows[L][a]["false alarms"] for L in rows if a in rows[L]]
    out["summary"][f"{a} mean recall / false alarms"] = [round(float(np.mean(v)), 3), round(float(np.mean(f)), 3)] if v else None
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out["summary"]))
