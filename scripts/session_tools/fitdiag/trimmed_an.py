"""Trimmed Reptile test analysis (pnp_protocol wm_learner."trimmed test (amendment)"): parse trimmed.log, table per layout, apply the rule.
usage: python3 trimmed_an.py <trimmed.log> [out.json]"""
import json
import re
import sys

import numpy as np

log = open(sys.argv[1]).read().splitlines(); R = {}; cur = None
for ln in log:
    m = re.match(r"\[.*\] falls \+ fit (\S+) (\S+)\.pt$", ln)
    if m:
        L, mod = m.groups(); mm = re.match(r"ad_\S+?_(meta|v3)_e(\d+)_s\d+$", mod)
        key = ("meta" if "meta" in mod else "?", 0) if not mm else (mm.group(1), int(mm.group(2)))
        cur = R.setdefault(L, {}).setdefault(f"{key[0]}_e{key[1]}", {}); continue
    if cur is None:
        continue
    if ln.startswith("v3 ") and "_held.npz {" in ln:
        cur["falls_deg"] = json.loads(ln[ln.index("{"):])["mean_pred_tilt_deg"]
    elif ln.startswith("{") and "_held" in ln:
        f = list(json.loads(ln).values())[0]
        cur.update(recall=f["recall_failures"], fa=f["false_alarm_of_predicted_fail"], auc=f["mixed_rank_auc"])
out = {"per layout": R}
for e in sorted({int(k.split("_e")[1]) for L in R.values() for k in L if k.startswith("v3_")}):
    dr = [R[L][f"meta_e{e}"]["recall"] - R[L][f"v3_e{e}"]["recall"] for L in R if f"meta_e{e}" in R[L] and f"v3_e{e}" in R[L]]
    df = [R[L][f"meta_e{e}"]["fa"] - R[L][f"v3_e{e}"]["fa"] for L in R if f"meta_e{e}" in R[L] and f"v3_e{e}" in R[L]]
    da = [R[L][f"meta_e{e}"]["auc"] - R[L][f"v3_e{e}"]["auc"] for L in R if f"meta_e{e}" in R[L] and f"v3_e{e}" in R[L]]
    out[f"{e} episodes"] = {"layouts": len(dr), "median recall diff (meta - v3)": round(float(np.median(dr)), 3), "median false-alarm diff": round(float(np.median(df)), 3),
                            "median rank-AUC diff": round(float(np.median(da)), 3), "meta higher recall on": int(sum(d > 0 for d in dr))}
e10, e50 = out.get("10 episodes"), out.get("50 episodes")
if e10 and e50:
    win = all(x["median recall diff (meta - v3)"] >= 0.05 and x["median false-alarm diff"] <= 0.05 for x in (e10, e50)) and e10["meta higher recall on"] >= 6
    out["rule: meta start wins offline"] = bool(win)
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(json.dumps(out, indent=1))
