"""ICWM v2 Stage A analysis: the registered bars (pnp_protocol in_context_wm_v2 'stage A bars'). usage: python3 stageA_an.py <stage A dir>"""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1]); E = json.loads((O / "evala.json").read_text())
med = lambda arm, key: E[arm][key]["median"]
vis, hid = med("none_vis", "no context"), med("none_hid", "no context"); gap = hid - vis
out = {"held-out median loss": {"visible (v3, descriptors)": vis, "hidden, no context": hid}}
for a in ("summary_hid", "retrieval_hid"):
    for k in ("ctx10_K64", "ctx10_K256", "no context"):
        out["held-out median loss"][f"{a} {k}"] = med(a, k)
closed = {a: round((hid - med(a, "ctx10_K64")) / gap, 3) if gap > 0 else None for a in ("summary_hid", "retrieval_hid")}
out["gap closed (ctx10_K64)"] = closed
S = {}
for ln in (O / "stageA.log").read_text().splitlines():
    if ln.startswith("SITEFIT ") and "{" in ln:
        _, L, a, k = ln.split()[:4]; d = list(json.loads(ln[ln.index("{"):]).values())[0]
        S.setdefault(f"{a} {k}", {})[L] = (d["recall_failures"], d["false_alarm_of_predicted_fail"])
site = {key: {"layouts": len(v), "mean recall": round(float(np.mean([r for r, _ in v.values()])), 3),
              "mean false alarms": round(float(np.mean([f for _, f in v.values()])), 3)} for key, v in S.items()}
out["site offline (mean over layouts)"] = site
bars = {"A0 hiding costs >= 10% (median loss)": bool(gap >= 0.10 * vis)}
r0, f0 = site.get("none_hid K64", {}).get("mean recall"), site.get("none_hid K64", {}).get("mean false alarms")
for a in ("summary_hid", "retrieval_hid"):
    s = site.get(f"{a} K64", {})
    bars[f"A1 {a}: gap closed >= 0.5 and recall >= hidden + 0.05, false alarms <= +0.05"] = bool(
        closed[a] is not None and closed[a] >= 0.5 and r0 is not None and s and s["mean recall"] >= r0 + 0.05 and s["mean false alarms"] <= f0 + 0.05)
r64, r640 = site.get("retrieval_hid K64", {}).get("mean recall"), site.get("retrieval_hid K640", {}).get("mean recall")
bars["A2 retrieval beats summary (gap closed +0.20, or recall 180 eps K640 - 10 eps K64 >= 0.03)"] = bool(
    (closed["retrieval_hid"] is not None and closed["summary_hid"] is not None and closed["retrieval_hid"] - closed["summary_hid"] >= 0.20)
    or (r64 is not None and r640 is not None and r640 - r64 >= 0.03))
out["bars"] = bars
print(json.dumps(out, indent=1))
