"""ICWM v2 Stage B analysis: registered bars (pnp_protocol in_context_wm_v2 'stage B draft v2 (after stage A)' + 'stage B implementation').
usage: python3 stageB_an.py <stage B dir>"""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1]); E = json.loads((O / "evalb.json").read_text())
g = lambda arm, mode, k: E[arm][mode][k]
tr, nm = g("none_true", "none", "median"), g("none_nom", "none", "median")
rt, rn = g("none_true", "none", "recall"), g("none_nom", "none", "recall"); fn = g("none_nom", "none", "false alarms")
out = {"held-out (random physics)": {"none_true": E["none_true"]["none"], "none_nom": E["none_nom"]["none"]}}
for a in ("retrieval_nom", "summary_nom"):
    out["held-out (random physics)"][a] = {m: {k: v for k, v in E[a][m].items() if not k.startswith("per scene")} for m in E[a] if m != "probe"}
    out["held-out (random physics)"][a]["probe"] = E[a]["probe"]
for k in out["held-out (random physics)"]:
    for m in list(out["held-out (random physics)"][k]):
        if isinstance(out["held-out (random physics)"][k][m], dict):
            out["held-out (random physics)"][k][m].pop("per scene (scene, fails, caught, alarms)", None)
bars = {}
bars["B0 physics matters (nom >= +10% loss or true recall >= nom + 0.05)"] = bool((nm - tr) / tr >= 0.10 or (rt is not None and rn is not None and rt - rn >= 0.05))


def b1(a):
    mt, rc, fa = g(a, "matched", "median"), g(a, "matched", "recall"), g(a, "matched", "false alarms")
    lg = (nm - mt) / (nm - tr) if nm > tr else None
    if rt - rn > 0.02:
        rg = (rc - rn) / (rt - rn); rok = rg >= 0.5
    else:
        rg = None; rok = rc >= rn - 0.02
    return {"loss gap closed": None if lg is None else round(lg, 3), "recall gap closed": None if rg is None else round(rg, 3),
            "false alarms vs nominal": [fa, fn], "pass": bool(lg is not None and lg >= 0.5 and rok and fa is not None and fn is not None and fa <= fn + 0.05)}


def b2(a):
    mt, sh = g(a, "matched", "median"), g(a, "shuffled", "median")
    keep = (nm - sh) / (nm - mt) if nm > mt else None
    pm = {s: (f, c) for s, f, c, _ in E[a]["matched"]["per scene (scene, fails, caught, alarms)"]}
    ps = {s: (f, c) for s, f, c, _ in E[a]["shuffled"]["per scene (scene, fails, caught, alarms)"]}
    cmp = [(pm[s][1] / pm[s][0], ps[s][1] / ps[s][0]) for s in pm if s in ps and pm[s][0] > 0]
    dif = [(x, y) for x, y in cmp if x != y]; win = sum(x > y for x, y in dif)
    share = win / len(dif) if dif else None
    return {"shuffled keeps share of matched loss gain": None if keep is None else round(keep, 3),
            "scenes matched recall > shuffled (of scenes with a failure and a difference)": f"{win} of {len(dif)}",
            "pass": bool(keep is not None and keep <= 0.5 and share is not None and share >= 0.6)}


S = {}
for ln in (O / "stageB.log").read_text().splitlines():
    if ln.startswith("SITEFIT ") and "{" in ln:
        _, L, a = ln.split()[:3]; d = list(json.loads(ln[ln.index("{"):]).values())[0]
        S.setdefault(a, {})[L] = (d["recall_failures"], d["false_alarm_of_predicted_fail"] if d["false_alarm_of_predicted_fail"] is not None else 0.0)
site = {a: {"layouts": len(v), "mean recall": round(float(np.mean([r for r, _ in v.values()])), 3),
            "mean false alarms": round(float(np.mean([f for _, f in v.values()])), 3)} for a, v in S.items()}
out["site, nominal physics (9 layouts, 10-episode context)"] = site


def b3(a):
    s, n = site.get(a), site.get("none_nom")
    return {"pass": bool(s and n and s["mean recall"] >= n["mean recall"] - 0.03 and s["mean false alarms"] <= n["mean false alarms"] + 0.05)}


for a in ("retrieval_nom", "summary_nom"):
    tag = "primary" if a == "retrieval_nom" else "secondary"
    bars[f"B1 {a} ({tag}) context recovers physics"] = b1(a)
    bars[f"B2 {a} scene-specific"] = b2(a)
    bars[f"B3 {a} no regression at nominal physics"] = b3(a)
ok = lambda a: bars[f"B1 {a} ({'primary' if a == 'retrieval_nom' else 'secondary'}) context recovers physics"]["pass"] and bars[f"B2 {a} scene-specific"]["pass"] and bars[f"B3 {a} no regression at nominal physics"]["pass"]
bars["go to stage C (B0 and, for one context arm, B1-B3)"] = bool(bars["B0 physics matters (nom >= +10% loss or true recall >= nom + 0.05)"] and (ok("retrieval_nom") or ok("summary_nom")))
out["bars"] = bars
print(json.dumps(out, indent=1))
