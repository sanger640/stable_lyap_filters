"""Stage A shuffled-context control analysis (descriptive; registered reading in pnp_protocol in_context_wm_v2 'stage A amendment: shuffled-context control').
usage: python3 stageA_shuf_an.py <stage A dir>"""
import json
import sys
from pathlib import Path

import numpy as np

O = Path(sys.argv[1]); E = json.loads((O / "evala.json").read_text()); X = json.loads((O / "evala_shuf.json").read_text())
out = {"donor with the same existing objects": f'{X["donor with the same existing objects"]} of {X["scenes"]}', "held-out median loss": {}}
for a in ("summary_hid", "retrieval_hid"):
    if a not in X:
        continue
    r = X[a]; h = {}
    for k in ("ctx10_K64", "ctx10_K256"):
        mt, sh = r[f"{k} matched"]["median"], r[f"{k} shuffled"]["median"]
        h[k] = {"matched": mt, "shuffled": sh, "evala matched (check)": E[a][k]["median"], "shuffled - matched": round(sh - mt, 4)}
    h["no context"] = r["no context"]["median"]
    k = h["ctx10_K64"]; ctx_gain = h["no context"] - k["matched"]
    h["share of the context gain that needs THIS scene's context"] = round((k["shuffled"] - k["matched"]) / ctx_gain, 3) if ctx_gain > 0 else None
    out["held-out median loss"][a] = h


def site(prefix, path):
    S = {}
    for ln in path.read_text().splitlines():
        if ln.startswith(prefix) and "{" in ln:
            p = ln.split(); d = list(json.loads(ln[ln.index("{"):]).values())[0]
            S.setdefault(p[2] + (" " + p[3] if prefix == "SITEFIT " else ""), {})[p[1]] = (d["recall_failures"], d["false_alarm_of_predicted_fail"])
    return S


M = site("SITEFIT ", O / "stageA.log"); Sh = site("SHUFFIT ", O / "shuf.log"); sit = {}
for a in ("summary_hid", "retrieval_hid"):
    m, s, n = M.get(f"{a} K64", {}), Sh.get(a, {}), M.get("none_hid K64", {})
    Ls = sorted(set(m) & set(s))
    if not Ls:
        continue
    f = lambda D, i: round(float(np.mean([D[L][i] for L in Ls])), 3)
    sit[a] = {"layouts": len(Ls), "recall matched / shuffled / no context (none_hid)": [f(m, 0), f(s, 0), f(n, 0) if set(Ls) <= set(n) else None],
              "false alarms matched / shuffled / no context": [f(m, 1), f(s, 1), f(n, 1) if set(Ls) <= set(n) else None],
              "layouts where matched recall > shuffled": sum(m[L][0] > s[L][0] for L in Ls)}
out["site offline K64, 10 episodes (mean over layouts)"] = sit
print(json.dumps(out, indent=1))
