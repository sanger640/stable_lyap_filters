"""diagnostic 2 analysis: physcheck/<L>.jsonl -> per condition: verdict flips vs nominal (any copy fails), mean |change in failing copies|,
over all decisions and over 'contact' decisions (nominal or the condition has >= 1 failing copy); noise floor = nominal_b"""
import json, sys, glob
import numpy as np
rows = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")) for l in open(f)]
conds = [k for k in rows[0] if k not in ("layout", "seed", "decision")]
nom = np.array([r["nominal"] for r in rows]); out = {"decisions": len(rows), "layouts": sorted({r["layout"] for r in rows}),
       "nominal: decisions with >= 1 failing copy": int((nom > 0).sum()), "conditions": {}}
for c in conds:
    x = np.array([r[c] for r in rows]); act = (nom > 0) | (x > 0); flip = (nom > 0) != (x > 0)
    out["conditions"][c] = {"verdict flips": int(flip.sum()), "flip share (all)": round(float(flip.mean()), 4),
                            "flip share (contact decisions)": round(float(flip[act].mean()), 4) if act.any() else None,
                            "mean |d failing copies| (contact)": round(float(np.abs(x - nom)[act].mean()), 3) if act.any() else None,
                            "failing copies total": int(x.sum()), "more / fewer failing": [int((x > nom).sum()), int((x < nom).sum())]}
fl = out["conditions"]["nominal_b"]["flip share (all)"]
out["above noise floor (flip share minus nominal_b's)"] = {c: round(v["flip share (all)"] - fl, 4) for c, v in out["conditions"].items()}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out["above noise floor (flip share minus nominal_b's)"]))
