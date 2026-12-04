"""Analysis of the edit-search diagnostic (pnp_protocol state_filter_v2.wm_gso.edit_search_diagnostic).
usage: python3 dg_an.py <tag> [<tag> ...] [--out file.json]     e.g. dg_t3 dg_h05 dg_k05"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path("/home/corey/wksp/stable_lyap_filters/results/pnp/vary/state/rollouts")


def stats(groups):
    out = {}
    for name, rows in groups.items():
        if not rows:
            out[name] = {"n": 0}; continue
        a = np.array(rows, float); wm, sm = a[:, 0], a[:, 1]; z = wm == 0
        out[name] = {"n": len(a), "model 0 of 8": int(z.sum()),
                     "wrong-safe P(sim >= 1 | model 0)": round(float((sm[z] > 0).mean()), 3) if z.any() else None,
                     "mean model count": round(float(wm.mean()), 2), "mean simulator count": round(float(sm.mean()), 2),
                     "bias mean(sim - model)": round(float((sm - wm).mean()), 2),
                     "simulator 0 of 8 share": round(float((sm == 0).mean()), 3)}
    return out


def main(tags, out=None):
    res = {}; allg = {"chosen": [], "other tried": [], "random same size": []}; paired = []
    for tag in tags + ["pooled"]:
        if tag == "pooled":
            g = allg
        else:
            rows = [json.loads(l) for l in open(R / f"{tag}.jsonl")]
            ed = [c for r in rows for x in r["log"] for c in x["checks"] if "dg_tried" in c]
            g = {"chosen": [t[:2] for c in ed for t in c["dg_tried"] if t[2]],
                 "other tried": [t[:2] for c in ed for t in c["dg_tried"] if not t[2]],
                 "random same size": [t for c in ed for t in c["dg_rand"]]}
            for k in allg:
                allg[k] += g[k]
            for c in ed:                                   # per edit: chosen's simulator count vs the mean of its random same-size offsets
                ch = [t for t in c["dg_tried"] if t[2]]
                if ch and c["dg_rand"]:
                    paired.append((ch[0][1], float(np.mean([t[1] for t in c["dg_rand"]])), ch[0][0], float(np.mean([t[0] for t in c["dg_rand"]]))))
        res[tag] = stats(g)
        if tag != "pooled":
            res[tag]["edits"] = len(ed); res[tag]["episodes"] = len(rows)
    p = np.array(paired)
    if len(p):
        d = p[:, 0] - p[:, 1]
        res["chosen vs random, same edit (simulator count)"] = {"edits": len(p), "chosen mean": round(float(p[:, 0].mean()), 2), "random mean": round(float(p[:, 1].mean()), 2),
                                                               "chosen better / equal / worse": [int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())]}
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]; o = None
    if "--out" in a:
        i = a.index("--out"); o = a[i + 1]; a = a[:i] + a[i + 2:]
    main(a, o)
