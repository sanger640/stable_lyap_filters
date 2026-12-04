import json, sys, numpy as np
from scipy.stats import binomtest
sys.path.insert(0, 'eval'); from rss_analyze import v2
R = "results/pnp/vary/state/rollouts/"
def load(t): return {(r["config"], r["ep"]): r for r in map(json.loads, open(R + t + ".jsonl"))}
out = {}
for st in ("fresh", "clut"):
    H = load(f"sm_{st}_chunk")
    for tag in (f"sm_{st}_policy", f"sm_{st}_chunk", f"smA_{st}", f"smAB_{st}"):
        X = load(tag); ks = sorted(set(X) & set(H))
        fx = np.array([v2(X[k]) for k in ks]); fh = np.array([v2(H[k]) for k in ks])
        fix, cau = int((fh & ~fx).sum()), int((~fh & fx).sum())
        g = lambda f: np.array([X[k]["smooth"][f] for k in ks])
        j, jk, sp, pa = g("max_cmd_jump_mm"), g("rms_jerk"), g("peak_speed"), g("path_m")
        ed = [X[k]["log"] and sum(1 for c in X[k]["log"] if any(ch.get("edited") for ch in c["checks"])) for k in ks]
        d = dict(n=len(ks), fail=int(fx.sum()), success=int(sum(X[k]["success"] for k in ks)), fixed_vs_headline=fix, caused_vs_headline=cau,
                 p=round(float(binomtest(fix, fix + cau).pvalue), 4) if fix + cau else 1,
                 jump_med=float(np.median(j)), jump_p90=float(np.percentile(j, 90)), jerk_med=round(float(np.median(jk)), 2), jerk_p90=round(float(np.percentile(jk, 90)), 2),
                 peak_speed_p90=round(float(np.percentile(sp, 90)), 3), path_med=round(float(np.median(pa)), 3), edited_chunks=round(float(np.mean(ed)), 2))
        out[tag] = d; print(tag, d)
json.dump(out, open(sys.argv[1], "w"), indent=1)
