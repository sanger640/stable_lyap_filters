import json, sys
sys.path.insert(0,"eval"); from rss_analyze import v2
from scipy.stats import binomtest
R="results/pnp/vary/state/rollouts/"
def L(t): return {(r["config"],r["ep"]):r for r in map(json.loads,open(R+t+".jsonl"))}
out={}
for st in ("fresh","freshclut"):
    p=L(f"tiltD_policy_{st}"); c=L(f"tiltD_c10g_{st}"); k=sorted(set(p)&set(c))
    fp={i:v2(p[i]) for i in k}; fc={i:v2(c[i]) for i in k}
    fx=sum(fp[i] and not fc[i] for i in k); cs=sum(fc[i] and not fp[i] for i in k); pv=binomtest(fx,fx+cs).pvalue
    tilt_p=sum(p[i]["obj_tilt"]>=45 for i in k); tilt_c=sum(c[i]["obj_tilt"]>=45 for i in k)
    FL=lambda ch: "ibe_wrong" in ch
    nf=[i for i in k if fc[i] and not any(FL(ch) or ch.get("lost") for cc in c[i]["log"] for ch in cc["checks"])]
    lost=[i for i in k if fc[i] and i not in nf and not any(FL(ch) for cc in c[i]["log"] for ch in cc["checks"])]
    seen=[i for i in k if fc[i] and any(FL(ch) and ch["ibe_wrong"]>0 for cc in c[i]["log"] for ch in cc["checks"])]
    fl_noedit=[i for i in k if fc[i] and i not in nf and c[i]["chunks_intervened"]==0]
    rolls=sum(ch.get("n_roll",0) for i in k for cc in c[i]["log"] for ch in cc["checks"])/len(k)
    chk=[ch for i in k for cc in c[i]["log"] for ch in cc["checks"]]; flag=sum(FL(ch) for ch in chk)/len(chk)
    d=dict(n=len(k),policy_fail=sum(fp.values()),policy_succ=sum(p[i]["success"] for i in k),c10g_fail=sum(fc.values()),c10g_succ=sum(c[i]["success"] for i in k),
           fixed=fx,caused=cs,p=float(f"{pv:.2g}"),tilt45_policy=tilt_p,tilt45_c10g=tilt_c,never_flagged=len(nf),lost_only=len(lost),copies_saw_failure=len(seen),flagged_no_edit=len(fl_noedit),
           edited_chunks_per_ep=round(sum(c[i]["chunks_intervened"] for i in k)/len(k),2),rolls_per_ep=round(rolls),flag_rate=round(flag,3),
           per_layout={cf:[sum(fp[i] for i in k if i[0]==cf),sum(fc[i] for i in k if i[0]==cf)] for cf in sorted({i[0] for i in k})},
           never_flagged_eps=[f"{a}:{b}" for a,b in nf])
    out[st]=d; print(st,json.dumps(d))
json.dump(out,open("results/pnp/tiltD_result.json","w"),indent=1)
