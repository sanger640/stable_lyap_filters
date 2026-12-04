import json, sys
import numpy as np
sys.path.insert(0,"eval"); from rss_analyze import v2
from scipy.stats import binomtest
R="results/pnp/vary/state/rollouts/"
def L(t): return {(r["config"],r["ep"]):r for r in map(json.loads,open(R+t+".jsonl"))}
CL={"fresh":["c000","c001","c002","c003","c004"],"freshclut":None}
def th0(cfgs,c,e):
    rng=np.random.default_rng([20261129,92,cfgs.index(c),int(e)]); rng.uniform(0,np.pi); return abs(rng.uniform(-30,30))
out={}
for st,ctl in (("fresh","tiltD_policy_s230"),("freshclut","tiltD_policy_s230clut")):
    p=L(f"combo_policy_{st}"); c=L(f"combo_c10g_{st}"); q=L(ctl); k=sorted(set(p)&set(c))
    cfgs=sorted({i[0] for i in k})
    fp={i:v2(p[i]) for i in k}; fc={i:v2(c[i]) for i in k}
    fx=sum(fp[i] and not fc[i] for i in k); cs=sum(fc[i] and not fp[i] for i in k); pv=binomtest(fx,fx+cs).pvalue
    FL=lambda ch: "ibe_wrong" in ch
    nf=[i for i in k if fc[i] and not any(FL(ch) or ch.get("lost") for cc in c[i]["log"] for ch in cc["checks"])]
    seen=[i for i in k if fc[i] and any(FL(ch) and ch["ibe_wrong"]>0 for cc in c[i]["log"] for ch in cc["checks"])]
    kq=sorted(set(q)&set(p)); fq={i:v2(q[i]) for i in kq}
    add=sum(fp[i] and not fq[i] for i in kq); rem=sum(fq[i] and not fp[i] for i in kq)
    d=dict(n=len(k),policy_fail=sum(fp.values()),policy_succ=sum(p[i]["success"] for i in k),c10g_fail=sum(fc.values()),c10g_succ=sum(c[i]["success"] for i in k),
           fixed=fx,caused=cs,p=float(f"{pv:.2g}"),never_flagged=len(nf),copies_saw_failure=len(seen),
           edited_chunks_per_ep=round(sum(c[i]["chunks_intervened"] for i in k)/len(k),2),
           per_layout={cf:[sum(fp[i] for i in k if i[0]==cf),sum(fc[i] for i in k if i[0]==cf)] for cf in cfgs},
           never_flagged_eps=[f"{a}:{b}" for a,b in nf],
           vs_position_tilt_same_seeds=dict(n=len(kq),position_fail=sum(fq.values()),clock_fail=sum(fp[i] for i in kq),position_succ=sum(q[i]["success"] for i in kq),
               clock_succ=sum(p[i]["success"] for i in kq),added=add,removed=rem,p=float(f"{binomtest(add,add+rem).pvalue:.2g}") if add+rem else None))
    bins={}
    for lo,hi in ((0,10),(10,20),(20,30)):
        b=[i for i in k if lo<=th0(cfgs,*i)<hi]
        bins[f"{lo}-{hi}"]=dict(n=len(b),policy_pct=round(100*sum(fp[i] for i in b)/len(b)),c10g_pct=round(100*sum(fc[i] for i in b)/len(b)))
    d["by_theta0_pct_fail"]=bins
    out[st]=d; print(st,json.dumps(d))
json.dump(out,open("results/pnp/combo_result.json","w"),indent=1)
