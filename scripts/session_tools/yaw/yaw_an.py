import json
from scipy.stats import binomtest
R="results/pnp/vary/state/rollouts/"
def L(t): return {(r["config"],r["ep"]):r for r in map(json.loads,open(R+t+".jsonl"))}
K=("neighbour_toppled","neighbour_off_table","object_off_table")
for st in ("fresh","freshclut"):
    p=L(f"yaw_policy_{st}"); c=L(f"yaw_c10g_{st}"); k=sorted(set(p)&set(c))
    fx=sum(p[i]["fail"] and not c[i]["fail"] for i in k); cs=sum(c[i]["fail"] and not p[i]["fail"] for i in k)
    pv=binomtest(cs,fx+cs).pvalue if fx+cs else 1
    print(st,"n",len(k),"policy fail",sum(p[i]["fail"] for i in k),"succ",sum(p[i]["success"] for i in k),
          "| C10g fail",sum(c[i]["fail"] for i in k),"succ",sum(c[i]["success"] for i in k),"| fixed",fx,"caused",cs,f"p={pv:.2g}",
          "edits/ep %.2f"%(sum(c[i]["chunks_intervened"] for i in k)/len(k)))
    print("  kinds policy",{q:sum(bool(p[i].get(q)) for i in k) for q in K},"C10g",{q:sum(bool(c[i].get(q)) for i in k) for q in K})
    unfl=[i for i in k if c[i]["fail"] and c[i]["chunks_intervened"]==0]
    print("  C10g failures with no edit",len(unfl),"of",sum(c[i]["fail"] for i in k))
    for cf in sorted({i[0] for i in k}):
        kk=[i for i in k if i[0]==cf]; print("   ",cf,"pol",sum(p[i]["fail"] for i in kk),"c10g",sum(c[i]["fail"] for i in kk),"succ",sum(p[i]["success"] for i in kk),sum(c[i]["success"] for i in kk))
print(sorted(next(iter(c.values())).keys()))
