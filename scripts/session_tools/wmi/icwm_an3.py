"""[icwm_an3: + plain = v3 trained on the 1,000 scenes with no context branch, plain-model control 2026-12-03] [icwm_an2: + ctx0 = codes-zeroed arm, amendment 2026-12-03 01:50] In-context world model test analysis (pnp_protocol state_filter_v2.wm_gso.in_context_wm, test + bars).
Per site layout (seeds 140000-140099): v2 failures of policy / simulator copies (c10g) / v3 / specialised / task-only / in-context arms
(context = first 10 / 50 / 180 task episodes); R = (F_pol - F_arm) / (F_pol - F_copies); caused vs the policy; success; shadow judgements.
Pooled R over the layouts present for every arm, and the registered bars: 180-episode context R >= task-only (0.49 pooled);
10-episode context clearly above v3 (0.30 pooled; 'clearly' read as a paired test over episodes, p < 0.05, see paired_p).
usage: python3 icwm_an.py <tag prefix, e.g. icwm> [out.json]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
from rss_analyze import v2  # noqa: E402

D = Path("/home/corey/wksp/stable_lyap_filters/results/pnp/vary/state/rollouts")
LAY = ["t3", "h28", "k03", "h17", "h05", "h35", "k09", "k05", "k16"]


def ld(name):
    p = D / f"{name}.jsonl"
    return {(r["config"], r["ep"]): r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else None


def shadow(rows):
    ch = [c for r in rows for x in r["log"] for c in x["checks"] if "sh_ms" in c]
    cl = [c for c in ch if "sh_k_policy" in c]; ed = [c for c in ch if "sh_k_out" in c]; z = [c for c in ed if c["wm_k_out"] == 0]
    return {"flagged": len(ch), "first look cleared": len(cl), "first look missed": sum(c["sh_k_policy"] > 0 for c in cl),
            "edits": len(ed), "edits WM 0 of 8": len(z), "edits wrongly safe": sum(c["sh_k_out"] > 0 for c in z),
            "edits making simulator count worse": sum(c["sh_k_out"] > c["sh_k_policy_cl"] for c in ed)}


def paired_p(a, b):
    """exact two-sided sign test on discordant episodes (a fails, b not) vs (b fails, a not)"""
    from math import comb
    n = a + b; k = min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(pref, out=None):
    ARMS = {"policy": "site_{L}_policy", "copies": "site_{L}_c10g", "v3": "site_{L}_v3", "spec": "site_{L}_spec", "task": "site_{L}_task",
            "ctx10": pref + "_{L}_e10", "ctx0": pref + "_{L}_nc", "plain": pref + "_{L}_pl", "ctx50": pref + "_{L}_e50", "ctx180": pref + "_{L}_e180"}
    res, pool = {}, {}
    for L in LAY:
        A = {a: ld(t.format(L=L)) for a, t in ARMS.items()}; A = {a: v for a, v in A.items() if v is not None}
        if not all(a in A for a in ("policy", "copies")):
            continue
        keys = sorted(set.intersection(*(set(v) for v in A.values()))); f = {a: {k: bool(v2(A[a][k])) for k in keys} for a in A}
        F = {a: sum(f[a].values()) for a in A}; room = F["policy"] - F["copies"]
        r = {"n": len(keys), "F": F, "R": {}, "caused": {}, "success": {a: sum(A[a][k]["success"] for k in keys) for a in A}, "shadow": {}}
        for a in A:
            if a in ("policy", "copies"):
                continue
            r["R"][a] = round((F["policy"] - F[a]) / room, 2) if room > 0 else None
            r["caused"][a] = sum(f[a][k] and not f["policy"][k] for k in keys)
            if a not in ("spec", "task", "v3") or True:
                r["shadow"][a] = shadow([A[a][k] for k in keys])
            pool.setdefault(a, []).append((L, keys, f))
        res[L] = r
    # pooled over layouts where the arm exists (and, for comparisons, the same episodes)
    P = {}
    for a, lst in pool.items():
        Fp = sum(sum(f["policy"].values()) for _, _, f in lst); Fc = sum(sum(f["copies"].values()) for _, _, f in lst); Fa = sum(sum(f[a].values()) for _, _, f in lst)
        P[a] = {"layouts": len(lst), "F policy": Fp, "F copies": Fc, "F arm": Fa, "pooled R": round((Fp - Fa) / (Fp - Fc), 3) if Fp > Fc else None}
    cmp = {}
    for a, b in (("plain", "ctx0"), ("plain", "spec"), ("plain", "v3"), ("plain", "ctx10"), ("ctx10", "ctx0"), ("ctx180", "ctx0"), ("ctx0", "v3"), ("ctx10", "v3"), ("ctx180", "task"), ("ctx50", "v3"), ("ctx180", "spec"), ("ctx10", "task")):
        if a in pool and b in pool:
            x = y = 0
            for L, keys, f in pool[a]:
                if b in f:
                    x += sum(f[b][k] and not f[a][k] for k in keys); y += sum(f[a][k] and not f[b][k] for k in keys)
            cmp[f"{a} vs {b}"] = {f"{a} fixes (vs {b})": x, f"{a} adds": y, "sign-test p": round(paired_p(x, y), 4)}
    bars = {}
    if "ctx180" in P and P["ctx180"]["layouts"] == 9:
        bars["180-episode context R >= task-only pooled 0.49"] = P["ctx180"]["pooled R"] >= 0.49
    if "ctx10" in P and P["ctx10"]["layouts"] == 9 and "ctx10 vs v3" in cmp:
        c = cmp["ctx10 vs v3"]; bars["10-episode context clearly above v3 (pooled R > 0.30 and sign test p < 0.05)"] = P["ctx10"]["pooled R"] > 0.30 and c["sign-test p"] < 0.05 and c["ctx10 fixes (vs v3)"] > c["ctx10 adds"]
    o = {"per layout": res, "pooled": P, "paired": cmp, "bars": bars}
    print(json.dumps(o, indent=1))
    if out:
        Path(out).write_text(json.dumps(o, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
