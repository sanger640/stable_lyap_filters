"""offline: can the critic's bar be reached with a bigger edit budget? recorded edit states of option a (no filter change)"""
import json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pnp_sjf2 as V2
J = V2.J; import torch as t
E = pickle.load(open(J.BASE / "sjf2a/cf/edits.pkl", "rb")); rec = {(r["config"], r["ep"]): r for r in json.load(open(J.BASE / "sjf2a/cf/record.json"))["rows"]}
M = J.Monitor(); F = M.F
def run(e, iters, lr):
    F.rng = np.random.default_rng([7, e["ep"], e["chunk"], e["j"]]); X = t.as_tensor(np.asarray(e["x"], np.float32)[None], device=F.dev); cfg = t.full((J.NOISE_N,), J.P.CONFIGS.index(e["config"]), device=F.dev)
    with t.no_grad():
        vnow = float(F.V(X, cfg[:1])); xs = J.perceive(X.repeat(J.NOISE_N, 1), F.rng)
    thr = (1 - J.GAMMA_CBF) * vnow; A0 = t.as_tensor(np.asarray(e["orig"], np.float32), device=F.dev)
    q = lambda Ax, soft=False: (lambda v: -0.05 * (t.logsumexp(-v / 0.05, 0) - np.log(J.NOISE_N)) if soft else v.min())(F.V.q(xs, cfg, V2.d_policy(xs, Ax[None].expand(J.NOISE_N, -1, -1))))
    xv = t.zeros(2, 3, device=F.dev, requires_grad=True); opt = t.optim.Adam([xv], lr=lr); best = (-9, None)
    for _ in range(iters):
        Ax = t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)
        with t.no_grad():
            vm = float(q(Ax))
        if vm > best[0]: best = (vm, xv.detach().cpu().numpy().copy())
        if vm > thr: break
        l = -q(Ax, True); opt.zero_grad(); l.backward(); opt.step()
    return best[0] > thr, 1000 * float(np.linalg.norm(best[1], axis=1).max()), best[0] - thr
out = {}
for name, iters, lr in (("10x1mm (current)", 10, 1e-3), ("30x1mm", 30, 1e-3), ("100x1mm", 100, 1e-3), ("30x3mm", 30, 3e-3)):
    for grp in ("failed", "fine"):
        es = [e for e in E if rec[(e["config"], e["ep"])]["fail"] == (grp == "failed")]
        r = [run(e, iters, lr) for e in es]; p = np.array([a for a, _, _ in r]); mm = np.array([b for _, b, _ in r])
        out[f"{name} {grp}"] = {"edits": len(es), "pass": round(float(p.mean()), 3), "edit_mm_q50_q90_max": np.percentile(mm, [50, 90, 100]).round(1).tolist(), "edit_mm_q50_passed": round(float(np.median(mm[p])), 1) if p.any() else None}
        print(name, grp, out[f"{name} {grp}"], flush=True)
json.dump(out, open(J.BASE / "sjf2a/cf/budget_offline.json", "w"), indent=1)
