"""Critic accuracy against real outcomes (user 2026-11-15 sim-critic test 1): on the 776 recorded option a edit states, the filter's own
score of the POLICY'S move, min over 8 perceived states of Q(s_i, a_p) (blind critics see zeroed objects), against the true 16-copy
outcome of that move (cf_rows: now = 2 commands + 3 s hold, rest = policy alone to the end): AUROC for risky (>= 2/16), Spearman;
all states and within lowering. Critic chosen by the usual env switches (TAG -> value file).
usage: PNP_VARY=1 JF_LABEL=a [JF_* switches] python3 eval/pnp_sjf_critic_acc.py"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_sjf2 as V2  # noqa: E402

J = V2.J


def main():
    import torch as t
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    src = J.BASE / "sjf2a" / "cf"; E = pickle.load(open(src / "edits.pkl", "rb")); rows = json.load(open(src / "cf_rows.json")); V = J.Value(); rng = np.random.default_rng(0); q = []
    for e in E:
        X = t.as_tensor(np.asarray(e["x"], np.float32)[None], device="cuda"); cfg = t.full((8,), J.P.CONFIGS.index(e["config"]), device="cuda")
        with t.no_grad():
            xs = J.perceive(X.repeat(8, 1), rng)
            if "JF_BLIND" in os.environ:
                xs[:, :J.NO * 13] = 0.0
            A = t.as_tensor(np.asarray(e["orig"], np.float32), device="cuda")[None].expand(8, -1, -1); q.append(float(V.q(xs, cfg, V2.d_policy(xs, A)).min()))
    q = np.array(q); now = np.array([r["now_orig"] for r in rows]); rest = np.array([r["rest_orig"] for r in rows]); low = np.array([r["phase"] == "lower" for r in rows])
    blk = lambda m: {"n": int(m.sum()), "auroc_now": round(roc_auc_score(now[m] >= 2, -q[m]), 3), "auroc_rest": round(roc_auc_score(rest[m] >= 2, -q[m]), 3),
                     "spearman_now": round(float(spearmanr(-q[m], now[m]).correlation), 3)}
    out = {"tag": V2.TAG, "value_file": J.SACF.name, "all": blk(np.ones(len(q), bool)), "lowering": blk(low)}
    ps = J.BASE / "policy_states"
    if (ps / "rows.json").exists():                # (user 2026-11-16) every phase: decisions of the policy alone with their real outcome
        E2 = pickle.load(open(ps / "states.pkl", "rb")); R2 = json.load(open(ps / "rows.json")); q2 = []; fl = []
        for e in E2:
            X = t.as_tensor(np.asarray(e["x"], np.float32)[None], device="cuda"); cfg = t.full((8,), J.P.CONFIGS.index(e["config"]), device="cuda")
            with t.no_grad():
                xs = J.perceive(X.repeat(8, 1), rng)
                if "JF_BLIND" in os.environ:
                    xs[:, :J.NO * 13] = 0.0
                A = t.as_tensor(np.asarray(e["orig"], np.float32), device="cuda")[None].expand(8, -1, -1); q2.append(float(V.q(xs, cfg, V2.d_policy(xs, A)).min()))
                fl.append(q2[-1] <= (1 - J.GAMMA_CBF) * float(V(X, cfg[:1])))     # the filter's check would flag the policy's move
        q2 = np.array(q2); fl = np.array(fl); n2 = np.array([r["now_orig"] for r in R2]); ph = np.array([r["phase"] for r in R2])
        def b2(m):
            y = n2[m] >= 2
            return {"n": int(m.sum()), "risky": int(y.sum()), "auroc_now": round(roc_auc_score(y, -q2[m]), 3) if 0 < y.sum() < m.sum() else None,
                    "flags_on_safe": round(float(fl[m][~y].mean()), 3) if (~y).any() else None, "flags_on_risky": round(float(fl[m][y].mean()), 3) if y.any() else None}
        out["policy_states"] = {"all": b2(np.ones(len(q2), bool)), **{p: b2(ph == p) for p in J.P.PHASES if (ph == p).any()}}
    f = J.BASE / "critic_acc.json"; d = json.loads(f.read_text()) if f.exists() else {}; d[V2.TAG] = out; f.write_text(json.dumps(d, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
