"""PNP5 stage 0 amendment 1, check P0d2 (results/pnp/pnp_protocol.json): the linear probe of eval/mi_probe.py on the saved P0d
latents, 5-fold by episode; gate = pooled AUROC and the within-decision ranking of failing vs safe copies.
usage: python3 eval/pnp_p0d2.py -> results/pnp/p0d2.json"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
D = np.load(ROOT / "results/program_b/pnp_v1/p0d_latents.npz"); Z, cfg, ep, y = torch.as_tensor(D["z"].astype(np.float32)), D["config"], D["ep"], D["label"]
dec = np.zeros(len(y), int); n = 0                         # decision id: consecutive blocks of 32 copies within (config, episode)
for c in np.unique(cfg):
    for e in np.unique(ep):
        m = np.flatnonzero((cfg == c) & (ep == e)); dec[m] = n + np.arange(len(m)) // 32; n += len(m) // 32
score = np.zeros(len(y), np.float32); bce = torch.nn.functional.binary_cross_entropy_with_logits
for k in range(5):
    te = (ep - ep.min()) // 2 == k; tr = ~te; torch.manual_seed(0)
    mu, sd = Z[tr].mean(0, keepdim=True), Z[tr].std(0, keepdim=True) + 1e-6
    Xtr, Xte = ((Z[tr] - mu) / sd).cuda(), ((Z[te] - mu) / sd).cuda(); ytr = torch.as_tensor(y[tr]).cuda()
    w = torch.zeros(Xtr.shape[1], device="cuda", requires_grad=True); b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=1e-3, weight_decay=1e-2)
    for _ in range(30):
        perm = torch.randperm(len(Xtr), device="cuda")
        for i in range(0, len(perm), 1024):
            j = perm[i:i + 1024]; loss = bce(Xtr[j] @ w + b, ytr[j]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        score[te] = (Xte @ w + b).cpu().numpy()
out = {"protocol": "results/pnp/pnp_protocol.json stage0_amendment1", "frames": int(len(y)), "pooled_auroc": round(float(roc_auc_score(y, score)), 4), "per_config": {}}
W, WC = [], {}
for d_ in range(n):
    m = dec == d_; k = int(y[m].sum())
    if 2 <= k <= 30:
        a = float(roc_auc_score(y[m], score[m])); W.append(a); WC.setdefault("ABCDE"[int(cfg[m][0])], []).append(a)
out["within_decision"] = {"fork_decisions": len(W), "mean_auroc": round(float(np.mean(W)), 4), "median_auroc": round(float(np.median(W)), 4), "share_ge_0.8": round(float(np.mean(np.array(W) >= 0.8)), 4)}
for c in "ABCDE":
    m = cfg == "ABCDE".index(c)
    out["per_config"][c] = {"auroc": round(float(roc_auc_score(y[m], score[m])), 4), "fork_decisions": len(WC.get(c, [])), "within_decision_mean_auroc": round(float(np.mean(WC[c])), 4) if c in WC else None}
out["P0d2"] = bool(out["pooled_auroc"] >= 0.90 and out["within_decision"]["mean_auroc"] >= 0.90)
(ROOT / "results/pnp/p0d2.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
