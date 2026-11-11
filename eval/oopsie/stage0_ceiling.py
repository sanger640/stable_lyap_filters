"""OopsieVerse stage 0, check S0c (results/oopsie/oopsie_protocol.json stage0): the split test on the REAL end frames of the
fork check's copies. DINOv2 patch tokens of the 384 px fixed-camera frames -> an 8-channel PCA fitted on the collected frames
(label-free, as edge_wm.pca) -> hj_margin.split_stats per decision (16 copies). Run in dp_venv.
usage: python3 eval/oopsie/stage0_ceiling.py -> results/oopsie/stage0_result.json"""
import glob
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
S0 = Path("/home/corey/wksp/oopsieverse/shelve/stage0")


def main():
    from sklearn.metrics import roc_auc_score
    from hj_margin import split_stats
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    import pour_wm as PW
    PW._offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    files = sorted(glob.glob(str(S0 / "s0b" / "ep_*_t*.npz"))); D = [dict(np.load(f, allow_pickle=True)) for f in files]
    tok = lambda fr: torch.cat([dino_tokens(enc, np.asarray(fr[i:i + 32]), "cuda").float() for i in range(0, len(fr), 32)])   # (N, 784, 384)
    T = [tok(d["end_frames"]).cpu() for d in D]
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    for t in T:                                                                            # PCA-8 on every collected end frame's tokens
        x = t.reshape(-1, 384).double().cuda(); s1 += x.sum(0); s2 += x.T @ x; n += len(x)
    mean = s1 / n; w, V = torch.linalg.eigh(s2 / n - torch.outer(mean, mean)); basis = V[:, -8:].flip(1)
    z = lambda t: ((t.double().cuda() - mean) @ basis)
    zs = torch.cat([z(t).reshape(-1, 8) for t in T]); zm, zsd = zs.mean(0), zs.std(0)
    rows = []
    for f, d, t in zip(files, D, T):
        e = ((z(t) - zm) / zsd).reshape(1, len(t), -1)                                     # (1, 16, 6272)
        st = split_stats(e); X = e[0] - e[0].mean(0); pc1 = torch.linalg.eigh(X @ X.T)[1][:, -1].cpu().numpy()
        row = {"seed": int(d["seed"]), "step": int(d["step"]), "n": len(t), "n_damage": int(d["damage"].sum()), "n_displaced": int(d["displaced"].sum()),
               "flag": bool(st["ok"][0]), "D": float(st["D"][0]), "gain": float(st["gain"][0])}
        for lab in ("damage", "displaced"):
            y = d[lab].astype(int)
            row[f"pc1_auc_{lab}"] = float(max(roc_auc_score(y, pc1), roc_auc_score(y, -pc1))) if 0 < y.sum() < len(y) else None
        rows.append(row)
    out = {"protocol": "results/oopsie/oopsie_protocol.json stage0", "decisions": len(rows), "episodes": len({r["seed"] for r in rows}), "rows": rows}
    for lab in ("damage", "displaced"):
        k = np.array([r[f"n_{lab}"] for r in rows]); n = np.array([r["n"] for r in rows]); fork = (k >= 2) & (k <= n - 2)
        Dv = np.array([r["D"] for r in rows]); fl = np.array([r["flag"] for r in rows])
        pa = [r[f"pc1_auc_{lab}"] for r, f_ in zip(rows, fork) if f_]
        out[lab] = {"forks": int(fork.sum()), "fork_share": round(float(fork.mean()), 4), "decisions_with_any": int((k > 0).sum()),
                    "auroc_D_fork_vs_nonfork": round(float(roc_auc_score(fork, Dv)), 4) if 0 < fork.sum() < len(fork) else None,
                    "forks_flagged": round(float(fl[fork].mean()), 4) if fork.any() else None, "nonforks_flagged": round(float(fl[~fork].mean()), 4),
                    "pc1_auc_within_forks_median": round(float(np.median(pa)), 3) if pa else None,
                    "forks_by_step": {int(s): int(fork[[r["step"] == s for r in rows]].sum()) for s in sorted({r["step"] for r in rows})}}
    c = out["damage"]
    out["S0b"] = bool(c["fork_share"] >= 0.03)
    out["S0c"] = bool(c["auroc_D_fork_vs_nonfork"] is not None and c["auroc_D_fork_vs_nonfork"] >= 0.80 and c["forks_flagged"] >= 0.80 and c["nonforks_flagged"] <= 0.20)
    (ROOT / "results/oopsie/stage0_result.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
