"""OopsieVerse stage 0, gate S0c-undo (results/oopsie/oopsie_protocol.json stage0_amendment1): the undo test on REAL futures.
Per decision, 16 do-undo copies and 16 paired hold copies (eval/oopsie/stage0.py). Score per copy r = 98th percentile over
patches of the mean |latent(do-undo end) - latent(paired hold end)|, latents = DINOv2 tokens -> an 8-channel PCA fitted on the
collected frames, standardised (as eval/irrm2.py's residual). Run in dp_venv.
usage: python3 eval/oopsie/stage0_undo.py [suffix] -> results/oopsie/stage0_undo_result<suffix>.json"""
import glob
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
S0 = Path("/home/corey/wksp/oopsieverse/shelve/stage0")
SFX = sys.argv[1] if len(sys.argv) > 1 else ""
PART = "undo2" if SFX.startswith("2") else "undo"       # "2": amendment 2 (arm servoed back; gate on the hold-corrected label)


def main():
    from sklearn.metrics import roc_auc_score
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    import pour_wm as PW
    PW._offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    files = sorted(glob.glob(str(S0 / PART / "ep_*_t*.npz")))
    if SFX == "_literal":                                  # decisions before the flickering grasp check first reads 'released' (S0b's literal rule)
        files = [f for f in files if not bool(np.load(f, allow_pickle=True)["after_literal_release"])]
    tok = lambda fr: torch.cat([dino_tokens(enc, np.asarray(fr[i:i + 32]), "cuda").float() for i in range(0, len(fr), 32)]).cpu()
    M, TU, TH = [], [], []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            M.append({k: d[k] for k in d.files if not k.endswith("frames") and k != "decision_frame"}); TU.append(tok(d["undo_frames"])); TH.append(tok(d["hold_frames"]))
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    for t in TU + TH:
        x = t.reshape(-1, 384).double().cuda(); s1 += x.sum(0); s2 += x.T @ x; n += len(x)
    mean = s1 / n; basis = torch.linalg.eigh(s2 / n - torch.outer(mean, mean))[1][:, -8:].flip(1)
    z = lambda t: (t.double().cuda() - mean) @ basis                                       # (16, 784, 8)
    zs = torch.cat([z(t).reshape(-1, 8) for t in TU + TH]); zm, zsd = zs.mean(0), zs.std(0)
    rows = []
    for f, m, tu, th in zip(files, M, TU, TH):
        r = torch.quantile(((z(tu) - zm) / zsd - (z(th) - zm) / zsd).abs().mean(-1), 0.98, dim=1).cpu().numpy()
        rows.append({"seed": int(m["seed"]), "step": int(m["step"]), "r": r.round(4).tolist(), "displaced": m["displaced"].astype(int).tolist(), "damage": m["damage"].astype(int).tolist(),
                     "hold_displaced": m["hold_displaced"].astype(int).tolist(), "eef_return_error": np.round(m["eef_return_error"], 4).tolist(),
                     "released_in_do": (m["cereal_grasped_at_decision"] & ~m["cereal_grasped_at_end"]).astype(int).tolist()})
    A = lambda k: np.array([r[k] for r in rows]); R, DIS, DMG, HD = A("r"), A("displaced").astype(bool), A("damage").astype(bool), A("hold_displaced").astype(bool)
    step = np.array([r["step"] for r in rows]); net = DIS & ~HD                           # displaced by the do-undo and not under the paired hold
    ref = (step == 25) & ~DIS.any(1) & ~HD.any(1); thr = float(np.quantile(R[ref], 0.98)) if ref.any() else None
    auc = lambda y, s: round(float(roc_auc_score(y.ravel(), s.ravel())), 4) if 0 < y.sum() < y.size else None
    out = {"protocol": "results/oopsie/oopsie_protocol.json stage0_amendment1", "decisions": len(rows), "episodes": len({r["seed"] for r in rows}), "copies": int(R.size),
           "thr": thr, "reference_decisions": int(ref.sum()), "copies_displaced": round(float(DIS.mean()), 4), "copies_damage": round(float(DMG.mean()), 4),
           "hold_copies_displaced": round(float(HD.mean()), 4), "eef_return_error_m": {"median": round(float(np.median(A("eef_return_error"))), 4), "q90": round(float(np.quantile(A("eef_return_error"), 0.9)), 4)},
           "r_median": {"not_displaced": round(float(np.median(R[~DIS])), 3), "displaced": round(float(np.median(R[DIS])), 3) if DIS.any() else None}}
    out["per_copy_auroc"] = {"displaced (gate i)": auc(DIS, R), "damage": auc(DMG, R), "displaced_not_under_hold": auc(net, R)}
    if thr is not None:
        plain = R.max(1) > thr; frag = plain & (np.median(R, 1) <= thr)
        rate = lambda flag, m: round(float(flag[m].mean()), 4) if m.any() else None
        GL = net if PART == "undo2" else DIS                                              # the gate's label
        anyd = GL.any(1); k = GL.sum(1); fork = (k >= 2) & (k <= 14)
        out["plain_irreversibility (gate ii)"] = {"flagged_given_any_copy_displaced": rate(plain, anyd), "decisions_any_displaced": int(anyd.sum()),
                                                  "flagged_given_none_displaced": rate(plain, ~anyd), "decisions_none_displaced": int((~anyd).sum()),
                                                  "damage_label": {"flagged_given_any": rate(plain, DMG.any(1)), "flagged_given_none": rate(plain, ~DMG.any(1))},
                                                  "net_label": {"flagged_given_any": rate(plain, net.any(1)), "flagged_given_none": rate(plain, ~net.any(1))}}
        out["irreversible_fragility (reported)"] = {"flagged_given_fork_displaced": rate(frag, fork), "forks": int(fork.sum()), "flagged_given_not_fork": rate(frag, ~fork),
                                                    "flagged_given_all_displaced": rate(frag, k >= 15), "flagged_given_none_displaced": rate(frag, k == 0)}
        out["by_step"] = {int(s): {"decisions": int((step == s).sum()), "any_displaced": int(anyd[step == s].sum()), "plain_flagged": int(plain[step == s].sum()),
                                   "r_median": round(float(np.median(R[step == s])), 3)} for s in sorted(set(step.tolist()))}
        g1 = out["per_copy_auroc"]["displaced_not_under_hold" if PART == "undo2" else "displaced (gate i)"]; g2 = out["plain_irreversibility (gate ii)"]
        out["gate_label"] = "net-displaced (do-undo and not paired hold)" if PART == "undo2" else "displaced"; out["doomed_decisions (hold copies displaced)"] = int(HD.any(1).sum())
        out["uncorrected_label"] = {"flagged_given_any": rate(plain, DIS.any(1)), "flagged_given_none": rate(plain, ~DIS.any(1))}
        out["S0c_undo"] = bool(g1 is not None and g1 >= 0.80 and (g2["flagged_given_any_copy_displaced"] or 0) >= 0.80 and (g2["flagged_given_none_displaced"] if g2["flagged_given_none_displaced"] is not None else 1) <= 0.20)
    (ROOT / f"results/oopsie/stage0_undo{SFX}_result.json" if PART == "undo2" else ROOT / f"results/oopsie/stage0_undo_result{SFX}.json").write_text(json.dumps({**out, "rows": rows}, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
