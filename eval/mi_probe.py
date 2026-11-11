"""MIP1 (results/pour/pour_protocol.json mip1): the linear-probe information measure of Kim, Nakamura and Bajcsy (2025,
arXiv 2510.06492) on our latents: how much of the failure label does the 28x28x8 latent carry? Barber-Agakov lower bound
I(Y; Z) >= H(Y) - CE(probe), normalised by H(Y); the probe is a linear classifier on the flattened latent, trained with
binary cross-entropy, temperature-scaled on a calibration split, scored on a held-out split.
usage: python3 eval/mi_probe.py -> results/mi_probe_result.json"""
import glob
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
PB = ROOT / "results/program_b"
TASKS = {"jenga (neighbour toppled)": PB / "lsf_v1", "edge push (box fell)": PB / "edge_v1/lsf", "pour (ball spilled)": PB / "pour_v1/lsf"}
N_TRAIN = 60000


def probe(Xtr, ytr, Xca, yca, Xte, yte, seed=0):
    torch.manual_seed(seed); dev = "cuda"
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    f = lambda X: ((X - mu) / sd).to(dev)
    Xtr, Xca, Xte = f(Xtr), f(Xca), f(Xte); ytr_, yca_, yte_ = (torch.as_tensor(y, dtype=torch.float32, device=dev) for y in (ytr, yca, yte))
    w = torch.zeros(Xtr.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=1e-3, weight_decay=1e-2); bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, bw = 1e9, None
    for ep in range(30):
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), 1024):
            j = perm[i:i + 1024]; loss = bce(Xtr[j] @ w + b, ytr_[j]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = float(bce(Xca @ w + b, yca_))
        if v < best:
            best, bw = v, (w.detach().clone(), b.detach().clone())
    w, b = bw
    with torch.no_grad():
        lc, lt = Xca @ w + b, Xte @ w + b
        Ts = torch.logspace(-1, 2, 200, device=dev); T = Ts[torch.stack([bce(lc / t, yca_) for t in Ts]).argmin()]     # temperature on the calibration split
        ce = float(bce(lt / T, yte_)) / np.log(2); p = float(yte_.mean()); hy = float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(yte_.cpu().numpy(), lt.cpu().numpy())) if 0 < yte_.sum() < len(yte_) else None
        pred = (lt > 0).float(); acc = float((pred == yte_).float().mean())
        bal = 0.5 * (float(pred[yte_ == 1].mean()) + float(1 - pred[yte_ == 0].mean()))
    return {"n_train": len(Xtr), "n_test": len(Xte), "fail_share_test": round(p, 3), "H_Y_bits": round(hy, 3), "normalised_MI": round(max(0.0, (hy - ce) / hy), 3),
            "n_test_fail": int(yte_.sum()), "auroc": round(auc, 3) if auc is not None else None, "accuracy": round(acc, 3), "balanced_accuracy": round(bal, 3), "temperature": round(float(T), 2)}


def lsf_task(d):
    rng = np.random.default_rng(0)
    Z, Y = np.load(d / "train_z.npy", mmap_mode="r"), np.load(d / "train_fail.npy").astype(np.float32)
    i = np.sort(rng.choice(len(Y), min(N_TRAIN, len(Y)), replace=False))
    Zv, Yv = np.load(d / "val_z.npy", mmap_mode="r"), np.load(d / "val_fail.npy").astype(np.float32)
    j = rng.permutation(len(Yv))[:8000]; h = len(j) // 2; t = lambda A, k: torch.as_tensor(np.asarray(A[np.sort(k)]), dtype=torch.float32).reshape(len(k), -1)
    return probe(t(Z, i), Y[i], t(Zv, j[:h]), Yv[np.sort(j[:h])], t(Zv, j[h:]), Yv[np.sort(j[h:])])


def matched(v1, labfile, key, thr):
    """end-of-future latents of the world model's training futures (the frame after the hold, same point of every future): label =
    failed by the end of that future; split by start state 80 / 10 / 10"""
    S = np.load(v1 / labfile, allow_pickle=True); files = [str(f) for f in S["files"]]; lab = (S[key][:, :, -1] >= thr).astype(np.float32)
    Z = np.stack([np.load(f)["z"][:, -1] for f in files]).astype(np.float32)                 # (N, K, 28, 28, 8)
    perm = np.random.default_rng(0).permutation(len(files)); a, b = int(0.8 * len(perm)), int(0.9 * len(perm))
    t = lambda idx: (torch.as_tensor(Z[idx]).reshape(-1, 6272), lab[idx].reshape(-1))
    (Xtr, ytr), (Xca, yca), (Xte, yte) = t(perm[:a]), t(perm[a:b]), t(perm[b:])
    return probe(Xtr, ytr, Xca, yca, Xte, yte)


def shelve():
    """OopsieVerse shelve_item: the fork check's real end frames (stage 0, S0b), latents as stage0_ceiling (DINOv2 tokens -> PCA-8 on
    the collected frames); labels per copy; split by episode (61000-61019 train, 61020-61024 calibration, 61025-61029 test)"""
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    import pour_wm as PW
    PW._offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    files = sorted(glob.glob("/home/corey/wksp/oopsieverse/shelve/stage0/s0b/ep_*_t*.npz")); T, M = [], []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            T.append(torch.cat([dino_tokens(enc, d["end_frames"][i:i + 16], "cuda").float() for i in range(0, 16, 16)]).cpu()); M.append((int(d["seed"]), d["displaced"].copy(), d["damage"].copy()))
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    for t in T:
        x = t.reshape(-1, 384).double().cuda(); s1 += x.sum(0); s2 += x.T @ x; n += len(x)
    mean = s1 / n; basis = torch.linalg.eigh(s2 / n - torch.outer(mean, mean))[1][:, -8:].flip(1)
    Z = torch.cat([((t.double().cuda() - mean) @ basis).float().reshape(len(t), -1).cpu() for t in T]); seed = np.repeat([m[0] for m in M], 16)
    out = {}
    for name, k in (("shelve item (neighbour moved)", 1), ("shelve item (neighbour damaged)", 2)):
        y = np.concatenate([m[k] for m in M]).astype(np.float32); tr, ca, te = seed < 61020, (seed >= 61020) & (seed < 61025), seed >= 61025
        out[name] = probe(Z[tr], y[tr], Z[ca], y[ca], Z[te], y[te])
    return out


if __name__ == "__main__":
    res = {"sampled latents (failing frames + 3x safe frames, any time)": {k: lsf_task(d) for k, d in TASKS.items()}}
    res["end-of-future latents (same point of every future)"] = {"edge push (box fell)": matched(PB / "edge_v1", "fall_train.npz", "fall", 1),
                                                                    "pour (ball spilled)": matched(PB / "pour_v1", "spill_train.npz", "spill", 2)}
    res["shelve item, real end frames of noisy copies"] = shelve()
    (ROOT / "results/mi_probe_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
