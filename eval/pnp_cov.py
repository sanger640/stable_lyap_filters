"""PNP5 label v2 + coverage (results/pnp/pnp_protocol.json label_v2; user OK 2026-11-13).
  label v2   the object held in the gripper at the start of the chunk is NOT counted (it has no irreversible fragility: it is still in
             the hand); only the other objects are. Otherwise amendment 6's rule on shares: intended = moved in >= 15/16 of the copies
             of the driver's own chunk; unsafe share r = max over counted, non-intended objects of the share of copies that move it;
             unsafe when r >= 2/16. Target tanh(1.5 - 16 r).
  coverage   every lowering state of the play data (1607, not only the 595 in the 5000-state selection), 64 noisy futures per move for
             them (Warp labels_chunk_warp_low64); the other phases keep the 5000-state selection with 16 futures.
  controls   PNP_BLIND=1 = the same network without the image; all gate numbers also WITHIN the lowering phase.
usage: PNP_VIEWS=current [PNP_BLIND=1] python3 eval/pnp_cov.py <prep | margin | gates | run tag seed0 n [workers] | compare p f name>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_views as PVW  # noqa: E402  (sets pnp_chunk's Filter / Monitor to the per-view ones)
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

COV = W.V1 / "cov2"; LOW = W.V1 / "labels_chunk_warp_low64"
C1.MARGIN = W.V1 / "lsf" / f"margin_cov2_{PVW.TAG}.pt"          # at import time, for spawned workers too
W.RES = PVW.BASE_RES / "cov2" / PVW.TAG; W.RES.mkdir(parents=True, exist_ok=True)


def low_keys():
    return [(int(a), b, int(c)) for a, b, c in (line.split(":") for line in (W.V1 / "lower_keys.txt").read_text().split())]


def prep():
    """the current-view latent of every lowering state, and the held flag of the 5000 selected states"""
    import mujoco
    COV.mkdir(parents=True, exist_ok=True); lat = W.Latent(); cam = P.camera(mujoco); rend = {}; fr = []
    for e, c, k in low_keys():
        sim = W.cpu_sim(c); r = rend.setdefault(c, mujoco.Renderer(sim.model, height=384, width=384)); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c)))
        W.restore_rec(sim, S, int(np.flatnonzero(S["chunk_index"] == k)[0])); r.update_scene(sim.data, camera=cam); fr.append(r.render().copy())
    np.save(COV / "lower_z.npy", np.concatenate([np.asarray(lat(np.stack(fr[i:i + 64]))) for i in range(0, len(fr), 64)]).astype(np.float16))
    held = {}
    for e, c, k in sorted(key for key, v in W.load_selection().items() if v == "train"):
        sim = W.cpu_sim(c); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, c))); W.restore_rec(sim, S, int(np.flatnonzero(S["chunk_index"] == k)[0])); held[f"{e}:{c}:{k}"] = bool(P.held(sim))
    (COV / "held.json").write_text(json.dumps(held)); W.log("cov2 prep: lowering latents", len(fr), "held flags", len(held), "held share", round(float(np.mean(list(held.values()))), 3))


def unsafe_share(moved, held):
    """moved (K, N, objects) bool, row 0 = the driver's chunk -> r (K,) share of copies that move a counted, non-intended object the most"""
    sh = moved.mean(1); counted = np.ones(sh.shape[1], bool)
    if held:
        counted[0] = False
    free = counted & (sh[0] < 15 / 16)
    return sh[:, free].max(1) if free.any() else np.zeros(len(sh))


def rows():
    held = json.loads((COV / "held.json").read_text()); lz = np.load(COV / "lower_z.npy"); Z, zi, G, C, Dd, R, E, PH = [], [], [], [], [], [], [], []

    def add(z, L, hd, e):
        Z.append(z); g, ch = L["g"].astype(np.float32), L["chunk"].astype(np.float32); r = unsafe_share(L["moved"], hd); n = len(Z) - 1
        for d, rr in zip(L["d"], r):
            zi.append(n); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(e); PH.append(str(L["phase"]))
        zi.append(n); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(e); PH.append(str(L["phase"]))
    for key in sorted(k for k, v in W.load_selection().items() if v == "train"):
        L = np.load(C1.LAB / C1.label_file(key).name)
        if str(L["phase"]) == "lower":
            continue                                   # replaced by the 64-future labels of every lowering state
        add(np.load(W.state_file("train", key))["z0"], L, held[f"{key[0]}:{key[1]}:{key[2]}"], key[0])
    n_low = 0
    for j, key in enumerate(low_keys()):
        f = LOW / C1.label_file(key).name
        if f.exists():
            L = np.load(f); add(lz[j], L, bool(L["held"]), key[0]); n_low += 1
    return np.stack(Z), np.array(zi), np.stack(G), np.stack(C), np.stack(Dd).astype(np.float32), np.array(R, np.float32), np.array(E), np.array(PH), n_low


def margin(epochs=40):
    import torch
    Z, zi, G, C, Dd, R, E, PH, n_low = rows(); tgt = np.tanh(1.5 - 16 * R); val = E >= np.quantile(np.unique(E), 0.9)
    dev = "cuda"; torch.manual_seed(0); m = PVW.net(1).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); Zt = torch.as_tensor(Z, device=dev); zit = torch.as_tensor(zi, device=dev)
    Gt, Ct, Dt, Tt = T(G), T(C), T(Dd), T(tgt); tr, va = np.flatnonzero(~val), np.flatnonzero(val); f = lambda i: m([Zt[zit[i]]], Gt[i], Ct[i], Dt[i])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 256 + 1)); best = (1e9, None, None)
    for ep in range(epochs):
        m.train(); perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 256):
            i = torch.as_tensor(perm[b:b + 256], device=dev); loss = ((f(i) - Tt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m.eval()
        with torch.no_grad():
            pv = torch.cat([f(i) for i in torch.as_tensor(va, device=dev).split(1024)]).cpu().numpy()
        mse = float(((pv - tgt[va]) ** 2).mean())
        if mse < best[0]:
            best = (mse, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, pv)
    from scipy.stats import spearmanr
    pv = best[2]; lw = PH[va] == "lower"; flag = R[va] >= 2 / 16
    out = {"time": W.now(), "tag": PVW.TAG, "states": int(len(Z)), "lowering_states": int(n_low), "rows": int(len(R)), "unsafe_share_of_rows": round(float((R >= 2 / 16).mean()), 4),
           "unsafe_share_of_lowering_rows": round(float((R[PH == "lower"] >= 2 / 16).mean()), 4), "best_val_mse": round(best[0], 4), "val_auroc_unsafe": W.auroc(flag, -pv),
           "val_within_lowering": {"rows": int(lw.sum()), "auroc_unsafe": W.auroc(flag[lw], -pv[lw]), "spearman_with_label_share": round(float(spearmanr(-pv[lw], R[va][lw]).correlation), 4)}}
    torch.save({"state": best[1]}, C1.MARGIN); (W.RES / "margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def gates():
    """pnp_views.gates (pooled numbers + edit gate) plus the within-lowering numbers against the truth (share of the 32 copies that fail)"""
    from scipy.stats import spearmanr
    PVW.gates(); g = json.loads((W.RES / "gates.json").read_text())
    D = C1.gate_rows(); F = PVW.Filter(); m = F.value(PVW.gate_latents(D), D["g"], D["chunk"]); fork, cfg, ph, live = D["fork"], D["config"], D["phase"], ~D["fail0"]
    lw = (ph == "lower") & live; bad = D["bad"] / 32
    g["within_lowering"] = {"decisions": int(lw.sum()), "forks": int(fork[lw].sum()), "auroc_forks": W.auroc(fork[lw], -m[lw]),
                            "spearman_with_true_failing_share": round(float(spearmanr(-m[lw], bad[lw]).correlation), 4),
                            "flagged_forks": round(float((m[lw & fork] < 0).mean()), 4), "flagged_non_forks": round(float((m[lw & ~fork] < 0).mean()), 4),
                            "per_layout_spearman": {c: round(float(spearmanr(-m[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}}
    (W.RES / "gates.json").write_text(json.dumps(g, indent=1)); print(json.dumps(g["within_lowering"]), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"prep": prep, "margin": margin, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
