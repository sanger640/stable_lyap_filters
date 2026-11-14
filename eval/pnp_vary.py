"""Scene variation (results/pnp/pnp_protocol.json scene_variation): the margin-only chunk filter on varied gaps, image vs blind.
Labels: Warp, re-plan error model, taxonomy v1 (pnp_tax.unsafe_share). Play = every decision of the playv episodes (16 futures);
gate = every decision of gatev (32 futures, + the plain ground-truth futures). Latents: enc/playv.npz, enc/gatev.npz (current view, PCA-8).
usage: PNP_VARY=1 PNP_VIEWS=current [PNP_BLIND=1] python3 eval/pnp_vary.py <labelcheck | margin | gates | run tag seed0 n [w] | compare p f name>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_views as PVW  # noqa: E402
import pnp_chunk as C1  # noqa: E402
import pnp_tax as T  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

assert P.VARY, "run with PNP_VARY=1"
PLAY, GATE = W.V1 / ("labels_vary_play_wide" if C1.WIDE else "labels_vary_play"), W.V1 / "labels_vary_gate32"
C1.MARGIN = W.V1 / "lsf" / f"margin_vary_{PVW.TAG}{'_wide' if C1.WIDE else ''}.pt"   # PNP_WIDE=1: edits and training shifts up to 5 cm
W.RES = PVW.BASE_RES / "vary" / PVW.TAG; W.RES.mkdir(parents=True, exist_ok=True)


def label(tag, e, c, k):
    return np.load((PLAY if tag == "playv" else GATE) / C1.label_file((int(e), c, int(k))).name)


def table(tag):
    """per decision of a tag: z, g, chunk (recorded), phase, fail0, episode, layout, labels file -> dict"""
    enc = np.load(W.V1 / "enc" / f"{tag}.npz"); D = {k: [] for k in ("ep", "config", "i", "k", "g", "chunk", "phase", "fail0")}
    for e, c, p in W.episodes(tag):
        S = dict(np.load(p))
        for i in range(len(S["chunk_index"])):
            for key, v in (("ep", e), ("config", P.CONFIGS.index(c)), ("i", i), ("k", int(S["chunk_index"][i])), ("g", S["plan16"][i][0]),
                           ("chunk", S["plan16"][i][1:9]), ("phase", str(S["phase"][i])), ("fail0", bool(S["fail0"][i]))):
                D[key].append(v)
    D = {k: np.array(v) for k, v in D.items()}; assert np.array_equal(enc["meta"], np.c_[D["ep"], D["config"], D["i"]]); D["z"] = enc["z"]
    return D


def margin(epochs=40):
    import torch
    D = table("playv"); zi, G, C, Dd, R, E, PH = [], [], [], [], [], [], []
    for n in range(len(D["ep"])):
        L = label("playv", D["ep"][n], P.CONFIGS[D["config"][n]], D["k"][n]); r = T.unsafe_share(L); g = L["g"].astype(np.float32); ch = L["chunk"].astype(np.float32)
        for d, rr in zip(L["d"], r):
            zi.append(n); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(D["ep"][n]); PH.append(D["phase"][n])
        zi.append(n); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(D["ep"][n]); PH.append(D["phase"][n])
    zi, R, E, PH = np.array(zi), np.array(R, np.float32), np.array(E), np.array(PH); tgt = np.tanh(1.5 - 16 * R); val = E >= np.quantile(np.unique(E), 0.9)
    dev = "cuda"; torch.manual_seed(0); m = PVW.net(1).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    Tt_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); Zt = torch.as_tensor(D["z"], device=dev); zit = torch.as_tensor(zi, device=dev)
    Gt, Ct, Dt, Tt = Tt_(np.stack(G)), Tt_(np.stack(C)), Tt_(np.stack(Dd)), Tt_(tgt); tr, va = np.flatnonzero(~val), np.flatnonzero(val); f = lambda i: m([Zt[zit[i]]], Gt[i], Ct[i], Dt[i])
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
    pv = best[2]; lw = PH[va] == "lower"
    out = {"time": W.now(), "tag": PVW.TAG, "decisions": int(len(D["ep"])), "rows": int(len(R)), "unsafe_share_of_rows": round(float((R >= 2 / 16).mean()), 4),
           "unsafe_share_of_lowering_rows": round(float((R[PH == "lower"] >= 2 / 16).mean()), 4), "val_auroc_unsafe": W.auroc(R[va] >= 2 / 16, -pv),
           "val_within_lowering": {"rows": int(lw.sum()), "auroc_unsafe": W.auroc(R[va][lw] >= 2 / 16, -pv[lw]), "spearman_with_label_share": round(float(spearmanr(-pv[lw], R[va][lw]).correlation), 4)}}
    torch.save({"state": best[1]}, C1.MARGIN); (W.RES / "margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def gate_table():
    D = W.decisions("gatev"); D["chunk"] = D["plan16"][:, 1:9].astype(np.float32); return D


def labelcheck():
    from scipy.stats import spearmanr
    D = gate_table(); r, pf = [], []
    for e, c, k in zip(D["ep"], D["config"], D["k"]):
        L = label("gatev", e, P.CONFIGS[c], k); r.append(T.unsafe_share(L)[0]); pf.append(L["plain_fail"].mean())
    r, pf = np.array(r), np.array(pf); lw = (D["phase"] == "lower") & ~D["fail0"]; bad = D["bad"] / 32; cfg = D["config"]
    sp = lambda x, k: round(float(spearmanr(x[k], bad[k]).correlation), 4)
    out = {"time": W.now(), "lowering_decisions": int(lw.sum()), "forks_in_lowering": int(D["fork"][lw].sum()), "true_failing_share_lowering_q10_50_90": np.quantile(bad[lw], [.1, .5, .9]).round(3).tolist(),
           "label_within_lowering": sp(r, lw), "label_per_layout": {c: sp(r, lw & (cfg == n)) for n, c in enumerate(P.CONFIGS)},
           "ceiling_groundtruth_failure_same_error_model": sp(pf, lw), "label_all_decisions_auroc_forks": W.auroc(D["fork"][~D["fail0"]], r[~D["fail0"]]),
           "label_unsafe_by_phase": {p: round(float((r[(D["phase"] == p) & ~D["fail0"]] >= 2 / 16).mean()), 3) for p in P.PHASES if ((D["phase"] == p) & ~D["fail0"]).any()}}
    (PVW.BASE_RES / "vary").mkdir(parents=True, exist_ok=True); (PVW.BASE_RES / "vary" / "labelcheck.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


def gates():
    """within the lowering phase of gatev: the margin against the truth (32 copies); edit gate: original vs edited chunk, 16 copies, simulator"""
    from scipy.stats import spearmanr, wilcoxon
    D = gate_table(); F = PVW.Filter(); m = F.value([D["z"]], D["g"], D["chunk"]); live = ~D["fail0"]; lw = (D["phase"] == "lower") & live; bad = D["bad"] / 32; cfg = D["config"]; fork = D["fork"]
    out = {"time": W.now(), "tag": PVW.TAG, "all_decisions_auroc_forks": W.auroc(fork[live], -m[live]),
           "within_lowering": {"decisions": int(lw.sum()), "auroc_forks": W.auroc(fork[lw], -m[lw]), "spearman_with_true_failing_share": round(float(spearmanr(-m[lw], bad[lw]).correlation), 4),
                               "flagged_forks": round(float((m[lw & fork] < 0).mean()), 4), "flagged_non_forks": round(float((m[lw & ~fork] < 0).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(-m[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}}}
    k = np.flatnonzero((m < 0) & live); k = np.sort(np.random.default_rng(C1.SEED).permutation(k)[:300]); E = [F.edit([D["z"][i]], D["g"][i], D["chunk"][i]) for i in k]; del F
    res = np.array(W.pool_map(_eg, [(int(D["ep"][i]), P.CONFIGS[cfg[i]], int(D["i"][i]), D["chunk"][i], e[0], j) for j, (i, e) in enumerate(zip(k, E))], 30, 100, "editgate"))
    res = res[np.argsort(res[:, 0])][:, 1:]; kc = cfg[k]
    out["edit_gate"] = {"tested": int(len(k)), "fail_share_original": round(float(res[:, 0].mean()), 4), "fail_share_edited": round(float(res[:, 1].mean()), 4),
                        "p_edited_lower": float(wilcoxon(res[:, 0], res[:, 1], alternative="greater", zero_method="zsplit").pvalue),
                        "per_layout (n, original, edited)": {c: (int((kc == n).sum()), round(float(res[kc == n, 0].mean()), 4), round(float(res[kc == n, 1].mean()), 4)) for n, c in enumerate(P.CONFIGS) if (kc == n).any()}}
    (W.RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def _eg(args):
    """C1.editgate_job on a gatev run file"""
    import uncertainty_monitor_dev as um
    e, config, i, chunk0, chunk1, j = args
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gatev", e, config)))
    return np.r_[j, C1.fail_share(sim, lambda: W.restore_rec(sim, S, i), [chunk0, chunk1], np.random.default_rng([C1.SEED, 5, P.CONFIGS.index(config), e, i]), np.load(um.BENCH)["snippets"])]


if __name__ == "__main__":
    a = sys.argv[2:]
    {"labelcheck": labelcheck, "margin": margin, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6),
     "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
