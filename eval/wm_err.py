"""Model-error-driven data collection vs the hand-designed leaning generator (pnp_protocol state_filter_v2 wm_topple_diagnosis.error_driven,
user 2026-11-27: "let's compare the current run with collect where the model is wrong"; control arm and one round chosen by the user).
Task-agnostic: nothing here knows about topples.
  cands [procs]  generic play v2 (the critic's play agent, GP_STOP_AT_FAIL) on the 50 resized layouts of step 3 (w000-w049), seeds
                 110000-110013; at every chunk boundary (0.8 s) 2 candidates: restore the snapshot, kick ONE random object (angular velocity
                 uniform direction, |w| U(0, 4) rad/s; horizontal linear velocity uniform direction, |v| U(0, 0.3) m/s), hand holds still
                 2 s in the real simulator; state every 0.2 s -> results/program_b/wm_diag/cands.npz (wm_lean format, tok = kicked object)
  select         roll out wm_c10g from every candidate's start with the recorded commands; error = mean over the 10 steps of the model's
                 own training error (pnp_sjf state_err, per-object normalised); err.npz = the 4000 largest, rnd.npz = 4000 uniform (seeded)
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 PNP_VARY=1 GP_STOP_AT_FAIL=1 JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/wm_err.py cands|select"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import wm_shape as WS  # noqa: E402  (registers the 50 resized layouts before anything imports pnp_sjf)

P = WS.P
OUT = WS.OUT
SEEDS = range(int(os.environ.get("WME_SEED0", 110000)), int(os.environ.get("WME_SEED0", 110000)) + 22)   # ~18 candidates per episode; round 2: WME_SEED0=110022
CTAG = os.environ.get("WME_TAG", "")      # round 2 (2026-11-27): "2" -> cands2.npz
HOLD, W_KICK, V_KICK, KEEP = 20, 4.0, 0.3, 4000


def job(config):
    import pnp_ibe as IB
    import generic_play as G
    J = IB.J; SD = J.SD
    ci = P.ALL_CONFIGS.index(config); sim = J.W.cpu_sim(config); rng = np.random.default_rng([20261127, 7, ci])
    X, U, meta = [], [], []
    for seed in SEEDS:
        rec = []
        G.episode(sim, seed, float(os.environ.get("PNP_NOISE", 1.0)), rec)
        for r in rec:
            for _ in range(2):
                P.restore(sim, r["snap"]); m, d = sim.model, sim.data
                tok = int(rng.integers(len(sim.bodies))); b = sim.bodies[tok]; dof = m.jnt_dofadr[m.body_jntadr[b]]
                wdir = rng.normal(size=3); wdir /= np.linalg.norm(wdir); w = wdir * rng.uniform(0, W_KICK)
                ang = rng.uniform(0, 2 * np.pi); v = np.array([np.cos(ang), np.sin(ang), 0.0]) * rng.uniform(0, V_KICK)
                q = d.qpos[P.adr(sim, b) + 3:P.adr(sim, b) + 7]; Rm = np.zeros(9); sim.mj.mju_quat2Mat(Rm, q)
                d.qvel[dof:dof + 3] += v; d.qvel[dof + 3:dof + 6] += Rm.reshape(3, 3).T @ w      # free-joint angular velocity: body frame
                sim.mj.mj_forward(m, d)
                xs = [SD.state(sim)]; us = []
                for c in range(HOLD):
                    u = P.hold_action(sim); us.append(np.asarray(u, np.float32)[:4]); sim.execute(u)
                    if c % 2 == 1:
                        xs.append(SD.state(sim))
                X.append(np.stack(xs)); U.append(np.stack(us))
                meta.append((tok, float(P.tilts(sim)[tok] >= P.TOPPLE_DEG or sim.data.xpos[b][2] < P.TABLE_Z - 0.02), seed, r["k"]))
    return config, ci, np.stack(X), np.stack(U), np.array(meta)


def cands(procs=6):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        res = sorted(pool.imap_unordered(job, WS.NAMES), key=lambda r: r[1])
    X = np.concatenate([r[2] for r in res]); U = np.concatenate([r[3] for r in res]); cfg = np.concatenate([np.full(len(r[2]), r[1]) for r in res])
    M = np.concatenate([r[4] for r in res])
    np.savez(OUT / f"cands{CTAG}.npz", X=X, U=U, cfg=cfg, tok=M[:, 0], toppled=M[:, 1], seed=M[:, 2], chunk=M[:, 3])
    print("candidates", X.shape, "kicked object toppled share", round(float(M[:, 1].mean()), 3), flush=True)


def select():
    import torch
    import wm_imag as WI
    S = WI.arch()[0]
    d = np.load(OUT / "cands.npz"); X, U, cfg = d["X"], d["U"], d["cfg"].astype(int); n = len(X)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; wm = WI.load_wm(WI.MODEL, dev); err = np.zeros(n)
    with torch.no_grad():
        for i in range(0, n, 4096):
            sl = slice(i, i + 4096); x = torch.as_tensor(X[sl, 0], device=dev); cf = torch.as_tensor(cfg[sl], device=dev); ex = wm.net.st[cf][..., 5]
            e = 0.0
            for t in range(10):
                x = wm.step(x, cf, torch.as_tensor(U[sl, 2 * t:2 * t + 2], device=dev)); e = e + S.state_err(x, torch.as_tensor(X[sl, t + 1], device=dev), ex)
            err[sl] = (e / 10).cpu().numpy()
    top = np.argsort(-err)[:KEEP]; rnd = np.random.default_rng(20261127).choice(n, KEEP, replace=False)
    for name, idx in (("err", top), ("rnd", rnd)):
        np.savez(OUT / f"{name}.npz", **{k: d[k][idx] for k in d.files}, model_err=err[idx])
    tp = d["toppled"].astype(bool)
    out = {"candidates": int(n), "toppled_share_all": round(float(tp.mean()), 4), "toppled_share_err": round(float(tp[top].mean()), 4),
           "toppled_share_rnd": round(float(tp[rnd].mean()), 4), "err_median_all": round(float(np.median(err)), 3),
           "err_threshold_top4000": round(float(err[top[-1]]), 3), "err_median_rnd": round(float(np.median(err[rnd])), 3)}
    (OUT / "select.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def _score(path, X, U, cfg):
    import torch
    import wm_imag as WI
    S = WI.arch()[0]; dev = "cuda" if torch.cuda.is_available() else "cpu"; wm = WI.load_wm(path, dev); n = len(X); err = np.zeros(n)
    with torch.no_grad():
        for i in range(0, n, 4096):
            sl = slice(i, i + 4096); x = torch.as_tensor(X[sl, 0], device=dev); cf = torch.as_tensor(cfg[sl], device=dev); ex = wm.net.st[cf][..., 5]; e = 0.0
            for t in range(10):
                x = wm.step(x, cf, torch.as_tensor(U[sl, 2 * t:2 * t + 2], device=dev)); e = e + S.state_err(x, torch.as_tensor(X[sl, t + 1], device=dev), ex)
            err[sl] = (e / 10).cpu().numpy()
    return err


def select2():
    """round 2 (user 2026-11-27): score the NEW candidate pool (cands2) with round 1's model wm_err.pt, keep the 4000 largest errors; train on
    round 1 + round 2 (err12.npz, 8000). Budget control: the 8000 largest errors of the ROUND-1 pool under wm_c10g (err8k.npz)"""
    import wm_imag as WI
    d2 = np.load(OUT / "cands2.npz"); e2 = _score(OUT / "wm_err.pt", d2["X"], d2["U"], d2["cfg"].astype(int)); top2 = np.argsort(-e2)[:KEEP]
    d1 = np.load(OUT / "err.npz"); keys = [k for k in d1.files if k != "model_err"]
    np.savez(OUT / "err12.npz", **{k: np.concatenate([d1[k], d2[k][top2]]) for k in keys})
    c1 = np.load(OUT / "cands.npz"); e1 = _score(WI.MODEL, c1["X"], c1["U"], c1["cfg"].astype(int)); top8 = np.argsort(-e1)[:2 * KEEP]
    np.savez(OUT / "err8k.npz", **{k: c1[k][top8] for k in c1.files})
    tp2 = d2["toppled"].astype(bool); tp1 = c1["toppled"].astype(bool)
    out = {"round2_candidates": int(len(e2)), "toppled_share_round2_pool": round(float(tp2.mean()), 4), "toppled_share_round2_top": round(float(tp2[top2].mean()), 4),
           "toppled_share_err8k": round(float(tp1[top8].mean()), 4), "round2_err_median": round(float(np.median(e2)), 3), "round2_threshold": round(float(e2[top2[-1]]), 3)}
    (OUT / "select2.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def select3():
    """round 3 (user 2026-11-28): score the NEW pool (cands3, seeds 110044-110065) with round 2's bigger-share model wm_err12s.pt, keep the
    4000 largest errors; train on round 1 + 2 + 3 (err123.npz, 12000)"""
    d3 = np.load(OUT / "cands3.npz"); e3 = _score(OUT / "wm_err12s.pt", d3["X"], d3["U"], d3["cfg"].astype(int)); top3 = np.argsort(-e3)[:KEEP]
    d12 = np.load(OUT / "err12.npz"); keys = list(d12.files)
    np.savez(OUT / "err123.npz", **{k: np.concatenate([d12[k], d3[k][top3]]) for k in keys})
    tp3 = d3["toppled"].astype(bool)
    out = {"round3_candidates": int(len(e3)), "toppled_share_round3_pool": round(float(tp3.mean()), 4), "toppled_share_round3_top": round(float(tp3[top3].mean()), 4),
           "round3_err_median": round(float(np.median(e3)), 3), "round3_threshold": round(float(e3[top3[-1]]), 3)}
    (OUT / "select3.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def cmp():
    """the three arms: wm_diag analyse (WMDIAG_TAG=_errcmp) + Fig. A topplers / non-topplers + each model's fit on each arm's data + gates"""
    import torch
    import wm_diag as WD
    import wm_imag as WI
    WD.analyse()
    t = np.load(OUT / "traj.npz"); X = t["X"].reshape(-1, 11, t["X"].shape[-1]); U = t["U"].reshape(-1, 20, 4); top = t["toppled"].ravel().astype(bool)
    ci = P.ALL_CONFIGS.index("B"); res = {}
    arms = os.environ.get("WME_ARMS", "shape,err,rnd").split(",")
    for arm in arms:
        path = OUT / f"wm_{arm}.pt"; wm = WI.load_wm(path, "cpu"); x = torch.as_tensor(X[:, 0]); cf = torch.full((len(X),), ci)
        with torch.no_grad():
            for s in range(10):
                x = wm.step(x, cf, torch.as_tensor(U[:, 2 * s:2 * s + 2]))
        tl = WD.tilt_of(x.numpy()); pt = tl >= P.TOPPLE_DEG
        g = json.loads((OUT / f"gate_wm_{arm}.json").read_text())
        res[arm] = {"figA_topplers_reproduced": round(float(pt[top].mean()), 3), "figA_non_topplers_upright": round(float((~pt[~top]).mean()), 3),
                    "figA_frozen_10_45": int(((tl > 10) & (tl < 45)).sum()), "play_recall": g["recall"], "play_precision": g["precision"],
                    "fit": {data: WS.own_fit(path, OUT / f"{data}.npz") for data in os.environ.get("WME_FITS", "shape,err,rnd").split(",")}}
    (OUT / f"errcmp{CTAG}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"cands": lambda: cands(int(a[1]) if len(a) > 1 else 6), "select": select, "select2": select2, "select3": select3, "cmp": cmp}[a[0]]()
