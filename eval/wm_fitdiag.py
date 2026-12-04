"""Why does the world model damp falls even on its own training windows? (pnp_protocol state_filter_v2 wm_gso.fit_diagnosis, user
2026-11-30 "go ahead with d2 and d2b"). Context: wm_v3 / B predict real topplers at 51-55 deg on training windows and on validation
alike (true ~86 deg), so it is a fitting problem, not generalisation. Two cheap tests before any architecture work:

  overfit <out.pt> <steps> <U> <data.npz>   D2: wm_v3's network, step, loss and input noise, trained ONLY on the 3,072 windows of
                                            data.npz (trainsub3k, already part of v3's training data), batch 384, U-step rollouts
                                            fully on its own predictions (U=4 as v3: sub-windows at every start; U=10: whole 2 s windows)
  damp <model.pt> <data.npz>...             mean predicted vs true tilt of real topplers over 10-step rollouts (as the round-1 damping metric)
  sens <bundles> <procs> <out.json>         D2b: fresh near-miss bundles (wm_gso generator, new seeds); every variant re-run 8x from the
                                            same start nudged at two levels: L1 objects xy 0.1 mm + yaw 0.1 deg; L2 = v3's training input
                                            noise (objects xy 0.5 mm, linear and angular velocity 0.01). Same commands, same execution noise.
                                            L0 = no nudge (determinism control: must give 0 flips).
                                            -> outcome flip rates and the perturbation-averaged tilt of real topplers (what a squared-error
                                            model would learn if the start does not decide the outcome)
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import wm_gso as G  # noqa: E402
import wm_v2 as V  # noqa: E402
import wm_v3 as W3  # noqa: E402

NO, D1 = V.NO, V.D1


def windows(path, U):
    d = np.load(path); X, Uc, S = d["X"], d["U"], d["S"]; x0, cm, tg, st = [], [], [], []
    for t in range(X.shape[1] - U):
        x0.append(X[:, t]); cm.append(Uc[:, 2 * t:2 * t + 2 * U]); tg.append(X[:, t + 1:t + 1 + U]); st.append(S)
    return np.concatenate(x0), np.concatenate(cm), np.concatenate(tg), np.concatenate(st)


def overfit(out, steps, U, data):
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0); to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    N0 = [to(v) for v in windows(data, U)]; B = V.B_PLAY + V.B_NEW
    nt = W3.net().to(dev); m = W3.WMv3(nt); opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time()
    print("D2 overfit: windows", len(N0[0]), "U", U, "batch", B, "steps", steps, flush=True)
    for it in range(steps):
        b = torch.as_tensor(rng.integers(len(N0[0]), size=B), device=dev)
        x, cm, tg, st = (n[b] for n in N0); x = x.clone(); ex = st[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(U):
            x = m.step(x, st, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
        loss = lo + lh
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(float(lo), 4), "hand", round(float(lh), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def damp(path, data):
    import torch
    d = np.load(data); X, Uc, S = d["X"], d["U"], d["S"]; f = d["fail"].astype(bool); dev = os.environ.get("WM_DEV", "cuda"); wm = W3.load(path, dev); out = []
    for i0 in range(0, len(X), 2048):
        sl = slice(i0, min(len(X), i0 + 2048)); x = torch.as_tensor(X[sl, 0], device=dev); st = torch.as_tensor(S[sl], device=dev)
        with torch.no_grad():
            for t in range(X.shape[1] - 1):
                x = wm.step(x, st, torch.as_tensor(Uc[sl, 2 * t:2 * t + 2], device=dev))
        out.append(x[:, :NO * 13].cpu().numpy().reshape(-1, NO, 13))
    o1 = np.concatenate(out); o0 = X[:, 0, :NO * 13].reshape(-1, NO, 13); oT = X[:, -1, :NO * 13].reshape(-1, NO, 13); ex = S[..., 12] > 0.5
    tt = V._tilt(oT) - V._tilt(o0); tp = V._tilt(o1) - V._tilt(o0); top = ex & (tt > 30) & f[:, None]
    return {"toppling_objects": int(top.sum()), "mean_true_tilt_deg": round(float(tt[top].mean()), 1), "mean_pred_tilt_deg": round(float(tp[top].mean()), 1),
            "share_pred_over_60deg": round(float((tp[top] > 60).mean()), 3)}


# ------------------------------------------------------------------------------------------------ D2b sensitivity
R = 8
LEVELS = {"L0": dict(xy=0.0, yaw=0.0, v=0.0), "L1": dict(xy=0.0001, yaw=np.radians(0.1), v=0.0), "L2": dict(xy=0.0005, yaw=0.0, v=0.01)}


def _nudge(sim, r, lv):
    import pnp_task as P
    m, d = sim.model, sim.data
    for b in sim.bodies:
        a = P.adr(sim, b); dv = m.jnt_dofadr[m.body_jntadr[b]]
        d.qpos[a:a + 2] += r.normal(0, lv["xy"], 2)
        if lv["yaw"]:
            h = r.normal(0, lv["yaw"]) / 2; q = d.qpos[a + 3:a + 7].copy(); w, z = np.cos(h), np.sin(h)
            d.qpos[a + 3:a + 7] = [w * q[0] - z * q[3], w * q[1] - z * q[2], w * q[2] + z * q[1], w * q[3] + z * q[0]]
        if lv["v"]:
            d.qvel[dv:dv + 6] += r.normal(0, lv["v"], 6)
    sim.mj.mj_forward(m, d)


def _run(sim, ag, snap, nz, kind, off, nudge=None):
    """as wm_gso._variant, optionally nudging the objects right after the restore -> (new failure any, per-object tilt change)"""
    import copy
    import pnp_task as P
    P.restore(sim, snap)
    if nudge is not None:
        _nudge(sim, *nudge)
    a = copy.copy(ag); a.wps = list(ag.wps); a.r = np.random.default_rng(0); a.sim = sim
    if kind == 2:
        a.shift = np.r_[off[:2], 0.0]
    t0, z0 = P.tilts(sim).copy(), sim.data.xpos[sim.bodies][:, 2].copy()
    for c in range(G.WIN):
        u = a.next().copy()
        if kind == 1 and c < 2:
            u[:3] += off
        u[:3] -= nz[c]; sim.execute(u)
    return bool(G.new_failures(sim, t0, z0).any()), (P.tilts(sim) - t0)


def sens_job(args):
    import uncertainty_monitor_dev as um
    import pnp_task as P
    import pnp_wm as W
    wid, quota = args; r = np.random.default_rng([20261130, 7, wid]); snips = np.load(um.BENCH)["snippets"]; rows = []; kept = 0
    while kept < quota:
        spec = G.sample_scene(r, "train"); sim = G.gso_sim(spec, f"s{wid}")
        if not G.settle(sim):
            continue
        ag = G.Agent(sim, r)
        for c in range(G.EP_CMDS):
            d = sim.data; hp = d.site_xpos[sim.site]; pos = d.xpos[sim.bodies]
            near = min(np.linalg.norm(pos[i, :2] - hp[:2]) - spec[i]["r"] for i in range(len(spec))) < 0.04 and hp[2] < P.TABLE_Z + 0.18
            if c % 10 == 5 and near and kept < quota:
                snap = P.snapshot(sim); nz = np.concatenate([snips[r.integers(len(snips))][:8] for _ in range(3)])[:G.WIN] * W.NOISE
                ag_state = (list(ag.wps), ag.i, ag.wait, ag.kind); vs = [(k, G._offset(r)) for k in (0, 1, 1, 1, 2, 2)]
                base = [_run(sim, ag, snap, nz, k, o) for k, o in vs]; fb = np.array([b[0] for b in base])
                if 0 < fb.sum() < G.K or r.random() < G.KEEP_UNIFORM:
                    for (k, o), (f0, t0) in zip(vs, base):
                        row = {"fail": f0, "tilt": t0.round(2).tolist(), "mixed": bool(0 < fb.sum() < G.K)}
                        for name, lv in LEVELS.items():
                            rr = [_run(sim, ag, snap, nz, k, o, (r, lv)) for _ in range(R)]
                            row[name] = {"fail": [x[0] for x in rr], "tilt": [x[1].round(2).tolist() for x in rr]}
                        rows.append(row)
                    kept += 1
                P.restore(sim, snap); ag.wps, ag.i, ag.wait, ag.kind = ag_state
            if c % 8 == 0:
                nzm = snips[r.integers(len(snips))] * W.NOISE
            u = ag.next().copy(); u[:3] -= nzm[c % 8]; sim.execute(u)
            t = P.tilts(sim); z = sim.data.xpos[sim.bodies][:, 2]
            if (t >= P.TOPPLE_DEG).any() or (z < P.TABLE_Z - 0.02).any():
                break
    return rows


def sens(bundles, procs, out):
    import multiprocessing as mp
    t0 = time.time(); per = -(-bundles // procs)
    with mp.get_context("spawn").Pool(procs) as pool:
        rows = sum(pool.map(sens_job, [(w, per) for w in range(procs)]), [])
    Path(out).with_suffix(".rows.json").write_text(json.dumps(rows))
    res = {"bundles": bundles, "variants": len(rows), "wall_s": round(time.time() - t0, 1)}
    f0 = np.array([x["fail"] for x in rows])
    for name in LEVELS:
        fr = np.array([x[name]["fail"] for x in rows]); flip = (fr != f0[:, None]).mean(1)
        tb, tp = [], []                                   # real topplers in the unperturbed run: base tilt vs mean over the nudged re-runs
        for x in rows:
            if x["fail"]:
                t = np.array(x["tilt"]); tn = np.array(x[name]["tilt"]).mean(0)
                for i in np.flatnonzero(t > 30):
                    tb.append(t[i]); tp.append(tn[i])
        tb, tp = np.array(tb), np.array(tp)
        res[name] = {"flip_rate_all": round(float(flip.mean()), 4), "flip_rate_failing": round(float(flip[f0].mean()), 4),
                     "flip_rate_safe": round(float(flip[~f0].mean()), 4), "windows_any_flip": round(float((flip > 0).mean()), 4),
                     "failing_any_flip": round(float((flip[f0] > 0).mean()), 4), "topplers": int(len(tb)),
                     "mean_true_tilt_deg": round(float(tb.mean()), 1) if len(tb) else None,
                     "mean_nudged_average_tilt_deg": round(float(tp.mean()), 1) if len(tp) else None}
    res["fail_share"] = round(float(f0.mean()), 4)
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "overfit":
        overfit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif c == "damp":
        for p in sys.argv[3:]:
            print(sys.argv[2].split("/")[-1], p.split("/")[-1], json.dumps(damp(sys.argv[2], p)), flush=True)
    elif c == "sens":
        sens(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
