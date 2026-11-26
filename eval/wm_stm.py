"""'States that matter' (user 2026-11-25; side comparison, NOT part of the RSS submission; pnp_protocol state_filter_v2 states_that_matter).
The learned world model could not tip a block over (Fig. A real vs WM: 83% vs 14% of copies topple) and the critic never learned the
fall-back boundary (play: 3071 forward vs 92 fall-back topple examples). One change each: the training data.
  record [procs]   generic play v2 on the TRAINING layouts c000-c009 and seeds (110000-110179, as wm_play / the C10g critic), re-run
                   with every 2nd decision forked into 8 copies: each copy restores the decision's exact state, shifts every neighbour's xy
                   by a perception-error draw (N(0, s) + N(0, s/3), s = P.PERC_SIGMA; draws that interpenetrate rejected, up to 10 tries),
                   executes the episode's own next 20 NOMINAL commands (the play plans, hold if the episode ended) minus a fresh
                   execution-noise snippet per 8 commands, then holds still 10 commands. Per command the state (pnp_sdata) is kept.
                   Ground truth per copy: a failure kind (definition v2, as the filter scores) present at the end that was not at the start.
                   For copies that go wrong, the full simulator state every 2nd command before the first failure command is also kept
                   (critic start states). -> results/program_b/wm_stm/raw/<config>_<seed>.npz, then merged per layout.
  train <out.pt> [steps]   wm_imag's model, loss, optimiser and steps; data = play windows + copy windows. Each batch of 256: 128 uniform
                   over all windows, 64 from copies of decisions where >= 1 copy went wrong, 64 from the RARE BRANCH (ground truth:
                   in decisions where 1-7 of 8 copies went wrong, the minority group's copies; both groups at 4 / 4).
  gate <model.pt>  wm_imag.gate (same val windows), written to results/program_b/wm_stm/gate_<stem>.json
  starts           critic start cache playg2_c10m = the C10g play starts + as many pre-failure copy states (drawn evenly over layouts
                   and copies), i.e. half the start draws are states where something is about to go wrong
env (record): PNP_NOBJ=8 PNP_VARY=1 GP_STOP_AT_FAIL=1 PNP_LAYOUTS=@layouts_clutter:10"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/program_b/wm_stm"
RAW = OUT / "raw"
SEEDS = range(110000, 110180)
STRIDE, COPIES, MOVE, HOLD = 2, 8, 20, 10
KEYS = ("qpos", "qvel", "ctrl", "warm", "time", "target", "orientation", "gripper")


def _shift(P, sim, rng):
    m, d = sim.model, sim.data; s = P.PERC_SIGMA; base = d.qpos.copy(); best = (np.inf, None); tracked = set(sim.bodies)
    for _ in range(10):
        d.qpos[:] = base
        for b in sim.bodies[1:]:
            a = P.adr(sim, b); d.qpos[a:a + 2] += rng.normal(0, s, 2) + rng.normal(0, s / 3, 2)
        sim.mj.mj_forward(m, d); pen = 0.0
        for c in d.contact[:d.ncon]:
            if m.geom_bodyid[c.geom1] in tracked or m.geom_bodyid[c.geom2] in tracked:
                pen = max(pen, -float(c.dist))
        if pen < best[0]:
            best = (pen, d.qpos.copy())
        if pen <= 1e-3:
            break
    d.qpos[:] = best[1]; sim.mj.mj_forward(m, d)


def _sf(P, sim):
    """failure definition v2 (pnp_ibe.scored_failure, copied to avoid importing the filter): pnp_task.failure kinds + picked object tipped"""
    _, kinds = P.failure(sim); kinds = dict(kinds); kinds["object_tipped"] = bool(P.tilts(sim)[0] >= P.TOPPLE_DEG)
    return kinds


def _full(sim):
    dd = sim.data
    return (dd.qpos.copy(), dd.qvel.copy(), dd.ctrl.copy(), dd.qacc_warmstart.copy(), dd.time, np.array(sim.target), np.array(sim.orientation), float(sim.gripper))


def job(args):
    config, seed = args
    out = RAW / f"{config}_{seed}.npz"
    if out.exists():
        return config, seed, "exists"
    import generic_play as G
    import pnp_sdata as SD
    import pnp_task as P
    import uncertainty_monitor_dev as um
    snips = np.load(um.BENCH)["snippets"]; ci = P.ALL_CONFIGS.index(config)
    sim = P.PnpSim(config); rec = []
    try:
        G.episode(sim, seed, 1.0, rec)
        S, A, DEC, CP, WR, ST = [], [], [], [], [], {k: [] for k in KEYS + ("phase",)}
        for c in range(0, len(rec), STRIDE):
            snap = rec[c]["snap"]; nominal = [rec[i]["plan"][j] for i in range(c, min(c + 3, len(rec))) for j in range(8)][:MOVE]
            for k in range(COPIES):
                rng = np.random.default_rng([2026112501, ci, seed, c, k]); P.restore(sim, snap); start = _sf(P, sim); _shift(P, sim, rng)
                s, a, full, onset = [SD.state(sim)], [], [_full(sim)], None
                for i in range(MOVE + HOLD):
                    if i % 8 == 0:
                        nz = snips[rng.integers(len(snips))]
                    if i < MOVE and i < len(nominal):
                        u = np.asarray(nominal[i], np.float32).copy(); u[:3] -= nz[i % 8]
                    else:
                        u = np.asarray(P.hold_action(sim), np.float32)
                    sim.execute(u); a.append(u[:4].copy()); s.append(SD.state(sim))
                    if onset is None:
                        kinds = _sf(P, sim)
                        if any(kinds[q] and not start[q] for q in kinds):
                            onset = i
                        elif i % 2 == 1:
                            full.append(_full(sim))
                end = _sf(P, sim); wrong = any(end[q] and not start[q] for q in end)
                S.append(np.stack(s)); A.append(np.stack(a)); DEC.append(c); CP.append(k); WR.append(wrong)
                if wrong:
                    for f in full:
                        for key, v in zip(KEYS, f):
                            ST[key].append(v)
                        ST["phase"].append(rec[c]["phase"])
        RAW.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, s=np.array(S, np.float32), a=np.array(A, np.float32), dec=np.array(DEC), copy=np.array(CP), wrong=np.array(WR),
                 **{f"start_{k}": np.array(v) for k, v in ST.items()})
        tmp.replace(out)
        return config, seed, f"{len(S)} copies, {int(np.sum(WR))} wrong"
    finally:
        sim.close()


def record(procs):
    import multiprocessing as mp
    import pnp_task as P
    jobs = [(c, s) for c in P.CONFIGS for s in SEEDS]; t0 = time.time(); n = 0
    with mp.get_context("spawn").Pool(procs) as pool:
        for c, s, msg in pool.imap_unordered(job, jobs):
            n += 1
            if n % 50 == 0 or n == len(jobs):
                print(n, "/", len(jobs), c, s, msg, "wall_s", round(time.time() - t0), flush=True)


def load_copies():
    import pnp_task as P
    eps, meta = [], []
    for f in sorted(RAW.glob("c*_*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        config, seed = f.stem.split("_"); d = np.load(f); ci = P.ALL_CONFIGS.index(config)
        if len(d["s"]) == 0:
            continue
        nw = {}
        for dec, w in zip(d["dec"], d["wrong"]):
            nw[int(dec)] = nw.get(int(dec), 0) + int(w)
        for i in range(len(d["s"])):
            w, n = bool(d["wrong"][i]), nw[int(d["dec"][i])]
            rare = 0 < n < COPIES and (n == COPIES // 2 or (w and n < COPIES // 2) or (not w and n > COPIES // 2))
            eps.append((int(seed), ci, d["s"][i], d["a"][i])); meta.append((n > 0, rare))
    return eps, np.array(meta, bool).reshape(-1, 2)


def train(out, steps):
    import torch
    import wm_imag as WI
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    S, toknet, WMc = WI.arch()
    dev = "cuda" if os.environ.get("STM_DEVICE") == "cuda" else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); NO = S.NO; U = WI.U
    play = [e for e in WI.load_play() if e[0] < WI.VAL_FROM]; cop, meta = load_copies()
    Wp, Wc = WI.windows(play, U), WI.windows(cop, U)
    xp, cp_, tp, fp = WI.stack(play, Wp, U); xc, cc, tc, fc = WI.stack(cop, Wc, U)
    x0, cmds, tgt, cfg = (torch.as_tensor(np.concatenate([u, v]), device=dev) for u, v in ((xp, xc), (cp_, cc), (tp, tc), (fp, fc))); cmds = cmds.float()
    off = len(Wp); wm_ = meta[Wc[:, 0]]
    matter = off + np.flatnonzero(wm_[:, 0] & ~wm_[:, 1]); rare = off + np.flatnonzero(wm_[:, 1])
    if len(rare) == 0:
        rare = matter
    print(json.dumps({"play_windows": int(len(Wp)), "copy_windows": int(len(Wc)), "matter_windows": int(len(matter)), "rare_windows": int(len(rare)),
                      "copies": len(cop), "copies_matter": int(meta[:, 0].sum()), "copies_rare": int(meta[:, 1].sum()), "device": dev}), flush=True)
    net = toknet(8, out_obj=12).to(dev); m = WMc(net); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); N = len(x0); B = WI.BATCH
    for it in range(steps):
        idx = np.concatenate([rng.integers(N, size=B // 2), rng.choice(matter, B // 4), rng.choice(rare, B // 4)])
        b = torch.as_tensor(idx, device=dev); x = x0[b].clone(); cf = cfg[b]; ex = net.st[cf][..., 5]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0
        for u in range(U):
            x = m.step(x, cf, cmds[b, 2 * u:2 * u + 2]); loss = loss + S.state_err(x, tgt[b, u], ex).mean() * (1.0 if u == 0 else 0.5)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(net.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def gate(path):
    import wm_imag as WI
    g = WI.DATA / "gate.json"; keep = WI.DATA / "gate_wm_c10g.json"
    if g.exists() and not keep.exists():
        shutil.copy(g, keep)
    WI.gate(path); shutil.move(str(g), str(OUT / f"gate_{Path(path).stem}.json"))
    if keep.exists():
        shutil.copy(keep, g)


def starts():
    import pnp_task as P
    src = ROOT / "results/program_b/pnp_vary_state/sim_starts_c000-c009x10_playg2_c10.npz"; dst = src.with_name(src.name.replace("_playg2_c10.npz", "_playg2_c10m.npz"))
    S = dict(np.load(src)); out = dict(S); rng = np.random.default_rng(20261125); rep = {}
    for c in P.CONFIGS:
        files = sorted(RAW.glob(f"{c}_*.npz")); pool = {k: [] for k in KEYS + ("phase", "ep")}
        for f in files:
            d = np.load(f)
            if "start_qpos" not in d.files or len(d["start_qpos"]) == 0:
                continue
            for k in KEYS + ("phase",):
                pool[k].append(d[f"start_{k}"])
            pool["ep"].append(np.full(len(d["start_qpos"]), int(f.stem.split("_")[1])))
        n_play = len(S[f"{c}_qpos"])
        if not pool["qpos"]:
            rep[c] = [n_play, 0]; continue
        P_ = {k: np.concatenate(v) for k, v in pool.items()}; pick = rng.choice(len(P_["qpos"]), n_play, replace=len(P_["qpos"]) < n_play)
        for k in KEYS + ("phase", "ep"):
            out[f"{c}_{k}"] = np.concatenate([S[f"{c}_{k}"], P_[k][pick].astype(S[f"{c}_{k}"].dtype)])
        rep[c] = [n_play, int(len(pick)), int(len(P_["qpos"]))]
    np.savez(dst, **out); print(json.dumps({"dst": str(dst), "play / added / available per layout": rep}), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"record": lambda: record(int(a[1]) if len(a) > 1 else 16), "train": lambda: train(a[1], int(a[2]) if len(a) > 2 else 20000),
     "gate": lambda: gate(a[1]), "starts": starts}[a[0]]()
