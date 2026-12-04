"""On-site specialisation test (pnp_protocol state_filter_v2.wm_gso.site_specialisation; user 2026-12-01: "yes design ok, start
recording the on-site data now"). Question: does a world model specialised to ONE scene reach the simulator copies' protection there?
  record <layout> <seed0> <n> <procs>   on-site data on one layout: n task episodes of the scripted policy (1x execution noise, its own
      perception), recorded command by command (play format), plus near-miss bundles at every decision where the hand is near an
      object: 6 variants of the next 2 s from the same state and execution noise, shaped like the filter's imagination (the 2-command
      move, the policy carrying on, then holding still): 0 = as planned, 1-3 = the move offset like an edit (wm_gso._offset),
      4-5 = a fresh perception draw of the policy. Bundles kept if mixed (some variants fail) or with prob. 0.25 (as wm_gso).
      Episodes from the last 10% of seeds go to a held-out file. -> results/program_b/wm_gso/site/<layout>_{play,bundles,held}.npz
  finetune <layout> <out.pt> <steps>    v3 warm-started from wm_v3.pt, wm_v3's loop and loss unchanged, data = this layout's on-site
      play + bundles only
Layouts: t* (clutter test, built in), h* (gen_heldout), k* (pnp_heldobj); registered at import from env SITE_LAYOUT.
usage: PNP_NOBJ=8 PNP_VARY=1 SITE_LAYOUT=t3 python3 eval/wm_site.py record t3 300000 200 8"""
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_L = os.environ.get("SITE_LAYOUT", "")
if _L.startswith("h"):
    import gen_heldout  # noqa: E402,F401  (registers h00-h49)
elif _L.startswith("k"):
    import pnp_heldobj  # noqa: E402,F401  (registers k00-k19, patches scene_xml)
import pnp_task as P  # noqa: E402
import wm_gso as G  # noqa: E402

OUT = G.OUT / "site"
K, WIN, KEEP_UNIFORM, HELD_FRAC = 6, 20, 0.25, 0.1


def _variant(sim, rec, nz, kind, off, rng):
    """from a recorded decision: the 2-command move (+ off for kind 1), the policy's own continuation to 10 commands, hold 10"""
    sim.restore(rec["snap"]); ex = rec["expert"].clone(rec["ex"], np.random.default_rng(rng.integers(1 << 30)))
    p0 = ex.plan(sim)                                   # advances the clone past this chunk, as in the real episode
    chunk = rec["chunk"].copy() if kind != 2 else p0[:8].copy()
    if kind == 1:
        chunk[:2, :3] += off
    t0, z0 = P.tilts(sim).copy(), sim.data.xpos[sim.bodies][:, 2].copy(); xs = [G.state2(sim)]; us = []
    for c in range(WIN):
        if c < 8:
            u = chunk[c].copy()
        elif c == 8:
            nxt = ex.plan(sim)[:2].copy(); u = nxt[0].copy()
        elif c == 9:
            u = nxt[1].copy()
        else:
            u = P.hold_action(sim)
        u[:3] -= nz[c]; us.append(u); sim.execute(u)
        if c % 2 == 1:
            xs.append(G.state2(sim))
    return np.stack(xs), np.stack(us), G.new_failures(sim, t0, z0)


def job(args):
    """one task episode on `config`: play-format record + near-miss bundles at its decisions"""
    import uncertainty_monitor_dev as um
    import pnp_wm as W
    config, seed = args; r = np.random.default_rng([20261201, 7, int(seed)]); snips = np.load(um.BENCH)["snippets"]
    sim = P.PnpSim(config); S, A = [], []; ex0 = type(sim).execute

    def ex(a, _s=sim):
        if not S:
            S.append(G.state2(_s))
        out = ex0(_s, a); A.append(np.asarray(a, np.float32)[:4].copy()); S.append(G.state2(_s)); return out
    sim.execute = ex; rec = []
    try:
        res = P.run_episode(sim, seed, W.NOISE, rec)
    finally:
        del sim.execute
    st = G.static2(sim); X, U, M = [], [], []; nb = mixed = 0
    for k, d in enumerate(rec):
        sim.restore(d["snap"]); hp = sim.data.site_xpos[sim.site]; pos = sim.data.xpos[sim.bodies]
        if not (np.min(np.linalg.norm(pos[:, :2] - hp[:2], axis=1)) < 0.08 and hp[2] < P.TABLE_Z + 0.18):
            continue
        nz = np.concatenate([snips[r.integers(len(snips))][:8] for _ in range(3)])[:WIN] * W.NOISE
        out = [_variant(sim, d, nz, kd, G._offset(r), r) for kd in (0, 1, 1, 1, 2, 2)]
        f = np.array([bool(o[2].any()) for o in out]); nb += 1; mx = 0 < f.sum() < K; mixed += int(mx)
        if mx or r.random() < KEEP_UNIFORM:
            for v, (x, u, nf) in enumerate(out):
                X.append(x); U.append(u); M.append((seed, k, v, float(nf.any()), float(mx)))
    sim.renderer.close(); sim.segment_renderer.close()
    return {"seed": int(seed), "s": np.stack(S), "a": np.stack(A), "static": st, "res": {k: res[k] for k in ("success", "fail")},
            "X": np.stack(X) if X else None, "U": np.stack(U) if U else None, "M": np.array(M), "bundles": nb, "mixed": mixed}


def record(config, seed0, n, procs):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); got = []
    with mp.get_context("spawn").Pool(procs) as pool:
        for i, g in enumerate(pool.imap_unordered(job, [(config, s) for s in range(seed0, seed0 + n)], chunksize=1)):
            got.append(g)
            if i % 20 == 0:
                print(config, "episodes", i + 1, "of", n, "wall_s", round(time.time() - t0), flush=True)
    got.sort(key=lambda g: g["seed"]); cut = seed0 + int(round(n * (1 - HELD_FRAC))); summ = {"layout": config, "episodes": n}
    for part, sel in (("train", [g for g in got if g["seed"] < cut]), ("held", [g for g in got if g["seed"] >= cut])):
        lens = [len(g["a"]) for g in sel]
        if part == "train":
            np.savez(OUT / f"{config}_play.npz", s=np.concatenate([g["s"] for g in sel]), a=np.concatenate([g["a"] for g in sel]),
                     ep_start=np.r_[0, np.cumsum(lens)], seed=np.array([g["seed"] for g in sel]), static=sel[0]["static"])
        b = [g for g in sel if g["X"] is not None]
        if not b:
            summ[part] = {"episodes": len(sel), "windows": 0}; continue
        M = np.concatenate([g["M"] for g in b])
        np.savez(OUT / f"{config}_{'bundles' if part == 'train' else 'held'}.npz", X=np.concatenate([g["X"] for g in b]),
                 U=np.concatenate([g["U"] for g in b]), S=np.repeat(sel[0]["static"][None], len(M), 0), scene=M[:, 0], bundle=M[:, 1],
                 variant=M[:, 2], fail=M[:, 3], mixed=M[:, 4], worker=np.zeros(len(M)))
        summ[part] = {"episodes": len(sel), "commands": int(sum(lens)), "policy_fail": int(sum(g["res"]["fail"] for g in sel)),
                      "decisions_bundled": int(sum(g["bundles"] for g in sel)), "mixed_bundles": int(sum(g["mixed"] for g in sel)),
                      "windows": int(len(M)), "fail_share": round(float(M[:, 3].mean()), 4)}
    summ["wall_s"] = round(time.time() - t0, 1); (OUT / f"{config}_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ), flush=True)


def finetune(config, out, steps):
    import torch
    import wm_v2 as V
    import wm_v3 as W3
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    d = np.load(OUT / f"{config}_play.npz"); st = d["ep_start"]
    eps = [(int(d["seed"][e]), d["static"], d["s"][st[e] + e:st[e + 1] + e + 1], d["a"][st[e]:st[e + 1]]) for e in range(len(st) - 1)]
    to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = [to(v) for v in V.bundle_windows(str(OUT / f"{config}_bundles.npz"))]
    nt = W3.net().to(dev); nt.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); m = W3.WMv3(nt)
    opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time(); B = V.B_PLAY + V.B_NEW; NO, D1 = W3.NO, W3.D1
    print("site finetune", config, "play windows", len(P0[0]), "bundle windows", len(N0[0]), "from wm_v3.pt", flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=V.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=V.B_NEW), device=dev)
        x, cm, tg, s_ = (torch.cat([p[b0], n_[b1]]) for p, n_ in zip(P0, N0)); x = x.clone(); ex = s_[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(V.U):
            x = m.step(x, s_, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
        loss = lo + lh
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 1000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(float(lo), 4), "hand", round(float(lh), 4), "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "record":
        record(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 8)
    elif a[0] == "finetune":
        finetune(a[1], a[2], int(a[3]))
