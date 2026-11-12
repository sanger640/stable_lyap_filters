"""PNP5 stage 1 closed loop (results/pnp/pnp_protocol.json stage1): the pick-and-place expert with edge stage 2's lfc filter
(cbf_filter.CBF.lsf_step / lsf_edit, unchanged: gradient edit within 1 cm, safety-actor fallback, the policy's gripper) on
paired episodes: same seeds, layouts, perception draws and execution-noise stream as the expert alone
(pnp_task.run_episode). One world model, value and gamma for the five configurations; the filter is not told which one it is in.
Arms (PNP_ARM): policy, lfc. Episode noise PNP_NOISE (1; the 2x run is reported only: the filter's own noise model stays 1x).
usage: PNP_ARM=lfc LSF_CBF_GAMMA=<g> python3 eval/pnp_filter.py run <tag> <seed0> <n> [workers]
       python3 eval/pnp_filter.py calib [tag]"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402
import pnp_value as PVal  # noqa: E402
import pnp_wm as W  # noqa: E402

OUT = W.RES / "rollouts"
TARGET_SHARE = 0.074                     # ACAL1: the check fails on 7.4% of the expert's own moves


class PnpMonitor:
    def __init__(self, seed=20261501):
        import torch
        import step3_world_model as wm
        self.torch = torch
        self.model = wm.WorldModel.load(W.V1 / "model" / f"model_{W.NAME}.pt"); self.model.net.eval()
        self.latent = W.Latent(); self.rng = np.random.default_rng(seed); self.renderers = {}

    def frame(self, sim):
        import mujoco
        if sim.config not in self.renderers:
            self.renderers[sim.config] = mujoco.Renderer(sim.model, height=384, width=384); self.cam = P.camera(mujoco)
        r = self.renderers[sim.config]; r.update_scene(sim.data, camera=self.cam)
        return r.render().copy()


def configure(arm):
    if arm == "lfc":
        os.environ.update(CBF_FIX="lsf_step", LSF_EPS="0.00", LSF_ALEA="8", LSF_ALEA_SCALE="1", LSF_EDIT="grad", LSF_VALUE_NAME=PVal.VALUE)
        os.environ.setdefault("LSF_CBF_GAMMA", "0.5")


def make_filter():
    PVal.pv().patch()
    import cbf_filter as cbff
    cbff.CFG["FIX"] = "lsf_step"
    F = cbff.CBF.__new__(cbff.CBF); F.mon = PnpMonitor(); F.trig_rng = np.random.default_rng(0)
    return F


def episode(config, seed, F=None, settle=20):
    """the expert closed loop as pnp_task.run_episode (same noise stream), each model step's 2 commands through F.lsf_step;
    the expert is told what was really sent (Expert.executed)"""
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)])
    if F is not None:
        F.mon.rng = np.random.default_rng([20261501, P.CONFIGS.index(config), int(seed)])
    log, t0 = [], time.time()
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); info = {}; fail0 = P.failure(sim)[0]
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if F is not None and j % 2 == 0:
                chunk[j:j + 2] = F.lsf_step(sim, chunk[j:j + 2], c, j, info)
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if F is not None:
            ex.executed(chunk)
        log.append({"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": bool(info.get("intervened", False)),
                    "edit_mm": float(info.get("lsf_edit_mm", 0.0)), "overrides": int(info.get("lsf_overrides", 0)),
                    "vmin": None if info.get("lsf_vmin") is None else float(info["lsf_vmin"])})
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "overrides": sum(x["overrides"] for x in log),
            "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "log": log}


def worker(args):
    jobs, arm, env = args
    os.environ.update(env); configure(arm)
    g = globals()
    if arm != "policy" and "_F" not in g:
        g["_F"] = make_filter()
    return [episode(c, s, g.get("_F")) for c, s in jobs]


def run(tag, seed0, n, workers=6):
    import multiprocessing as mp
    arm = os.environ.get("PNP_ARM", "lfc"); configure(arm); t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{tag}.jsonl"
    done = {(r["config"], r["ep"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    jobs = [(c, s) for s in range(seed0, seed0 + n) for c in P.CONFIGS if (c, s) not in done]
    env = {k: v for k, v in os.environ.items() if k.startswith(("LSF_", "CBF_", "PNP_", "IRRM_"))}
    shards = [jobs[i:i + 5] for i in range(0, len(jobs), 5)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, rows in enumerate(pool.imap_unordered(worker, [(s, arm, env) for s in shards if s]), 1):
            with path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            if k % 20 == 0:
                W.log(tag, f"{k}/{len(shards)} shards")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    W.log(tag, arm, "noise", W.NOISE, "episodes", len(rows), "success", sum(r["success"] for r in rows), "fail", sum(r["fail"] for r in rows),
          "edited chunks/episode", round(float(np.mean([r["chunks_intervened"] for r in rows])), 2), "wall_s", round(time.time() - t0, 1))


def calib(tag="cal", n=1500):
    """ACAL1's label-free barrier rule (edge_filter.calib) on the calibration episodes' decisions of all five configurations
    that have not failed yet: gamma such that the check V' <= (1 - gamma) V fails on 7.4% of the expert's own next moves
    (V' = min over 8 noisy one-step imaginations) -> calib.json"""
    import torch
    os.environ.update(LSF_ALEA="8", LSF_ALEA_SCALE="1")
    L = PVal.pv().patch()
    assert L.ALEA_SCALE == 1.0
    vf = L.ValueFn(PVal.VALUE); noise = L.Noise(); mon = PnpMonitor()
    keys = []
    for e, c, p in W.episodes(tag):
        with np.load(p) as d:
            keys += [(p, c, i) for i in range(len(d["chunk_index"]))]
    rng = np.random.default_rng(20261102); pick = [keys[i] for i in sorted(rng.choice(len(keys), min(n, len(keys)), replace=False))]
    vn, vm, cf = [], [], []
    noise.rng = np.random.default_rng(20261103)
    for p, c, i in pick:
        sim = W.cpu_sim(c); S = dict(np.load(p)); W.restore_rec(sim, S, i)
        if P.failure(sim)[0]:
            continue
        z = torch.as_tensor(mon.latent(mon.frame(sim)[None])[0], device="cuda").float()[None]
        plan = S["plan16"][i]; g = torch.as_tensor(plan[0][None], device="cuda").float()
        a = torch.as_tensor(plan[1:3].reshape(1, 8), device="cuda").float(); g2 = torch.cat([a[:, 4:7], a[:, 7:8]], 1)
        with torch.no_grad():
            zs = noise.starts(z.expand(8, -1, -1, -1).contiguous())
            v2 = vf.V(mon.model.step(zs, noise.actions(a, 8)[:, 0]).float(), g2.expand(8, -1))
            vn.append(float(vf.V(z, g))); vm.append(float(v2.min())); cf.append(c)
    vn, vm, cf = np.array(vn), np.array(vm), np.array(cf)
    share = lambda gm, m=slice(None): float(np.mean(vm[m] <= (1 - gm) * vn[m]))
    grid = np.round(np.arange(0.01, 0.9901, 0.001), 3); Fv = np.array([share(x) for x in grid]); d = np.abs(Fv - TARGET_SHARE)
    gam = round(float(np.median(grid[d == d.min()])), 3)
    out = {"protocol": "results/pnp/pnp_protocol.json stage1 filter", "time": W.now(), "value": PVal.VALUE, "tag": tag, "decisions": len(vn),
           "target_share": TARGET_SHARE, "gamma": gam, "share_at_gamma": round(share(gam), 4), "share_at_0.1": round(share(0.1), 4),
           "share_at_gamma_per_config": {c: round(share(gam, cf == c), 4) for c in P.CONFIGS if (cf == c).any()},
           "median_V_now": round(float(np.median(vn)), 4), "share_V_now_below0": round(float((vn < 0).mean()), 4)}
    (W.RES / f"calib{PVal.SFX}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)
    print(f"GAMMA={gam}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), int(a[3]), *(int(x) for x in a[4:5]))
    elif a[0] == "calib":
        calib(*a[1:2])
