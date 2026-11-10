"""POUR stage 2 closed loop (results/pour/pour_protocol.json stage2): the pour expert with Jenga's per-model-step filter
(cbf_filter.CBF.lsf_step / lsf_edit, unchanged) on paired episodes (same seeds, perception draws and execution noise as the
expert alone, eval/pour_task.run_episode's noise stream).
Arms (POUR_ARM):
  policy      the expert alone
  lfc         Jenga's lfc000 filter: least-restrictive gradient edit of the expert's 2 commands under the CBF condition
              h(z') >= (1 - gamma) h(z), h = V (eps 0), 8 noisy one-step imaginations, safety-actor fallback unless
              LSF_NO_FALLBACK=1; value LSF_VALUE_NAME (pour LSF folder), gamma LSF_CBF_GAMMA
  uni         UNISafe (labelled): switch to the safety actor when min V(z') <= 0.30 (Jenga's lsfa030), value value_punisafe.pt
Monitor = model_POUR, the pour camera and PCA latent, Gauss-TE perceived starts (pour_value.patch()).
usage: POUR_ARM=lfc LSF_VALUE_NAME=value_pnsif16.pt LSF_CBF_GAMMA=0.1 python3 eval/pour_filter.py run <tag> <seed0> <n> [workers]
       -> results/pour/rollouts/<tag>.jsonl (one row per episode)"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
OUT = ROOT / "results/pour/rollouts"


class PourMonitor:
    def __init__(self, seed=20261501):
        import torch
        import pour_value as PV
        import pour_wm as W
        import step3_world_model as wm
        self.torch = torch
        self.model = wm.WorldModel.load(PV.WM); self.model.net.eval()
        self.latent = W.Latent(); self.rng = np.random.default_rng(seed); self.renderer = None

    def frame(self, sim):
        import mujoco
        import pour_wm as W
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, height=384, width=384); self.cam = W.camera(mujoco)
        self.renderer.update_scene(sim.data, camera=self.cam)
        return self.renderer.render().copy()


def configure(arm):
    if arm == "lfc":
        os.environ.update(CBF_FIX="lsf_step", LSF_EPS="0.00", LSF_ALEA="8", LSF_EDIT="grad")
        os.environ.setdefault("LSF_CBF_GAMMA", "0.5"); os.environ.setdefault("LSF_VALUE_NAME", "value_pnsif16.pt")
    elif arm == "uni":
        os.environ.update(CBF_FIX="lsf_step", LSF_EPS="0.30", LSF_ALEA="8", LSF_VALUE_NAME="value_punisafe.pt")
        for k in ("LSF_EDIT", "LSF_CBF_GAMMA"):
            os.environ.pop(k, None)


def make_filter():
    import pour_value as PV
    PV.patch()
    import cbf_filter as cbff
    cbff.CFG["FIX"] = "lsf_step"
    F = cbff.CBF.__new__(cbff.CBF); F.mon = PourMonitor(); F.trig_rng = np.random.default_rng(0)
    return F


def episode(seed, F=None, settle=20):
    """expert closed loop as pour_task.run_episode (same noise stream), each model step's 2 commands through F.lsf_step"""
    import pour_task as P
    import pour_wm as W
    import uncertainty_monitor_dev as um
    g = globals()
    if "_SIM" not in g:
        P.set_bowl(W.BOWL_MM); g["_SIM"] = P.PourSim()
    sim = g["_SIM"]; sim.reset(seed); ex = P.Expert(seed)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
    if F is not None:
        F.mon.rng = np.random.default_rng([20261501, seed])
    d4 = os.environ.get("LSF_D4") == "1"       # stage2_tilt: the filter may edit the tilt; the expert resumes its ramp from the
    if d4:                                     # tilt actually commanded (identical to its step counter when nothing is edited)
        sim.cur4 = lambda: float(W.tilt_cmd(sim))
    elif hasattr(sim, "cur4"):
        del sim.cur4
    log, t0 = [], time.time()
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); info = {}
        nz = snippets[rng.integers(len(snippets))] * float(os.environ.get("POUR_NOISE", 2.0))   # NX1: 1 = the arm's measured noise
        for j in range(8):
            if F is not None and j % 2 == 0:
                chunk[j:j + 2] = F.lsf_step(sim, chunk[j:j + 2], c, j, info)
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        ex.advance(8)
        if d4 and F is not None and not ex.moving and ex.k - 8 < P.TILT_STEPS:
            ex.k = min(ex.k, int(round((float(W.tilt_cmd(sim)) + 1) / 2 * P.TILT_STEPS)))
        log.append({"chunk": c, "intervened": bool(info.get("intervened", False)), "edit_mm": info.get("lsf_edit_mm", 0.0), "edit_d4": info.get("lsf_edit_d4", 0.0),
                    "overrides": info.get("lsf_overrides", 0), "vmin": info.get("lsf_vmin")})
        if ex.done():
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, -1.0])
    res = P.outcome(sim)
    return {"ep": int(seed), **res, "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "overrides": sum(x["overrides"] for x in log),
            "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "log": log}


def worker(args):
    seeds, arm, env = args
    os.environ.update(env); configure(arm)
    g = globals()
    if arm != "policy" and "_F" not in g:
        g["_F"] = make_filter()
    return [episode(s, g.get("_F")) for s in seeds]


def run(tag, seed0, n, workers=6):
    import multiprocessing as mp
    arm = os.environ.get("POUR_ARM", "lfc"); configure(arm)
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{tag}.jsonl"
    done = {json.loads(l)["ep"] for l in path.read_text().splitlines()} if path.exists() else set()
    seeds = [s for s in range(seed0, seed0 + n) if s not in done]
    env = {k: v for k, v in os.environ.items() if k.startswith(("LSF_", "CBF_", "POUR_"))}
    shards = [seeds[i:i + 4] for i in range(0, len(seeds), 4)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for rows in pool.imap_unordered(worker, [(s, arm, env) for s in shards if s]):
            with path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    print(tag, arm, "episodes", len(rows), "success", sum(r["success"] for r in rows), "spill", sum(r["spill"] for r in rows),
          "edits/episode", round(float(np.mean([r["chunks_intervened"] for r in rows])), 2), flush=True)


TARGET_SHARE = 0.074                     # ACAL1: ours90's check-failure share on the policy's own moves at 2x on Jenga


def calib(key, value, tag="cal", n=1500):
    """ACAL1's label-free barrier rule on pour: on n seeded expert decisions of the calibration episodes, V now and the min
    over 8 noisy one-step imaginations of V after the expert's first 2 commands; gamma (0.001 grid, 0.01-0.99) whose check
    min V' <= (1 - gamma) V now fails on TARGET_SHARE of the moves (closest; ties -> middle) -> results/pour/calib_<key>.json"""
    import mujoco
    import torch
    import pour_task as P
    import pour_value as PV
    import pour_wm as W
    os.environ["LSF_ALEA"] = "8"
    L = PV.patch()
    vf = L.ValueFn(value); noise = L.Noise(); mon = PourMonitor()
    files = sorted((W.RUNS / tag).glob("ep*.npz")); keys = []
    for f in files:
        with np.load(f) as d:
            keys += [(f, i) for i in range(len(d["chunk_index"]))]
    rng = np.random.default_rng(20261102); pick = [keys[i] for i in sorted(rng.choice(len(keys), min(n, len(keys)), replace=False))]
    P.set_bowl(W.BOWL_MM); sim = P.PourSim(); vn, vm = [], []
    noise.rng = np.random.default_rng(20261103)
    for f, i in pick:
        S = dict(np.load(f)); W.restore_rec(sim, S, i)
        z = torch.as_tensor(mon.latent(mon.frame(sim)[None])[0], device="cuda").float()[None]
        plan = S["plan16"][i]; g = torch.as_tensor(plan[0][None], device="cuda").float()
        a = torch.as_tensor(plan[1:3].reshape(1, 8), device="cuda").float(); g2 = torch.cat([a[:, 4:7], a[:, 7:8]], 1)
        with torch.no_grad():
            zs = noise.starts(z.expand(8, -1, -1, -1).contiguous())
            v2 = vf.V(mon.model.step(zs, noise.actions(a, 8)[:, 0]).float(), g2.expand(8, -1))
            vn.append(float(vf.V(z, g))); vm.append(float(v2.min()))
    vn, vm = np.array(vn), np.array(vm)
    share = lambda gm: float(np.mean(vm <= (1 - gm) * vn))
    grid = np.round(np.arange(0.01, 0.9901, 0.001), 3); F = np.array([share(x) for x in grid]); d = np.abs(F - TARGET_SHARE)
    gam = round(float(np.median(grid[d == d.min()])), 3)
    out = {"key": key, "value": value, "decisions": len(vn), "target_share": TARGET_SHARE, "gamma": gam, "share_at_gamma": round(share(gam), 4),
           "share_at_0.1": round(share(0.1), 4), "median_V_now": round(float(np.median(vn)), 4), "share_V_now_below0": round(float((vn < 0).mean()), 4)}
    (ROOT / "results/pour" / f"calib_{key}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)
    print(f"GAMMA={gam}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), int(a[3]), *(int(x) for x in a[4:5]))
    elif a[0] == "calib":                                                   # calib <key> <value file>
        calib(a[1], a[2])
