"""EDGE stage 2 closed loop (results/edge/edge_protocol.json stage2): the edge expert with Jenga's per-model-step filter
(cbf_filter.CBF.lsf_step / lsf_edit, unchanged) on paired episodes (same seeds, perception draws and execution noise as the
expert alone, edge_task.run_episode's noise stream). Arms (EDGE_ARM) as eval/pour_filter.py: policy, lfc (our filter:
value LSF_VALUE_NAME, gamma LSF_CBF_GAMMA), uni (UNISafe switch at V <= 0.30, value_eunisafe.pt), stop (ESTOP1: latched
stop, value LSF_VALUE_NAME, level EDGE_STOP_TAU).
usage: EDGE_ARM=lfc LSF_VALUE_NAME=value_ensif16.pt LSF_CBF_GAMMA=0.2 python3 eval/edge_filter.py run <tag> <seed0> <n> [workers]
       python3 eval/edge_filter.py calib <key> <value file>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
OUT = ROOT / "results/edge/rollouts"


class EdgeMonitor:
    def __init__(self, seed=20261501):
        import torch
        import edge_value as EV
        import edge_wm as EW
        import step3_world_model as wm
        self.torch = torch
        self.model = wm.WorldModel.load(EV.PV.WM); self.model.net.eval()
        self.latent = EW.Latent(); self.rng = np.random.default_rng(seed); self.renderer = None

    def frame(self, sim):
        import mujoco
        import edge_wm as EW
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, height=384, width=384); self.cam = EW.camera(mujoco)
        self.renderer.update_scene(sim.data, camera=self.cam)
        return self.renderer.render().copy()


def configure(arm):
    if arm == "lfc":
        os.environ.update(CBF_FIX="lsf_step", LSF_EPS="0.00", LSF_ALEA="8", LSF_EDIT="grad")
        os.environ.setdefault("LSF_CBF_GAMMA", "0.5"); os.environ.setdefault("LSF_VALUE_NAME", "value_ensif16.pt")
    elif arm == "uni":
        os.environ.update(CBF_FIX="lsf_step", LSF_EPS="0.30", LSF_ALEA="8", LSF_VALUE_NAME="value_eunisafe.pt")
        for k in ("LSF_EDIT", "LSF_CBF_GAMMA"):
            os.environ.pop(k, None)


def make_filter():
    import edge_value as EV
    EV.PV.patch()
    import cbf_filter as cbff
    cbff.CFG["FIX"] = "lsf_step"
    F = cbff.CBF.__new__(cbff.CBF); F.mon = EdgeMonitor(); F.trig_rng = np.random.default_rng(0)
    return F


class Stop:
    """ESTOP1 (results/edge/edge_protocol.json estop1): a level test on the policy's own next model step, V' = min over 8
    noisy one-step imaginations of V (the lfc check's left side, as calib). V' <= tau latches a cap for the rest of the
    episode: no command may advance past the hand's position at that moment along the commanded motion direction."""
    def __init__(self):
        import edge_value as EV
        os.environ["LSF_ALEA"] = "8"
        L = EV.PV.patch()
        self.vf = L.ValueFn(os.environ["LSF_VALUE_NAME"]); self.noise = L.Noise(); self.mon = EdgeMonitor()
        self.tau = float(os.environ["EDGE_STOP_TAU"])

    def vmin(self, sim, cmds):
        torch = self.mon.torch
        z = torch.as_tensor(self.mon.latent(self.mon.frame(sim)[None])[0], device="cuda").float()[None]
        a = torch.as_tensor(np.asarray(cmds, np.float32).reshape(1, 8), device="cuda"); g2 = torch.cat([a[:, 4:7], a[:, 7:8]], 1)
        with torch.no_grad():
            zs = self.noise.starts(z.expand(8, -1, -1, -1).contiguous())
            return float(self.vf.V(self.mon.model.step(zs, self.noise.actions(a, 8)[:, 0]).float(), g2.expand(8, -1)).min())


def episode(seed, F=None, settle=20):
    """the expert closed loop as edge_task.run_episode (same noise stream), each model step's 2 commands through F.lsf_step"""
    import edge_task as E
    import edge_wm as EW
    import uncertainty_monitor_dev as um
    g = globals()
    if "_SIM" not in g:
        g["_SIM"] = E.EdgeSim()
    sim = g["_SIM"]; sim.reset(seed); ex = E.Expert(seed, EW.margin_mm() / 1000)
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261502, seed])
    stop = F if isinstance(F, Stop) else None; cap = None
    if stop is not None:
        stop.noise.rng = np.random.default_rng([20261501, seed]); F = None
    if F is not None:
        F.mon.rng = np.random.default_rng([20261501, seed])
    log, t0, retreat = [], time.time(), 0
    for c in range(E.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); info = {}
        nz = snippets[rng.integers(len(snippets))] * float(os.environ.get("EDGE_NOISE", 2.0))   # NX1: 1 = the arm's measured noise
        for j in range(8):
            if F is not None and j % 2 == 0:
                chunk[j:j + 2] = F.lsf_step(sim, chunk[j:j + 2], c, j, info)
            if stop is not None and cap is None and j % 2 == 0:
                v = stop.vmin(sim, chunk[j:j + 2]); info["lsf_vmin"] = min(v, info.get("lsf_vmin", 9.0))
                site = sim.data.site_xpos[sim.site].copy()               # cap at the hand's position, along the commanded motion
                u = chunk[j + 1][:3] - chunk[j][:3]; u = u if np.linalg.norm(u) > 1e-6 else chunk[j][:3] - site; n = float(np.linalg.norm(u))
                if v <= stop.tau and n > 1e-6:
                    cap = (site, u / n); info["stop"] = j
            if cap is not None:
                ahead = float((chunk[j][:3] - cap[0]) @ cap[1])
                if ahead > 0:
                    chunk[j][:3] -= ahead * cap[1]; info["intervened"] = True; info["lsf_edit_mm"] = info.get("lsf_edit_mm", 0.0) + 1000 * ahead
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        log.append({"chunk": c, "phase": ex.phase, "intervened": bool(info.get("intervened", False)), "edit_mm": info.get("lsf_edit_mm", 0.0),
                    "overrides": info.get("lsf_overrides", 0), "vmin": info.get("lsf_vmin"), "stop": info.get("stop")})
        retreat += ex.phase == "retreat"
        if retreat >= 2:
            break
    for _ in range(settle):
        sim.execute(np.r_[sim.target, 1.0].astype(np.float32))
    res = E.outcome(sim)
    return {"ep": int(seed), **res, "spill": res["fell"], "spilled": int(res["fell"]), "chunks": c + 1,
            "seconds": round(time.time() - t0, 1), "chunks_intervened": sum(x["intervened"] for x in log),
            "overrides": sum(x["overrides"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "log": log}


def worker(args):
    seeds, arm, env = args
    os.environ.update(env); configure(arm)
    g = globals()
    if arm != "policy" and "_F" not in g:
        g["_F"] = Stop() if arm == "stop" else make_filter()
    return [episode(s, g.get("_F")) for s in seeds]


def run(tag, seed0, n, workers=6):
    import multiprocessing as mp
    arm = os.environ.get("EDGE_ARM", "lfc"); configure(arm)
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{tag}.jsonl"
    done = {json.loads(l)["ep"] for l in path.read_text().splitlines()} if path.exists() else set()
    seeds = [s for s in range(seed0, seed0 + n) if s not in done]
    env = {k: v for k, v in os.environ.items() if k.startswith(("LSF_", "CBF_", "EDGE_"))}
    shards = [seeds[i:i + 4] for i in range(0, len(seeds), 4)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for rows in pool.imap_unordered(worker, [(s, arm, env) for s in shards if s]):
            with path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    print(tag, arm, "episodes", len(rows), "success", sum(r["success"] for r in rows), "fell", sum(r["fell"] for r in rows),
          "edits/episode", round(float(np.mean([r["chunks_intervened"] for r in rows])), 2), flush=True)


TARGET_SHARE = 0.074                     # ACAL1: ours90's check-failure share on the policy's own moves at 2x on Jenga


def calib(key, value, tag=os.environ.get("EDGE_CAL_TAG", "cal"), n=1500):
    """ACAL1's label-free barrier rule (as pour_filter.calib) on the edge calibration episodes' decisions whose box is
    still on the table -> results/edge/calib_<key>.json"""
    import torch
    import edge_task as E
    import edge_value as EV
    import edge_wm as EW
    os.environ["LSF_ALEA"] = "8"
    L = EV.PV.patch()
    vf = L.ValueFn(value); noise = L.Noise(); mon = EdgeMonitor()
    keys = []
    for f in sorted((EW.RUNS / tag).glob("ep*.npz")):
        with np.load(f) as d:
            keys += [(f, i) for i in range(len(d["chunk_index"]))]
    rng = np.random.default_rng(20261102); pick = [keys[i] for i in sorted(rng.choice(len(keys), min(n, len(keys)), replace=False))]
    sim = E.EdgeSim(); vn, vm = [], []
    noise.rng = np.random.default_rng(20261103)
    for f, i in pick:
        S = dict(np.load(f)); EW.restore_rec(sim, S, i)
        if E.fallen(sim):
            continue
        z = torch.as_tensor(mon.latent(mon.frame(sim)[None])[0], device="cuda").float()[None]
        plan = S["plan16"][i]; g = torch.as_tensor(plan[0][None], device="cuda").float()
        a = torch.as_tensor(plan[1:3].reshape(1, 8), device="cuda").float(); g2 = torch.cat([a[:, 4:7], a[:, 7:8]], 1)
        with torch.no_grad():
            zs = noise.starts(z.expand(8, -1, -1, -1).contiguous())
            v2 = vf.V(mon.model.step(zs, noise.actions(a, 8)[:, 0]).float(), g2.expand(8, -1))
            vn.append(float(vf.V(z, g))); vm.append(float(v2.min()))
    vn, vm = np.array(vn), np.array(vm)
    share = lambda gm: float(np.mean(vm <= (1 - gm) * vn))
    grid = np.round(np.arange(0.01, 0.9901, 0.001), 3); Fv = np.array([share(x) for x in grid]); d = np.abs(Fv - TARGET_SHARE)
    gam = round(float(np.median(grid[d == d.min()])), 3)
    out = {"key": key, "value": value, "decisions": len(vn), "target_share": TARGET_SHARE, "gamma": gam, "share_at_gamma": round(share(gam), 4),
           "share_at_0.1": round(share(0.1), 4), "median_V_now": round(float(np.median(vn)), 4), "share_V_now_below0": round(float((vn < 0).mean()), 4)}
    (ROOT / "results/edge" / f"calib_{key}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)
    print(f"GAMMA={gam}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run(a[1], int(a[2]), int(a[3]), *(int(x) for x in a[4:5]))
    elif a[0] == "calib":
        calib(a[1], a[2])
