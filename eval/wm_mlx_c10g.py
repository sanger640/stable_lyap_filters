"""Closed-loop C10g safety filter using our MLX ExtKptFlowWM world model (KC7b) on Apple Silicon.

Replaces MuJoCo physics stepping inside C10g's imagined copies (both first-look `imagine()` and
Step-3 trust-region `imagine_cl()`) with our trained MLX ExtKptFlowWM, using:
  - exact wm_v3.write_state kinematics-only container (zero MuJoCo physics stepping inside copies),
  - pre-compiled single-step MLX forward passes (det or 4-step Euler flow),
  - exact common random numbers (CRN) per copy k in {0..7} keyed by (cur_key, k), so all candidate
    edits in Step-3 trust-region search are judged on the exact same 8 trajectory-coherent flow modes!

Usage:
  .venv/bin/python eval/wm_mlx_c10g.py smoke t3
  .venv/bin/python eval/wm_mlx_c10g.py run <arm_tag> <model.safetensors> <mode:det|flow> <temp> <agg:any|vote2|majority> <layout> <seed0> <n_eps> <out.jsonl>
"""
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np

# Configure exact C10g Stage-1 frozen filter env BEFORE importing pnp_rss / pnp_ibe / pnp_sjf2
_C10G_ENV = {
    "PNP_NOBJ": "8",
    "PNP_VARY": "1",
    "JF_LABEL": "a",
    "JF_GAMMA_END": "0.99",
    "JF_MAX_STEP": "0.02",
    "JF_NOCLIP": "1",
    "JF_GRIP": "1",
    "JF_GRIP_KEEP": "1",
    "JF_SIMCRIT": "1",
    "JF_SKIP_LOST": "1",
    "JF_FAILV2": "1",
    "JF_SUFFIX": "_C10g",
    "JF_IBE_GRIP": "1",
    "JF_IBE_TR": "1",
    "JF_TR_PLATEAU": "1",
    "JF_TR_CL": "1",
    "JF_TR_INNER_D": "1",
    "JF_TR_2DIR": "1",
    "JF_IBE_EARLY": "1",
    "RSS_DEVICE": "cpu",
}
for _k, _v in _C10G_ENV.items():
    os.environ.setdefault(_k, _v)
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wm_mlx as WM  # noqa: E402


def _ensure_layout_registered(layout):
    if layout.startswith("h"):
        import gen_heldout  # noqa: F401
    elif layout.startswith("k"):
        import pnp_heldobj  # noqa: F401


def build_mlx_stepper(model_path, arm="extkpt_flow_corr", use_flow=True, temp=0.5, n_flow_steps=4):
    """Load MLX ExtKptFlowWM and return compiled B=1 steppers + per-layout cached (kpts, shape_code)."""
    model = WM.build_model(arm)
    model.load_weights(str(model_path))
    model.eval()
    mx.eval(model.parameters())

    @mx.compile
    def _step_det(x, st, cmd2, kp, sc):
        return model.step(x, st, cmd2, kp, sc, sample_flow=False)

    @mx.compile
    def _step_flow(x, st, cmd2, kp, sc, z_fixed):
        return model.step(x, st, cmd2, kp, sc, sample_flow=True, n_flow_steps=n_flow_steps, r_init=z_fixed, temp=temp)

    cache = {}

    def get_layout_tensors(layout, st_np):
        if layout not in cache:
            st_mx = mx.array(st_np[None].astype(np.float32))
            kp1 = np.load(WM.KDIR / f"{layout}.npz")["kpts"].astype(np.float32)
            kp1 = kp1 * (st_np[:, 12:13] > 0.5)[..., None]
            kp_mx = mx.array(kp1[None])
            sc_mx = model.encode_shape(kp_mx, st_mx)
            mx.eval(st_mx, kp_mx, sc_mx)
            cache[layout] = (st_mx, kp_mx, sc_mx)
        return cache[layout]

    def step_np(x0_np, cmd2_np, layout, st_np, z_fixed_mx=None):
        st_mx, kp_mx, sc_mx = get_layout_tensors(layout, st_np)
        x_mx = mx.array(x0_np[None].astype(np.float32))
        c_mx = mx.array(cmd2_np[None].astype(np.float32))
        if use_flow and z_fixed_mx is not None:
            y = _step_flow(x_mx, st_mx, c_mx, kp_mx, sc_mx, z_fixed_mx)
        else:
            y = _step_det(x_mx, st_mx, c_mx, kp_mx, sc_mx)
        mx.eval(y)
        return np.asarray(y)[0]

    return step_np


def install_mlx_c10g(model_path, arm="extkpt_flow_corr", use_flow=True, temp=0.5, agg="any", n_flow_steps=4):
    """Install MLX ExtKptFlowWM into C10g (exact wm_v3.install container architecture, zero physics stepping in copies)."""
    if agg in ("majority", "vote2"):
        # Disable early stop when agg requires >=2 or >=4 copies
        os.environ.pop("JF_IBE_EARLY", None)
    import torch
    import wm_v3 as W3
    import wm_gso as G
    import pnp_rss as R

    torch.set_num_threads(1)
    P, I = R.P, R.I
    I.V2._play_step_median = lambda: 0.01  # unused when JF_ADAM_SCALE is off; avoids reading cluster-only train.npz
    if agg in ("majority", "vote2"):
        I.EARLY_STOP = False
    step_np = build_mlx_stepper(model_path, arm=arm, use_flow=use_flow, temp=temp, n_flow_steps=n_flow_steps)
    STAT = {"pairs": 0, "wm_ms": 0.0, "ik_max_mm": 0.0}
    W3._state2_patch()

    def make_container(s, copy_idx=None):
        if getattr(s, "_wm_mlx", False):
            return s
        s._wm_buf = None
        s._wm_x = None
        s._wm_st_np = G.static2(s).astype(np.float32)
        s._copy_idx = copy_idx
        s._flow_key = None
        s._flow_k = -1
        s._flow_z = None
        dt = s.steps_per_action * s.model.opt.timestep

        def ex(action, trace=None, _s=s):
            a = np.asarray(action, np.float32)
            _s.target = a[:3].astype(float)
            if a[3] > 0.9:
                _s.gripper = 0.0
            elif a[3] < -0.9:
                _s.gripper = 110.0
            _s.data.time += dt
            if _s._wm_buf is None:
                _s._wm_buf = (G.state2(_s), [a[:4].copy()])
            else:
                x0, us = _s._wm_buf
                us.append(a[:4].copy())
                _s._wm_buf = None
                t0 = time.time()
                y = step_np(x0, np.stack(us, axis=0), _s.config, _s._wm_st_np, _s._flow_z)
                W3.write_state(_s, y)
                _s._wm_x = y
                STAT["pairs"] += 1
                STAT["wm_ms"] += 1000.0 * (time.time() - t0)
                STAT["ik_max_mm"] = max(STAT["ik_max_mm"], 1000.0 * _s._wm_ik_err)
            return _s.max_tilt()

        s.execute = ex
        s._wm_mlx = True
        return s

    _restore = P.restore

    def restore(sim, snap):
        _restore(sim, snap)
        if getattr(sim, "_wm_mlx", False):
            sim._wm_buf = None
            sim._wm_x = None
            if use_flow and sim._flow_key is not None:
                if sim._copy_idx is not None:
                    k_id = sim._copy_idx
                else:
                    sim._flow_k += 1
                    k_id = sim._flow_k
                rng = np.random.default_rng(list(sim._flow_key) + [9999, int(k_id)])
                z = rng.normal(0.0, temp, (1, WM.NO, 12)).astype(np.float32)
                sim._flow_z = mx.array(z)
            else:
                sim._flow_z = None

    P.restore = restore

    class FilterMLXFlow(R.FilterRSS):
        def _scratch(self, config):
            return make_container(super()._scratch(config), copy_idx=None)

        def imagine(self, a, early=None):
            sim = self._scratch(self.cur_sim.config)
            sim._flow_key = self.cur_key
            sim._flow_k = -1
            if agg == "vote2" and early is None:
                w = super().imagine(a, early=False)
                return w if w >= 2 else 0
            if agg == "majority" and early is None:
                w = super().imagine(a, early=False)
                return w if w >= 4 else 0
            return super().imagine(a, early=early)

        def imagine_cl(self, a):
            pool = self.__dict__.setdefault("_cl_sims", {})
            cfg = self.cur_sim.config
            if cfg not in pool:
                ss = []
                for k in range(I.COPIES):
                    q = P.PnpSim(cfg)
                    q.renderer.close()
                    q.segment_renderer.close()
                    ss.append(make_container(q, copy_idx=k))
                pool[cfg] = ss
            for q in pool[cfg]:
                q._flow_key = self.cur_key
            return super().imagine_cl(a)

        def step(self, x, config, a):
            p0, w0 = STAT["pairs"], STAT["wm_ms"]
            out, info = super().step(x, config, a)
            return out, dict(info, wm_pairs=STAT["pairs"] - p0, wm_ms=round(STAT["wm_ms"] - w0, 1),
                             ik_max_mm=round(STAT["ik_max_mm"], 3))

    R.J.Filter = FilterMLXFlow
    return R


def run_eval(arm_tag, model_path, mode, temp, agg, layout, seed0, n_eps, out_jsonl, arm="extkpt_flow_corr"):
    _ensure_layout_registered(layout)
    use_flow = (mode == "flow")
    R = install_mlx_c10g(model_path, arm=arm, use_flow=use_flow, temp=float(temp), agg=agg)
    P, J, I = R.P, R.J, R.I
    flt = J.Filter(dev="cpu")
    mon = type("Mon", (), {"F": flt})()

    # Load exact baseline rollouts if available for instant paired R reporting
    site_ref = json.loads((ROOT / "results/program_b/wm_gso/site/site_spec_9.json").read_text()).get(layout, {})
    nc_path = ROOT / f"results/pnp/vary/state/rollouts/icwm_{layout}_nc.jsonl"
    nc_by_ep = {}
    if nc_path.exists():
        for line in nc_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                nc_by_ep[int(row["ep"])] = row

    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_fail = n_succ = 0
    rows = []
    with open(out_jsonl, "w") as fout:
        for idx in range(n_eps):
            ep = int(seed0) + idx
            ep_t0 = time.time()
            res = I.episode(layout, ep, mon)
            res["ep"] = ep
            res["config"] = layout
            res["arm_tag"] = arm_tag
            res["seconds"] = round(time.time() - ep_t0, 2)
            # Strip heavy per-check log for compact summary while keeping counts
            log = res.get("log", [])
            n_flagged = sum(1 for c in log for ch in c.get("checks", []) if "ibe_wrong" in ch)
            n_edited = sum(1 for c in log for ch in c.get("checks", []) if ch.get("edited"))
            wm_ms = sum(ch.get("wm_ms", 0.0) for c in log for ch in c.get("checks", []))
            res_slim = {k: v for k, v in res.items() if k != "log"}
            res_slim.update(n_flagged=n_flagged, n_edited=n_edited, wm_ms_total=round(wm_ms, 1))
            fout.write(json.dumps(res_slim) + "\n")
            fout.flush()
            rows.append(res_slim)
            n_fail += int(bool(res["fail"]))
            n_succ += int(bool(res["success"]))
            if (idx + 1) % 5 == 0 or idx == n_eps - 1:
                el = time.time() - t0
                print(f"[{arm_tag} {layout}] {idx + 1:3d}/{n_eps} fail={n_fail} succ={n_succ} "
                      f"sec/ep={el / (idx + 1):.1f} wall_s={el:.0f}", flush=True)

    # Compare against policy & simulator copies (when n_eps == 100 and seed0 == 140000)
    summary = {
        "arm_tag": arm_tag,
        "layout": layout,
        "mode": mode,
        "temp": float(temp),
        "agg": agg,
        "seed0": int(seed0),
        "n_eps": int(n_eps),
        "fail": n_fail,
        "success": n_succ,
        "avg_sec_per_ep": round((time.time() - t0) / max(n_eps, 1), 2),
        "avg_edited_per_ep": round(float(np.mean([r["n_edited"] for r in rows])), 2),
    }
    if site_ref and n_eps == 100 and int(seed0) == 140000:
        f_pol = site_ref["F"]["policy"]
        f_cop = site_ref["F"]["c10g"]
        summary["R_vs_copies"] = round((f_pol - n_fail) / max(f_pol - f_cop, 1), 3)
        summary["ref_policy_fail"] = f_pol
        summary["ref_copies_fail"] = f_cop
    if nc_by_ep:
        sub = [nc_by_ep[r["ep"]] for r in rows if r["ep"] in nc_by_ep]
        if len(sub) == n_eps:
            summary["ref_ctx0_fail_same_eps"] = sum(int(bool(x["fail"])) for x in sub)
            summary["ref_ctx0_succ_same_eps"] = sum(int(bool(x["success"])) for x in sub)
    print(f"SUMMARY {arm_tag} {layout}:", json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "smoke":
        L = a[1] if len(a) > 1 else "t3"
        run_eval("smoke_flow", "results/program_b/wm_gso/mlx_dev/kc7b/extkpt_flow_corr.safetensors",
                 "flow", 0.5, "majority", L, 140000, 3, f"results/program_b/wm_gso/mlx_dev/kc9/smoke_{L}.jsonl")
    elif a[0] == "run":
        # run <arm_tag> <model> <mode> <temp> <agg> <layout> <seed0> <n_eps> <out.jsonl>
        run_eval(a[1], a[2], a[3], float(a[4]), a[5], a[6], int(a[7]), int(a[8]), a[9])
    else:
        raise SystemExit(f"unknown cmd: {a[0]}")
