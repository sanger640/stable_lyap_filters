"""OSP1 (results/osp1/protocol.json): does rare-branch oversampling help a plain deterministic world model, one that starts
every future from the camera latent of the true scene (no perturbed starts) and differs across futures only through
execution error? Two models with US's fast recipe (eval/fast_train.py, plain=True), only the sampler differs:
  P_fast   uniform over all futures (cell E's rule)
  PUS_fast 50% rare-mode futures, 50% their sibling majority-mode futures (US's rule, phase1e modes.json, label-free)
Graded R0 on fresh panels 7 and 6 exactly as eval/recipe_control.grade_panel, except that all 64 rollouts start from z0
(no G operator), each with its own execution-error actions.
usage: FAST_TRAIN_Z_ON_CPU=1 python3 eval/osp1.py"""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
OUT = ROOT / "results/osp1"
MODELS = ROOT / "results/program_b/osp1"


def train_all():
    import fast_train as ft
    import phase1b_models as p1b
    import phase1d_models as p1d
    import phase1e_models as p1e
    names = [str(p) for f in p1b.FOLDERS_ENRICHED for p in sorted(Path(f).glob("ep*.npz")) if not p.name.endswith(".tmp.npz")]
    states = p1d.load(p1b.FOLDERS_ENRICHED, proprio=False)
    assert len(names) == len(states)
    modes = json.loads(p1e.MODES.read_text())
    n = sum(len(s["z"]) for s in states)
    rare = np.array([k in set(modes[nm]) for nm, s in zip(names, states) for k in range(len(s["z"]))])
    has_rare = np.array([bool(modes[nm]) for nm, s in zip(names, states) for _ in range(len(s["z"]))])
    pools = (np.flatnonzero(rare), np.flatnonzero(~rare & has_rare))
    MODELS.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, sampler in (("P_fast", lambda rng, b: rng.integers(n, size=b)),
                          ("PUS_fast", lambda rng, b: np.concatenate([rng.choice(pools[0], b // 2), rng.choice(pools[1], b - b // 2)]))):
        out[name] = ft.train(name, MODELS, states, sampler, plain=True)
        print(name, "trained", flush=True)
    logs = {k: ft.undertrained(json.loads((MODELS / f"model_{k}_log.json").read_text())) for k in out}
    return out, logs


def grade_panel(models, panel_dir, consts, state_ids, screen):
    import torch
    import step3_world_model as wm
    import step3b_models as sm
    import uncertainty_monitor_dev as um
    from counterfactual_monitor import persistent_mode_alarm
    from fresh_fragility_panel import topple_count
    from step3_data import Latent
    snippets = np.load(um.BENCH)["snippets"]
    latent, rows = Latent(), []
    for st in state_ids:
        e, i = st.split(":")
        tilt = np.array(screen[e][str(i)]["start_tilt"])
        with np.load(panel_dir / f"ep{e}_s{i}.npz") as f:
            k = topple_count(f["truth_A"], tilt)
            z0 = torch.as_tensor(latent(f["close_frame"][None])[0], device=sm.DEVICE).float()
            acts = wm.panel_actions(f["chunk"], snippets)
            row = {"state": st, "fork": bool(2 <= k <= 62)}
            for name, model in models.items():
                e10, e30 = sm.roll(model, z0[None].expand(64, -1, -1, -1).contiguous(), acts)
                row[f"{name}_R0"] = bool(persistent_mode_alarm(e10, e30).alarm)
            rows.append(row)
        torch.cuda.empty_cache()
    fork = np.array([r["fork"] for r in rows])
    out = {"states": len(rows), "forks": int(fork.sum())}
    for m in models:
        a = np.array([r[f"{m}_R0"] for r in rows])
        out[f"{m}_R0"] = {"caught": round(float((a & fork).sum() / fork.sum()), 4), "false_alarm": round(float((a & ~fork).sum() / (~fork).sum()), 4),
                          "forks_caught": int((a & fork).sum()), "false_alarms": int((a & ~fork).sum())}
    return out, rows


def main():
    import phase1e_panel6 as p6
    import wm_readout_fix_panel7 as w7
    OUT.mkdir(parents=True, exist_ok=True)
    models, under = train_all()
    rctl = json.loads((ROOT / "results/rctl1/result.json").read_text())
    stored = {"panel7": json.loads((ROOT / "results/jenga/phase1e_panel7_result.json").read_text()),
              "panel6": json.loads((ROOT / "results/jenga/phase1e_panel6_result.json").read_text())}
    out = {"protocol": "results/osp1/protocol.json", "possibly_undertrained": under}
    for name, pdir, consts in (("panel7", w7.OUT, w7.CONST), ("panel6", p6.OUT, p6.CONST)):
        screen = json.loads((pdir / "screen.json").read_text())
        ids = [r["state"] for r in stored[name]["rows"]]
        res, rows = grade_panel(models, pdir, consts, ids, screen)
        res["uncertain_starts_reference (RCTL1)"] = {"E_fast_R0": rctl[name]["E_fast_R0"], "US_R0": rctl[name]["US_R0"]}
        out[name] = res; (OUT / f"{name}_rows.json").write_text(json.dumps(rows) + "\n")
        print(name, json.dumps(res), flush=True)
    d = {p: round(100 * (out[p]["PUS_fast_R0"]["caught"] - out[p]["P_fast_R0"]["caught"]), 1) for p in ("panel7", "panel6")}
    fa = {p: round(100 * (out[p]["PUS_fast_R0"]["false_alarm"] - out[p]["P_fast_R0"]["false_alarm"]), 1) for p in ("panel7", "panel6")}
    out["PUS_minus_P_points"] = {"caught": d, "false": fa}
    out["verdict"] = ("oversampling_helps_without_perturbed_starts" if all(d[p] >= 5 and fa[p] <= 5 for p in d) else
                      "no_gain_without_perturbed_starts" if all(d[p] <= 2 for p in d) else "mixed")
    (OUT / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("PUS_minus_P_points", "verdict")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
