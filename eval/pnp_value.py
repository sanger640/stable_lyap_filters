"""PNP5 stage 1 (results/pnp/pnp_protocol.json stage1): the failure set labelled in the SIMULATOR, the margin network and the
value, by edge stage 2's code path (eval/edge_value.py over eval/pour_value.py: irrm2.margin, lsf.stage_sac) pointed at the
five pick-and-place configurations.
  labels    per world-model train state and 5 actions (the expert's own next move clipped to the actor's range, hold, 3
            uniform random d in [-1, 1]^6; d = a 2-step xyz motion repeated over 16 control steps, gripper held, as
            irrm2.Undo.targets): 16 copies in the simulator (perception draw = pnp_wm.perception_shift, execution snippet x 1,
            the same 16 draws for the 5 actions), then a 30-command hold; r = the stage-0 score (largest pose distance from a
            copy's end state to the medoid copy's; pnp_stage0.medoid_score). CPU pool, no GPU -> labels/ep*_s*.npz
  resets    the train states for lsf (train_reset_{z,prop,plan,moving}.npy; moving = approach phase)
  merge     label files + each state's camera latent -> lsf/irrm2_labels_nl16_0.npz (irrm2.margin's layout: z, g, d, r, src)
  thr       T = 98th percentile of r of the expert's own move on approach-phase states -> irr_thr.json
  heldsim   the same labels on the gate episodes' decisions (expert's move + 1 random);  held: + latents -> irrm2_held_nl16.npz
  margin    irrm2.margin (Critic on z, g, d; target tanh((T - r) / s), s = IQR(r) / 2; 40 epochs) -> lsf/margin_irr_nl16.pt
  lfmargin  edge stage 2's state margin (pour_value.lfmargin on model_PNP): lsf.stage_sac uses it only to pick the worst of
            the 8 noisy transitions
  value     lsf.stage_sac, LSF_MARGIN_MODE=irr, 8 noisy transitions at 1x, 60000 updates -> lsf/value_pnp_sfi.pt
  mgate / vgate   gates M and V on the gate episodes
usage: python3 eval/pnp_value.py <step>"""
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
import pnp_wm as W  # noqa: E402

V1, RES, NAME = W.V1, W.RES, W.NAME
LSF_DIR = V1 / "lsf"
VALUE, MARGIN = os.environ.get("PNP_VALUE", "value_pnp_sfi.pt"), "margin_irr_nl16.pt"
SFX = os.environ.get("PNP_SFX", "")              # stage 1 amendment 2: the early single-model arm writes vgate_early / calib_early
os.environ.setdefault("LSF_OUT", str(LSF_DIR)); os.environ.setdefault("LSF_WM", str(V1 / "model" / f"model_{NAME}.pt"))
os.environ.setdefault("LSF_ALEA_SCALE", "1"); os.environ.setdefault("IRRM_NL", "16")
NL, K_RAND, N_COPY, SEED = 16, 3, 16, 20261910
MAX_STEP = 0.01                                    # lsf.MAX_STEP (asserted where lsf is loaded)
LABEL_WORKERS = int(os.environ.get("PNP_LABEL_WORKERS", 16))


def pv():
    """pour_value (lsf / irrm2 adapters) pointed at the pick-and-place folders, model and ensemble"""
    import pour_value as PV
    import pour_wm as PW
    PW.V1 = V1
    PV.V1, PV.LSF_DIR, PV.RESULTS = V1, LSF_DIR, RES
    PV.WM = V1 / "model" / f"model_{NAME}.pt"; PV.ENS = [V1 / "model" / f"model_{NAME}_E{k}.pt" for k in (1, 2)]
    return PV


def dpol_of(plan16):
    """the expert's first 2 commands from the current target as the actor's normalised motion (6,), clipped to its range"""
    g, p = plan16[0], plan16[1:3, :3]
    return np.clip(np.concatenate([p[0] - g[:3], p[1] - p[0]]) / MAX_STEP, -1, 1).astype(np.float32)


def targets(g, d):
    """irrm2.Undo.targets: g (4,) current target + gripper, d (6,) -> (NL, 3) absolute targets (2-step motion repeated)"""
    return g[:3] + np.cumsum(np.concatenate([np.asarray(d, np.float32).reshape(2, 3) * MAX_STEP] * (NL // 2)), 0)


def sim_scores(sim, S, i, D, rng):
    """the failure-set rule for the actions D from one recorded decision state: N_COPY copies each (the same draws for every
    action) -> r (len(D),) literal end poses, r_un (len(D),) with each object's own perception shift taken out"""
    import lookahead_check as la
    import pnp_stage0 as S0
    import uncertainty_monitor_dev as um
    snippets = np.load(um.BENCH)["snippets"]; g = S["plan16"][i][0].astype(np.float32)
    draws = [(int(rng.integers(2 ** 31)), la.noise_for(snippets, int(rng.integers(64))) * W.NOISE) for _ in range(N_COPY)]
    pose, pose_un = [], []
    for d in D:
        tg = targets(g, d); ps, pu = [], []
        for seed, nz in draws:
            W.restore_rec(sim, S, i); sh = W.perception_shift(sim, np.random.default_rng(seed))
            for t in range(NL):
                sim.execute(np.r_[tg[t] - nz[t], g[3]].astype(np.float32))
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            p = P.poses(sim); ps.append(p); q = p.copy(); q[:, :2] -= sh; pu.append(q)
        pose.append(ps); pose_un.append(pu)
    return S0.medoid_score(np.array(pose))[0].astype(np.float32), S0.medoid_score(np.array(pose_un))[0].astype(np.float32)


# ------------------------------------------------------------------------------------------------ simulator labels (CPU)
def label_file(key):
    e, c, k = key
    return V1 / "labels" / f"ep{e}_{c}_s{k}.npz"


def label_job(key):
    out = label_file(key)
    if out.exists():
        return "exists"
    e, config, c = key
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(W.TRAIN_TAG, e, config))); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    rng = np.random.default_rng([SEED, P.CONFIGS.index(config), e, c])
    D = np.stack([dpol_of(S["plan16"][i]), np.zeros(6, np.float32)] + list(rng.uniform(-1, 1, (K_RAND, 6)).astype(np.float32)))
    r, r_un = sim_scores(sim, S, i, D, rng)
    tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=D, r=r, r_un=r_un, g=S["plan16"][i][0], phase=str(S["phase"][i]), fail0=bool(S["fail0"][i]))
    tmp.replace(out)
    return "ok"


def labels():
    (V1 / "labels").mkdir(parents=True, exist_ok=True); t0 = time.time()
    keys = sorted(k for k, v in W.load_selection().items() if v == "train")
    W.pool_map(label_job, keys, LABEL_WORKERS, 250, "labels")
    W.log("labels", len(keys), "wall_s", round(time.time() - t0, 1))


def heldsim_job(args):
    e, config, tag = args
    out = V1 / "heldsim" / tag / f"ep{e}_{config}.npz"
    if out.exists():
        return "exists"
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file(tag, e, config)))
    rng = np.random.default_rng([SEED, 7, P.CONFIGS.index(config), e]); Dd, R, Ru = [], [], []
    for i in range(len(S["chunk_index"])):
        D = np.stack([dpol_of(S["plan16"][i]), rng.uniform(-1, 1, 6).astype(np.float32)]); r, r_un = sim_scores(sim, S, i, D, rng)
        Dd.append(D); R.append(r); Ru.append(r_un)
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz"); np.savez(tmp, d=np.array(Dd), r=np.array(R), r_un=np.array(Ru)); tmp.replace(out)
    return "ok"


def heldsim(tag="gate"):
    t0 = time.time(); W.pool_map(heldsim_job, [(e, c, tag) for e, c, _ in W.episodes(tag)], LABEL_WORKERS, 50, "heldsim")
    W.log("heldsim", tag, "wall_s", round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ files for lsf / irrm2
def train_files():
    return [p for p in sorted((V1 / "train").glob("ep*_s*.npz")) if not p.name.endswith(".tmp.npz")]


def resets():
    LSF_DIR.mkdir(parents=True, exist_ok=True); Z, G, Pl, M, keys = [], [], [], [], []
    for p in train_files():
        e, c, k = W.parse_state(p)
        with np.load(p) as f:
            Z.append(f["z0"]); M.append(str(f["phase"]) == "approach")
        with np.load(W.run_file(W.TRAIN_TAG, e, c)) as r:
            plan = r["plan16"][int(np.flatnonzero(r["chunk_index"] == k)[0])]
        G.append(plan[0]); Pl.append(plan[1:9]); keys.append(f"{e}:{c}:{k}")
    np.save(LSF_DIR / "train_reset_z.npy", np.stack(Z)); np.save(LSF_DIR / "train_reset_prop.npy", np.stack(G).astype(np.float32))
    np.save(LSF_DIR / "train_reset_plan.npy", np.stack(Pl).astype(np.float32)); np.save(LSF_DIR / "train_reset_moving.npy", np.array(M))
    (LSF_DIR / "train_reset_keys.json").write_text(json.dumps(keys))
    W.log("resets", len(Z), "approach", int(np.sum(M)))


def merge():
    """irrm2.margin's label layout; rows = 5 actions per train state; extra columns: kind (0 expert's move, 1 hold, 2 random),
    approach, config, r_un"""
    out = {k: [] for k in ("z", "g", "d", "r", "src", "kind", "approach", "config", "r_un")}
    for p in train_files():
        key = W.parse_state(p); L = np.load(label_file(key))
        with np.load(p) as f:
            z = f["z0"]
        for j in range(len(L["r"])):
            for k, v in (("z", z), ("g", L["g"].astype(np.float32)), ("d", L["d"][j]), ("r", L["r"][j]), ("src", 0), ("kind", min(j, 2)),
                         ("approach", str(L["phase"]) == "approach"), ("config", P.CONFIGS.index(key[1])), ("r_un", L["r_un"][j])):
                out[k].append(v)
    LSF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(LSF_DIR / "irrm2_labels_nl16_0.npz", **{k: np.asarray(v) for k, v in out.items()})
    W.log("merged labels", len(out["r"]))


def thr():
    """T = q98 of the simulator score of the HOLD action on approach-phase states (stage 1 amendment 1: the expert's own move
    repeated over 16 steps is not a free-space reference; label-free)"""
    T = np.load(LSF_DIR / "irrm2_labels_nl16_0.npz"); r = T["r"]; m = (T["kind"] == 1) & T["approach"]
    q = lambda x: [round(float(v), 4) for v in np.quantile(x, [0.25, 0.5, 0.75, 0.9, 0.98])]
    out = {"thr": float(np.quantile(r[m], 0.98)), "approach_hold_rows": int(m.sum()), "share_expert_move_above_thr": round(float((r[T["kind"] == 0] > np.quantile(r[m], 0.98)).mean()), 4), "s_half_iqr": float(np.subtract(*np.quantile(r, [0.75, 0.25]))) / 2,
           "r_quantiles_25_50_75_90_98": {"all": q(r), "expert_move": q(r[T["kind"] == 0]), "hold": q(r[T["kind"] == 1]), "random": q(r[T["kind"] == 2])},
           "share_above_thr": {"all": round(float((r > np.quantile(r[m], 0.98)).mean()), 4),
                               **{c: round(float((r[T["config"] == n] > np.quantile(r[m], 0.98)).mean()), 4) for n, c in enumerate(P.CONFIGS)}}}
    (RES / "irr_thr.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def load_thr():
    return json.loads((RES / "irr_thr.json").read_text())["thr"]


def held(tag="gate"):
    """irrm2's held-out layout from the gate episodes: per decision the expert's move (pol) + 1 random action, the simulator
    score, the camera latent; kt = the chunk during which the episode failed (-1 never)"""
    D = W.decisions(tag); out = {k: [] for k in ("z", "g", "d", "r", "pol", "kt", "k", "row", "r_un")}; n = 0
    for e, c, _ in W.episodes(tag):
        H = np.load(V1 / "heldsim" / tag / f"ep{e}_{c}.npz")
        for i in range(len(H["r"])):
            assert D["ep"][n] == e and D["i"][n] == i
            for j in range(2):
                for k, v in (("z", D["z"][n]), ("g", D["g"][n].astype(np.float32)), ("d", H["d"][i][j]), ("r", H["r"][i][j]), ("pol", j == 0),
                             ("kt", D["kt"][n]), ("k", D["k"][n]), ("row", n), ("r_un", H["r_un"][i][j])):
                    out[k].append(v)
            n += 1
    np.savez(LSF_DIR / "irrm2_held_nl16.npz", **{k: np.asarray(v) for k, v in out.items()}); W.log("held", len(out["r"]))


def margin():
    import irrm2 as I
    import lsf as L
    assert L.MAX_STEP == MAX_STEP and I.NL == NL and I.TAG == "nl16" and not I.NSI
    I.OUT = LSF_DIR; I.THR = load_thr()
    I.margin()


# ------------------------------------------------------------------------------------------------ ensemble, value
def lfmargin():
    pv().lfmargin()


def value():
    os.environ.update(LSF_CLF="margin_lf.pt", LSF_IRR_MARGIN=MARGIN, LSF_MARGIN_MODE="irr", LSF_ALEA="8", LSF_ALEA_SCALE="1",
                      LSF_UPDATES=os.environ.get("PNP_VALUE_UPDATES", "60000"), LSF_VALUE_NAME=VALUE)
    import importlib
    import lsf
    importlib.reload(lsf)
    assert lsf.ALEA_SCALE == 1.0 and lsf.ALEA == 8
    L = pv().patch(); L.stage_sac()


# ------------------------------------------------------------------------------------------------ gates M, V
def mgate(tag="gate"):
    """M (reported): held-out Spearman of the margin with its simulator target (irrm2's result, both actions of every gate
    decision); AUROC of -margin(z, g, expert's move) for fork vs non-fork gate decisions"""
    import torch
    from scipy.stats import spearmanr
    os.environ["LSF_IRR_MARGIN"] = MARGIN
    import lsf as L
    D = W.decisions(tag); H = dict(np.load(LSF_DIR / "irrm2_held_nl16.npz")); pol = H["pol"].astype(bool); irr = L.load_irr("cuda")
    w = torch.load(LSF_DIR / MARGIN, map_location="cpu"); T, s = w["thr"], w["s"]
    with torch.no_grad():
        m = np.concatenate([irr(*(torch.as_tensor(H[k][b:b + 1024], device="cuda").float() for k in ("z", "g", "d"))).cpu().numpy() for b in range(0, len(pol), 1024)])
    tgt = np.tanh((T - H["r"]) / s); R = json.loads((LSF_DIR / "irrm2_result_nl16.json").read_text())
    assert np.array_equal(H["row"][pol], np.arange(len(D["z"])))
    sp = lambda a, b: round(float(spearmanr(a, b).correlation), 4)
    out = {"protocol": "results/pnp/pnp_protocol.json stage1 M", "time": W.now(), "thr": T, "s": s, "train_labels": R["train_labels"],
           "train_share_above_thr": R["train_share_irreversible"], "best_val_mse": R["best_val_mse"],
           "held_spearman": sp(m, tgt), "held_spearman_irrm2": R["held_spearman"], "held_spearman_expert_move": sp(m[pol], tgt[pol]),
           "held_spearman_random_move": sp(m[~pol], tgt[~pol]), "held_auc_margin_vs_score_above_thr": R["held_auc_hat_vs_true_flag"],
           "held_spearman_per_config": {c: sp(m[D["config"][H["row"]] == n], tgt[D["config"][H["row"]] == n]) for n, c in enumerate(P.CONFIGS)},
           "fork_auroc_minus_margin_expert_move": W.fork_auroc(D, -m[pol]), "fork_auroc_simulator_score_expert_move": W.fork_auroc(D, H["r"][pol])}
    np.savez(RES / "mgate_rows.npz", margin=m, target=tgt, pol=pol, row=H["row"])
    (RES / "mgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


def vgate(tag="gate"):
    """V (reported): AUROC of -V(z, g) for fork vs non-fork gate decisions"""
    import torch
    os.environ.setdefault("LSF_ALEA", "8")
    L = pv().patch(); vf = L.ValueFn(VALUE); D = W.decisions(tag)
    with torch.no_grad():
        V = np.concatenate([vf.V(torch.as_tensor(D["z"][b:b + 512], device="cuda").float(), torch.as_tensor(D["g"][b:b + 512], device="cuda").float()).cpu().numpy()
                            for b in range(0, len(D["z"]), 512)])
    out = {"protocol": "results/pnp/pnp_protocol.json stage1 V", "time": W.now(), "value": VALUE, **W.fork_auroc(D, -V),
           "V_quantiles_2_10_50_90_98": [round(float(q), 3) for q in np.quantile(V, [0.02, 0.1, 0.5, 0.9, 0.98])], "share_V_below0": round(float((V < 0).mean()), 4),
           "median_V_forks": round(float(np.median(V[D["fork"]])), 3) if D["fork"].any() else None, "median_V_non_forks": round(float(np.median(V[~D["fork"]])), 3)}
    np.savez(RES / f"vgate_rows{SFX}.npz", V=V, ep=D["ep"], config=D["config"], k=D["k"], bad=D["bad"])
    (RES / f"vgate{SFX}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    V1.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    {"labels": labels, "heldsim": heldsim, "resets": resets, "merge": merge, "thr": thr, "held": held, "margin": margin, "lfmargin": lfmargin,
     "value": value, "mgate": mgate, "vgate": vgate}[sys.argv[1]]()
