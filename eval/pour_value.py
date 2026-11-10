"""POUR stage 2 (results/pour/pour_protocol.json stage2): the label-free value (irreversible fragility) and the labelled
UNISafe value for the pour task, by Jenga's own code (eval/irrm2.py, eval/lsf.py, eval/lflsf.py recipes) with the pour
world model swapped in. Adapters (patch()): the world model (model_POUR, 8-D two-command actions as model_OIL), perception
noise = object-free Gauss-TE starts (no 3-block start operator G), no hand mask, the pour LSF folder, a pour ensemble for
the value's uncertainty term (model_POUR + 2 more seeds), held-out decisions from the stage-1 gate episodes.

steps (all label-free except `spill` / `unisafe`, the labelled baseline):
  resets     train futures' decision states -> LSF_OUT/train_reset_{z,prop,plan,moving}.npy (prop = [target xyz, tilt cmd])
  lfmargin   lflsf's state margin on pour: -log(spread30 of 64 hold-still futures at 4x Gauss-TE starts / 16) -> margin_lf.pt
  thr        the undo-test threshold: q98 of the per-draw residuals of the policy's own move on TRANSPORT decisions (cup
             upright in free space: every change reversible; Jenga's THR was the same statistic on pre-grasp decisions)
  labels     irrm2 labels (IRRM_NSI=1, NL=16, all patches) on the pour resets;  held: pour held-out set;  margin: flat NSI
  ens        2 more world-model seeds (the value's ensemble disagreement term)
  value      lsf.py sac with LSF_MARGIN_MODE=irr, LSF_ALEA=8 -> value_pnsif16.pt
  spill      UNISafe labels: per-frame spill (>= 2 new balls out) on the train futures, recomputed by replaying them
  unisafe    lsf classifier on the spill labels + lsf sac (frag mode) -> value_punisafe.pt
usage: python3 eval/pour_value.py <step> [args]"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
V1 = ROOT / "results/program_b/pour_v1"
LSF_DIR = Path(os.environ.get("POUR_LSF", V1 / "lsf"))            # stage2_tilt: its own value folder and results folder
WM = V1 / "model" / "model_POUR.pt"
ENS = [V1 / "model" / f"model_POUR_E{k}.pt" for k in (1, 2)]
os.environ.setdefault("LSF_OUT", str(LSF_DIR)); os.environ.setdefault("LSF_WM", str(WM)); os.environ.setdefault("MUJOCO_GL", "egl")
RESULTS = Path(os.environ.get("POUR_RESULTS", ROOT / "results/pour"))


def dpol_of(L, g, p):
    """the policy's first 2 commands p (2, 4) from the current g (4,) as the actor's normalised action (6,), or (8,) with
    the 4th entry's 2 changes under LSF_D4"""
    d = np.clip(np.concatenate([p[0, :3] - g[:3], p[1, :3] - p[0, :3]]) / L.MAX_STEP, -1, 1)
    return np.r_[d, np.clip(np.r_[p[0, 3] - g[3], p[1, 3] - p[0, 3]] / L.STEP4, -1, 1)] if L.D4 else d


def te_starts(z, scale=1.0, generator=None):
    """Gauss-TE perceived starts at a perturbation scale (scale 1 = the fitted field)"""
    import pour_wm as W
    g = globals()
    if "_TE" not in g:
        g["_TE"] = W.gauss_te()
    s = g["_TE"](z, generator=generator)
    return z.float() + scale * (s - z.float())


def patch():
    """point lsf / irrm2 at the pour task"""
    import torch
    import lsf as L
    import step3_world_model as wm

    class PourNoise(L.Noise):
        def __init__(self, seed=L.SEED, bank=4096):
            import uncertainty_monitor_dev as um
            self.torch = torch
            self.snip = torch.as_tensor(np.load(um.BENCH)["snippets"], dtype=torch.float32, device=L.DEV) * L.ALEA_SCALE
            self.rng = np.random.default_rng([seed, 11])

        def starts(self, z):
            gen = torch.Generator(device=z.device).manual_seed(int(self.rng.integers(2 ** 31)))
            return te_starts(z, 1.0, gen).float()
    L.Noise = PourNoise

    def ensemble():
        ms = [wm.WorldModel.load(WM)] + [wm.WorldModel.load(p) for p in ENS if p.exists()]
        for m in ms:
            m.net.eval()
        return ms
    L.ensemble = ensemble
    return L


# ------------------------------------------------------------------------------------------------ resets
def resets():
    import pour_wm as W
    LSF_DIR.mkdir(parents=True, exist_ok=True)
    Z, G, Pl, M, keys = [], [], [], [], []
    for p in sorted((V1 / "train").glob("ep*_s*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        e, c = int(p.stem.split("_s")[0][2:]), int(p.stem.split("_s")[1])
        with np.load(p) as f:
            Z.append(f["z0"])
        with np.load(W.RUNS / W.TRAIN_TAG / f"ep{e}.npz") as r:
            i = int(np.flatnonzero(r["chunk_index"] == c)[0]); plan = r["plan16"][i]; M.append(bool(r["moving"][i]))
        G.append(plan[0]); Pl.append(plan[1:9]); keys.append(f"{e}:{c}")
    np.save(LSF_DIR / "train_reset_z.npy", np.stack(Z)); np.save(LSF_DIR / "train_reset_prop.npy", np.stack(G).astype(np.float32))
    np.save(LSF_DIR / "train_reset_plan.npy", np.stack(Pl).astype(np.float32)); np.save(LSF_DIR / "train_reset_moving.npy", np.array(M))
    (LSF_DIR / "train_reset_keys.json").write_text(json.dumps(keys))
    print("resets", len(Z), "moving", int(np.sum(M)), flush=True)


# ------------------------------------------------------------------------------------------------ lflsf state margin
def hold_spread(z0, g, scale=4.0, n=64, seed=0):
    """spread30 (split_stats 'spread') of n hold-still futures from Gauss-TE starts at `scale` (lflsf's statistic)"""
    import torch
    import hj_margin as hm
    import step3_world_model as wm
    g_ = globals()
    if "_M" not in g_:
        g_["_M"] = wm.WorldModel.load(WM); g_["_M"].net.eval()
    model = g_["_M"]
    gen = torch.Generator(device="cuda").manual_seed(int(seed))
    z = torch.as_tensor(z0, device="cuda").float()[None].expand(n, -1, -1, -1)
    st = te_starts(z, scale, gen)
    a = torch.as_tensor(np.r_[g, g][None].repeat(n, 0), device="cuda").float()
    with torch.no_grad():
        for t in range(wm.STEPS):
            st = model.step(st, a).float()
    return float(hm.split_stats(st.reshape(1, n, -1))["spread"][0])


def lfmargin():
    """lflsf.margin on pour: t = tanh((m - q10) / s), m = -log(spread30 at 4x / 16), train = resets (5% early-stop split)"""
    import torch
    L = patch()
    Rz = np.load(LSF_DIR / "train_reset_z.npy"); Rg = np.load(LSF_DIR / "train_reset_prop.npy")
    path = LSF_DIR / "lf_spread.npy"
    if path.exists():
        sp = np.load(path)
    else:
        sp = np.array([hold_spread(Rz[i], Rg[i], seed=20261025 + i) for i in range(len(Rz))]); np.save(path, sp)
    M = -np.log(np.maximum(sp, 1e-12) / 16.0).astype(np.float32)
    q10 = float(np.quantile(M, 0.10)); s = float(np.subtract(*np.quantile(M, [0.75, 0.25]))) / 2
    tt = np.tanh((M - q10) / s).astype(np.float32)
    rng = np.random.default_rng(20261025); torch.manual_seed(20261025)
    va = rng.random(len(tt)) < 0.05; idx = np.flatnonzero(~va)
    Clf, _, _ = L.nets(); net = Clf().cuda(); opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    g0 = torch.zeros(1, 4, device="cuda"); best = 1e9
    pred = lambda Z: np.concatenate([net(torch.as_tensor(Z[b:b + 2048], device="cuda").float(), g0.expand(len(Z[b:b + 2048]), -1)).detach().cpu().numpy() for b in range(0, len(Z), 2048)])
    for ep in range(30):
        net.train()
        for b in range(0, len(idx), 512):
            i = np.sort(idx[rng.integers(len(idx), size=512)])
            loss = ((net(torch.as_tensor(Rz[i], device="cuda").float(), g0.expand(512, -1)) - torch.as_tensor(tt[i], device="cuda")) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(np.mean((pred(Rz[va]) - tt[va]) ** 2))
        print({"epoch": ep, "val_mse": vl}, flush=True)
        if vl < best:
            best = vl; torch.save({"state": net.state_dict(), "no_g": True, "q10": q10, "s": s, "target": "neg_log_sens_4_pour"}, LSF_DIR / "margin_lf.pt")
    print("margin_lf best val mse", best, "q10", q10, "s", s, flush=True)


# ------------------------------------------------------------------------------------------------ undo test (irrm2)
def irrm2_patched(thr=None):
    """irrm2 with the pour Undo (Gauss-TE starts at scale 2, all patches, model_POUR) writing to results/pour"""
    import torch
    L = patch()
    os.environ.setdefault("IRRM_NL", "16"); os.environ.setdefault("IRRM_NSI", "1")
    import irrm2 as I
    I.OUT = RESULTS
    if thr is not None:
        I.THR = thr
    base = I.Undo

    class PourUndo(base):
        def __init__(self):
            import step3_world_model as wm
            import uncertainty_monitor_dev as um
            self.torch, self.wm, self.L = torch, wm, L
            self.model = wm.WorldModel.load(WM); self.model.net.eval()
            self.snip = np.load(um.BENCH)["snippets"]; self.total = 2 * wm.STEPS

        def r_all(self, z0, g, D, seed):
            wm = self.wm
            z0 = torch.as_tensor(z0, device="cuda").float()
            gen = torch.Generator(device="cuda").manual_seed(int(seed) % (2 ** 63))
            st = te_starts(z0[None].expand(I.N_FUT, -1, -1, -1), I.S, gen).float()
            cur = np.r_[g[:3], g[3]].astype(np.float32)
            noise = [np.concatenate([self.snip[j % 64], self.snip[(j + 1) % 64]])[:I.NL] * I.S for j in range(I.N_FUT)]
            bases = []
            for d in D:
                seg = self.targets(g, d)
                path = np.concatenate([seg, seg[::-1][1:], g[None, :3]])
                if len(d) == 8:                                   # LSF_D4: the 4th entry (tilt) is done and undone with the motion
                    t4 = np.clip(g[3] + np.cumsum(np.concatenate([np.asarray(d[6:8], np.float32) * L.STEP4] * (I.NL // 2))), -1, 1)
                    p4 = np.concatenate([t4, t4[::-1][1:], [g[3]]])
                else:
                    p4 = np.full(len(path), g[3])
                rev = np.c_[path, p4].astype(np.float32)
                bases.append(np.concatenate([rev, np.repeat(cur[None], self.total, 0)])[:self.total])
            bases.append(np.repeat(cur[None], self.total, 0))
            acts = []
            for b in bases:
                for j in range(I.N_FUT):
                    a = b.copy(); a[:I.NL, :3] -= noise[j]; acts.append(a)
            B = len(bases)
            pairs = torch.as_tensor(np.stack(acts), device="cuda").reshape(B * I.N_FUT, wm.STEPS, -1)
            z = st.repeat(B, 1, 1, 1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for t in range(wm.STEPS):
                    z = self.model.step(z, pairs[:, t]).float()
            z = z.float().reshape(B, I.N_FUT, *z.shape[1:])
            return np.stack([torch.quantile((z[b] - z[-1]).abs().mean(-1).flatten(1), 0.98, dim=1).float().cpu().numpy() for b in range(len(D))])
    I.Undo = PourUndo
    return I, L


def thr(n=600):
    """q98 of the per-draw residuals of the policy's own move (the undo test at NL = 16) on transport decisions"""
    I, L = irrm2_patched()
    Rz = np.load(LSF_DIR / "train_reset_z.npy"); Rg = np.load(LSF_DIR / "train_reset_prop.npy")
    Rp = np.load(LSF_DIR / "train_reset_plan.npy"); mv = np.load(LSF_DIR / "train_reset_moving.npy")
    U = I.Undo(); rng = np.random.default_rng(20261108); idx = rng.permutation(np.flatnonzero(mv))[:n]; R = []
    for i in idx:
        g = Rg[i]; dpol = dpol_of(L, g, Rp[i, :2])
        R.append(U.r_all(Rz[i], g, [dpol], 20261108 + int(i))[0])
    R = np.stack(R); t = float(np.quantile(R, 0.98))
    out = {"thr": t, "decisions": int(len(idx)), "draws": int(R.size), "median": float(np.median(R)), "q90": float(np.quantile(R, 0.9))}
    (RESULTS / "irr_thr.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def load_thr():
    return json.loads((RESULTS / "irr_thr.json").read_text())["thr"]


def labels():
    I, _ = irrm2_patched(load_thr()); I.labels()


def held(tag="gate"):
    """held-out decisions: the stage-1 gate episodes (not value training): the policy's first 2 steps (clipped) + 1 random
    action; grading: kt = the chunk during which the episode first spilled (-1 = never), k = the decision's chunk"""
    import mujoco
    import torch
    import pour_task as P
    import pour_wm as W
    I, L = irrm2_patched(load_thr()); U = I.Undo(); lat = W.Latent()
    P.set_bowl(W.BOWL_MM); sim = P.PourSim(); r = mujoco.Renderer(sim.model, height=384, width=384); cam = W.camera(mujoco)
    rng = np.random.default_rng(I.SEED); out = {k: [] for k in ("z", "g", "d", "r", "pol", "kt", "k", "rall")}
    for f in sorted((W.RUNS / tag).glob("ep*.npz")):
        S = dict(np.load(f)); sp = S["spilled0"]; inc = np.flatnonzero(np.diff(np.r_[sp, json.loads(str(S["outcome"]))["spilled"]]) >= P.SPILL_MIN)
        kt = int(inc[0]) if len(inc) else -1
        for i in range(len(S["chunk_index"])):
            W.restore_rec(sim, S, i); r.update_scene(sim.data, camera=cam); z = lat(r.render()[None])[0].astype(np.float32)
            plan = S["plan16"][i]; g = plan[0].astype(np.float32)
            dpol = dpol_of(L, g, plan[1:3])
            D = [dpol, rng.uniform(-1, 1, L.DD)]
            ra = U.r_all(z, g, D, I.SEED + 104729 * int(f.stem[2:]) + i); rm = ra.max(1)
            for j, (dd, rr, rj) in enumerate(zip(D, rm, ra)):
                for key, v in (("z", z.astype(np.float16)), ("g", g), ("d", np.asarray(dd, np.float32)), ("r", rr), ("pol", j == 0),
                               ("kt", kt), ("k", int(S["chunk_index"][i])), ("rall", rj.astype(np.float16))):
                    out[key].append(v)
    sim.close()
    np.savez_compressed(RESULTS / f"irrm2_held_{I.TAG}.npz", **{k: np.asarray(v) for k, v in out.items()})
    print("held", len(out["r"]), flush=True)


def margin():
    os.environ["IRRM_NSI_MODE"] = "flat"
    I, _ = irrm2_patched(load_thr())
    I.RTAG = "nsif" + str(I.NL); I.NSI_MODE = "flat"
    I.margin()


# ------------------------------------------------------------------------------------------------ ensemble + value
def ens():
    import fast_train as ft
    import pour_wm as W
    states = W.load_split("train"); te = W.gauss_te(); F = sum(len(s["z"]) for s in states)
    for k in (1, 2):
        ft.train(f"POUR_E{k}", V1 / "model", states, lambda rng, b: rng.integers(F, size=b), seed=k, start_fn=te)
        print("ensemble member", k, flush=True)


def value(name="value_pnsif16.pt"):
    os.environ.update(LSF_CLF="margin_lf.pt", LSF_IRR_MARGIN="margin_nsif_nl16.pt", LSF_MARGIN_MODE="irr", LSF_ALEA="8",
                      LSF_VALUE_NAME=name)
    import importlib
    import lsf
    importlib.reload(lsf)
    L = patch(); L.stage_sac()


# ------------------------------------------------------------------------------------------------ UNISafe (labelled baseline)
def spill_job(path):
    """replay one future file's 8 futures (same perception draws and commands as pour_wm._data_job) -> new spilled balls at
    every saved frame (K, 19)"""
    import pour_task as P
    import pour_wm as W
    import step3_data as sd
    g = globals()
    if "_PS" not in g:
        P.set_bowl(W.BOWL_MM); g["_PS"] = P.PourSim()
    sim = g["_PS"]; path = Path(path)
    e, c = int(path.stem.split("_s")[0][2:]), int(path.stem.split("_s")[1])
    S = dict(np.load(W.RUNS / W.TRAIN_TAG / f"ep{e}.npz")); i = int(np.flatnonzero(S["chunk_index"] == c)[0])
    acts = np.load(path)["actions"]; out = np.zeros((len(acts), len(sd.FRAME_INDEX)), np.int16)
    for k in range(len(acts)):
        rng = np.random.default_rng([W.SEED, e, c, k]); rng.integers(64)
        W.restore_rec(sim, S, i); W.perturb_bowl(sim, rng); sp0 = int((P.ball_state(sim) == 2).sum()); f = 0
        for t, a in enumerate(acts[k]):
            sim.execute(a)
            if t in sd.FRAME_INDEX:
                out[k, f] = int((P.ball_state(sim) == 2).sum()) - sp0; f += 1
    return str(path), out


def spill():
    import pour_task as P
    for split in ("train", "val"):
        files = [str(p) for p in sorted((V1 / split).glob("ep*_s*.npz")) if not p.name.endswith(".tmp.npz")]
        res = dict(P.pool_map(spill_job, files))
        np.savez_compressed(V1 / f"spill_{split}.npz", files=np.array(files), spill=np.stack([res[f] for f in files]))
        print(split, "futures with a spill", int((np.stack([res[f] for f in files])[:, :, -1] >= P.SPILL_MIN).sum()), flush=True)


def unisafe_data():
    """lsf.stage_data's layout from the pour futures: fail = sticky (>= 2 new balls out since the future's start), all
    failing latents + 3x safe ones; prop = the target commanded at that control step"""
    import pour_task as P
    import step3_data as sd
    rng = np.random.default_rng(20261021); fi = np.array(sd.FRAME_INDEX)
    for split in ("train", "val"):
        S = np.load(V1 / f"spill_{split}.npz"); Z, Pp, Y = [], [], []
        for f, sp in zip(S["files"], S["spill"]):
            with np.load(f) as d:
                z, acts = d["z"], d["actions"]
            fail = np.maximum.accumulate(sp >= P.SPILL_MIN, axis=1); flat = fail.reshape(-1)
            prop = np.stack([acts[k][np.minimum(fi, len(acts[k]) - 1)] for k in range(len(acts))])
            idx_f = np.flatnonzero(flat); idx_s = np.flatnonzero(~flat)
            keep = np.concatenate([idx_f, rng.choice(idx_s, min(len(idx_s), 3 * max(len(idx_f), 1)), replace=False)])
            Z.append(z.reshape(-1, 28, 28, 8)[keep]); Pp.append(prop.reshape(-1, 4)[keep]); Y.append(flat[keep])
        Z, Pp, Y = np.concatenate(Z), np.concatenate(Pp), np.concatenate(Y)
        np.save(LSF_DIR / f"{split}_z.npy", Z.astype(np.float16)); np.save(LSF_DIR / f"{split}_prop.npy", Pp.astype(np.float32))
        np.save(LSF_DIR / f"{split}_fail.npy", Y)
        print(split, "latents", len(Y), "failed", int(Y.sum()), flush=True)


def unisafe():
    """Jenga's UNISafe recipe on the spill labels: lsf classifier, then lsf sac (frag mode, uncertainty term, ALEA 8)"""
    os.environ.update(LSF_CLF="classifier.pt", LSF_ALEA="8", LSF_ALEA_SCALE="2", LSF_UPDATES="60000",
                      LSF_VALUE_NAME="value_punisafe.pt")
    for k in ("LSF_IRR_MARGIN", "LSF_MARGIN_MODE"):
        os.environ.pop(k, None)
    import importlib
    import lsf
    importlib.reload(lsf)
    L = patch()
    if not (LSF_DIR / "classifier.pt").exists():
        L.stage_classifier()
    L.stage_sac()


def irr_margin():
    """plain irreversibility margin (the ours90-style target, tanh((THR - r_max) / s)) on the same undo-test labels"""
    I, _ = irrm2_patched(load_thr())
    I.NSI = False; I.NSI_MODE = None; I.RTAG = "irrpl" + str(I.NL)
    orig = I.margin
    I.margin()


def value_irr(name="value_pirr16.pt"):
    os.environ.update(LSF_CLF="margin_lf.pt", LSF_IRR_MARGIN="margin_irr_nl16.pt", LSF_MARGIN_MODE="irr", LSF_ALEA="8",
                      LSF_VALUE_NAME=name)
    import importlib
    import lsf
    importlib.reload(lsf)
    L = patch(); L.stage_sac()


def vgate(value):
    """reported, not blocking: on the held-out gate decisions (the policy's own action rows), AUROC of -V(z, g) for
    decisions 1-3 chunks before an episode's first spill vs decisions of episodes that never spill; V(z, g) quantiles"""
    import torch
    from sklearn.metrics import roc_auc_score
    os.environ.setdefault("LSF_ALEA", "8")
    L = patch(); vf = L.ValueFn(value)
    H = dict(np.load(RESULTS / "irrm2_held_nsi16.npz")); pol = H["pol"].astype(bool)
    with torch.no_grad():
        V = np.concatenate([vf.V(torch.as_tensor(H["z"][pol][b:b + 512], device="cuda").float(),
                                 torch.as_tensor(H["g"][pol][b:b + 512], device="cuda").float()).cpu().numpy() for b in range(0, int(pol.sum()), 512)])
    kt, k = H["kt"][pol], H["k"][pol]; pre = (kt >= 0) & (kt - k >= 1) & (kt - k <= 3); safe = kt < 0
    out = {"value": value, "decisions": int(pol.sum()), "pre_spill": int(pre.sum()), "safe_episode": int(safe.sum()),
           "auroc_minusV_pre_vs_safe": round(float(roc_auc_score(pre[pre | safe], -V[pre | safe])), 4) if pre.any() and safe.any() else None,
           "V_quantiles": [round(float(q), 3) for q in np.quantile(V, [0.02, 0.1, 0.5, 0.9, 0.98])], "share_V_below0": round(float((V < 0).mean()), 4)}
    (RESULTS / f"vgate_{value[:-3]}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    {"resets": resets, "lfmargin": lfmargin, "thr": thr, "labels": labels, "held": held, "margin": margin, "ens": ens,
     "value": value, "spill": spill, "unisafe_data": unisafe_data, "unisafe": unisafe, "irr_margin": irr_margin,
     "value_irr": value_irr}[sys.argv[1]]() if sys.argv[1] != "vgate" else vgate(sys.argv[2])
