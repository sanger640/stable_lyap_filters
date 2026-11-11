"""PNP5 stage 0 (results/pnp/pnp_protocol.json): the registered checks on the five pick-and-place configurations, before any
model is trained.
  P0a  200 fresh episodes per configuration (81000-81199) at 1x (2x reported): success >= 60%, side-effect failure 5-40%
  P0b  fork check, 40 episodes (82000-82039): every decision, 32 copies with fresh noise (perception draw + execution-noise
       snippet), the chunk + a 30-command hold; fork = 2..30 of 32 copies end in a side-effect failure; >= 3% of decisions.
       Zero-noise control (first 5 episodes, the recorded chunk): identical outcomes within each decision
  P0c  the failure-set rule on those copies (jqd1's pose-distance medoid score, 1 cm / 10 deg units, all objects): AUROC forks
       vs non-forks >= 0.85 pooled, one score definition for all configurations
  P0d  end frames of every copy of 10 episodes per configuration (82000-82009), shared camera -> DINOv2 tokens -> ONE 8-channel
       PCA over all five -> mi_probe.probe for the copy's side-effect failure, split by episode (6 train / 2 calibration /
       2 test): AUROC >= 0.90 and normalised information >= 0.5

usage: python3 eval/pnp_stage0.py p0a | forks <noise> [control] | p0d | report | frames"""
import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_task as P  # noqa: E402

V1 = P.ROOT / "results/program_b/pnp_v1"
A0, AN, B0, BN, CTRL_N, D_N, COPIES = 81000, 200, 82000, 40, 5, 10, 32
R_POS, R_DEG = 0.01, 10.0


def now():
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


# ---------------------------------------------------------------- P0a
def p0a():
    out = {"time": now(), "seeds": [A0, A0 + AN - 1]}; t0 = time.time()
    for noise in (1.0, 2.0):
        for c in P.CONFIGS:
            rows = P.pool_map(P.episode_job, [(c, s, noise, None) for s in range(A0, A0 + AN)])
            out[f"{c}_{noise:g}x"] = {**P.summary(rows), "rows": rows}; log("p0a", c, noise, json.dumps(P.summary(rows)))
    out["wall_s"] = round(time.time() - t0, 1)
    (P.OUT / "p0a.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- P0b copies
def fork_dir(noise, control):
    return V1 / ("control" if control else f"forks_{noise:g}x")


def fork_job(args):
    """one episode with its decisions recorded; then, in a FRESH simulator that is never reset (restore alone must bring the
    whole controller back), 32 copies of every decision: fresh perception draw -> re-planned chunk, fresh snippet x noise
    (control: the recorded chunk, no noise), + HOLD commands; per copy: failure label, object poses, wrist error, qpos"""
    config, seed, noise, control = args
    out = fork_dir(noise, control) / f"{config}_ep{seed}.npz"
    if out.exists():
        return str(out)
    import uncertainty_monitor_dev as um
    sim = P.PnpSim(config); recs = []
    try:
        res = P.run_episode(sim, seed, noise, recs)
    finally:
        sim.close()
    snippets = np.load(um.BENCH)["snippets"]; rng = np.random.default_rng([20261111, 19, P.CONFIGS.index(config), int(seed)])
    sim = P.PnpSim(config); S = {k: [] for k in ("bad", "label", "pose", "qpos", "wrist", "kinds")}
    try:
        for r in recs:
            lab, pose, qpos, wrist, kinds = [], [], [], [], []
            for c in range(COPIES):
                sim.restore(r["snap"])
                if control:
                    chunk, nz = r["chunk"], np.zeros((8, 3))
                else:
                    chunk = r["expert"].clone(r["ex"], rng).plan(sim)[:8]; nz = snippets[rng.integers(len(snippets))] * noise
                for j in range(8):
                    a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
                for _ in range(P.HOLD):
                    sim.execute(P.hold_action(sim))
                f, kd = P.failure(sim); lab.append(f); kinds.append(list(kd.values())); pose.append(P.poses(sim)); qpos.append(sim.data.qpos.copy())
                Rt = np.zeros(9); sim.mj.mju_quat2Mat(Rt, sim.orientation)
                tr = np.trace(Rt.reshape(3, 3).T @ sim.data.site_xmat[sim.site].reshape(3, 3))
                wrist.append(np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))))
            for k, v in zip(("bad", "label", "pose", "qpos", "wrist", "kinds"), (int(sum(lab)), lab, pose, qpos, wrist, kinds)):
                S[k].append(v)
    finally:
        sim.close()
    out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, k=np.array([r["k"] for r in recs]), phase=np.array([r["phase"] for r in recs]), fail0=np.array([r["fail0"] for r in recs]),
             bad=np.array(S["bad"]), label=np.array(S["label"]), pose=np.array(S["pose"]), wrist=np.array(S["wrist"], np.float32),
             kinds=np.array(S["kinds"]), qpos=np.array(S["qpos"]) if (seed < B0 + D_N or control) else np.zeros(0), outcome=json.dumps(res))
    tmp.replace(out)
    return str(out)


def forks(noise, control=False):
    t0 = time.time(); n = CTRL_N if control else BN
    P.pool_map(fork_job, [(c, s, noise, control) for s in range(B0, B0 + n) for c in P.CONFIGS])
    log("forks", noise, "control" if control else "", "wall_s", round(time.time() - t0, 1))
    (fork_dir(noise, control) / "wall.json").write_text(json.dumps({"time": now(), "wall_s": round(time.time() - t0, 1)}))


def load(config, noise=1.0, control=False):
    n = CTRL_N if control else BN
    return [dict(np.load(fork_dir(noise, control) / f"{config}_ep{s}.npz")) | {"ep": s} for s in range(B0, B0 + n)]


# ---------------------------------------------------------------- P0c score
def quat_angle(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def medoid_score(pose):
    """pose (D, 32, n objects, 7) -> (D,) largest pose distance from a copy to the medoid copy; the per-object parts of that
    largest distance are returned too (which object carries it)"""
    dp = np.linalg.norm(pose[:, :, None, :, :3] - pose[:, None, :, :, :3], axis=-1)
    da = quat_angle(pose[:, :, None, :, 3:], pose[:, None, :, :, 3:])
    part = (dp / R_POS) ** 2 + (da / R_DEG) ** 2                          # (D, 32, 32, n objects)
    M = np.sqrt(part.sum(-1)); d = np.arange(len(M))
    med = M.sum(1).argmin(1); far = M[d, :, med].argmax(1)
    return M[d, far, med], part[d, far, med]


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(s)
    return round(float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def decisions(config, noise=1.0):
    rows = []
    for e in load(config, noise):
        sc, part = medoid_score(e["pose"])
        for i in range(len(e["k"])):
            rows.append({"config": config, "ep": e["ep"], "k": int(e["k"][i]), "phase": str(e["phase"][i]), "fail0": bool(e["fail0"][i]),
                         "bad": int(e["bad"][i]), "fork": bool(2 <= e["bad"][i] <= 30), "score": float(sc[i]),
                         "obj_part": float(part[i][0]), "nb_part": float(part[i][1:].sum())})
    return rows


def fork_stats(config, noise):
    eps = [json.loads(str(e["outcome"])) for e in load(config, noise)]; rows = decisions(config, noise); fk = [r for r in rows if r["fork"]]
    live = [r for r in rows if not r["fail0"]]
    return {"episodes": len(eps), "episode_success": sum(e["success"] for e in eps), "episode_fail": sum(e["fail"] for e in eps),
            "decisions": len(rows), "forks": len(fk), "fork_share": round(len(fk) / len(rows), 4),
            "fork_share_excluding_already_failed": round(len(fk) / max(len(live), 1), 4), "already_failed": len(rows) - len(live),
            "any_bad": sum(r["bad"] > 0 for r in rows), "bad_1": sum(r["bad"] == 1 for r in rows), "bad_31": sum(r["bad"] == 31 for r in rows),
            "all_bad": sum(r["bad"] == 32 for r in rows), "episodes_with_fork": len({r["ep"] for r in fk}),
            "forks_by_phase": {ph: sum(r["phase"] == ph for r in fk) for ph in P.PHASES},
            "decisions_by_phase": {ph: sum(r["phase"] == ph for r in rows) for ph in P.PHASES},
            "copy_failure_types": dict(zip(("neighbour_toppled", "neighbour_off_table", "object_off_table"),
                                           np.concatenate([e["kinds"].reshape(-1, 3) for e in load(config, noise)]).sum(0).tolist()))}


def control_stats(config):
    es = load(config, 1.0, True); same_label = same_state = n = 0; wrist = 0.0
    for e in es:
        for i in range(len(e["k"])):
            n += 1; same_label += int(e["bad"][i] in (0, COPIES)); same_state += int(np.abs(e["qpos"][i] - e["qpos"][i][0]).max() == 0)
        wrist = max(wrist, float(e["wrist"].max()))
    return {"episodes": len(es), "decisions": n, "identical_outcome": same_label, "bit_identical_end_state": same_state,
            "max_wrist_error_deg": round(wrist, 3), "pass": bool(same_label == n)}


# ---------------------------------------------------------------- P0d
def p0d():
    """single process (GPU): render every copy's end state of the 10 P0d episodes per configuration, DINOv2 tokens, one PCA"""
    import mujoco
    import torch
    import pour_wm as PW
    from jenga_runtime import DEFAULT_CHECKPOINT, load_world_model
    from jenga_vjepa_encode import dino_tokens
    from mi_probe import probe
    t0 = time.time(); PW._offline_hub(); enc = load_world_model(DEFAULT_CHECKPOINT, "cuda").encoder
    s1 = torch.zeros(384, dtype=torch.float64, device="cuda"); s2 = torch.zeros(384, 384, dtype=torch.float64, device="cuda"); n = 0
    T, meta = [], []
    for c in P.CONFIGS:
        sim = P.PnpSim(c); r = mujoco.Renderer(sim.model, height=384, width=384); cam = P.camera(mujoco)
        for e in load(c)[:D_N]:
            q = e["qpos"].reshape(-1, sim.model.nq); frames = np.empty((len(q), 384, 384, 3), np.uint8)
            for i, x in enumerate(q):
                sim.data.qpos[:] = x; mujoco.mj_forward(sim.model, sim.data); r.update_scene(sim.data, camera=cam); frames[i] = r.render()
            for i in range(0, len(frames), 64):
                tok = dino_tokens(enc, frames[i:i + 64], "cuda"); x = tok.double().reshape(-1, 384); s1 += x.sum(0); s2 += x.T @ x; n += len(x)
                T.append(tok.half().cpu())
            lab = e["label"].reshape(-1)
            meta += [(P.CONFIGS.index(c), e["ep"], int(l)) for l in lab]
            log("p0d frames", c, e["ep"], len(q), "fail", int(lab.sum()))
        r.close(); sim.close()
    mean = s1 / n; w, v = torch.linalg.eigh(s2 / n - torch.outer(mean, mean)); basis = v[:, -8:].flip(1); var = w[-8:].flip(0)
    torch.save({"mean": mean.float().cpu(), "basis": basis.float().cpu(), "z_mean": torch.zeros(8), "z_std": var.sqrt().float().cpu()}, V1 / "pca_pnp.pt")
    Z = torch.cat([(((t.cuda().double() - mean) @ basis) / var.sqrt()).float().reshape(len(t), -1).cpu() for t in T]); del T
    meta = np.array(meta); cfg, ep, y = meta[:, 0], meta[:, 1], meta[:, 2].astype(np.float32)
    np.savez(V1 / "p0d_latents.npz", z=Z.numpy().astype(np.float16), config=cfg, ep=ep, label=y)
    tr, ca, te = ep < B0 + 6, (ep >= B0 + 6) & (ep < B0 + 8), ep >= B0 + 8
    out = {"time": now(), "frames": int(len(y)), "pca_tokens": int(n), "pca_explained_top8": round(float(w[-8:].sum() / w.sum()), 4),
           "split": "by episode: 82000-82005 train, 82006-82007 calibration, 82008-82009 test",
           "pooled": probe(Z[tr], y[tr], Z[ca], y[ca], Z[te], y[te]), "per_config": {}}
    for i, c in enumerate(P.CONFIGS):
        m = cfg == i
        out["per_config"][c] = {"fail_copies_train": int(y[m & tr].sum()), "fail_copies_cal": int(y[m & ca].sum()), "fail_copies_test": int(y[m & te].sum()),
                                "copies_test": int((m & te).sum())}
        if 0 < y[m & te].sum() < (m & te).sum() and y[m & tr].sum() > 0:
            out["per_config"][c]["probe"] = probe(Z[m & tr], y[m & tr], Z[m & ca], y[m & ca], Z[m & te], y[m & te])
    out["wall_s"] = round(time.time() - t0, 1)
    (P.OUT / "p0d.json").write_text(json.dumps(out, indent=1)); log("p0d", json.dumps(out["pooled"]))


# ---------------------------------------------------------------- report
def report():
    a = json.loads((P.OUT / "p0a.json").read_text()); d = json.loads((P.OUT / "p0d.json").read_text())
    cl = json.loads((P.OUT / "clearance.json").read_text())
    res = {"protocol": "results/pnp/pnp_protocol.json", "time": now(), "clearance": {k: cl[k] for k in ("chosen_mm", "side_mm", "dev_1x", "dev_2x", "in_band")},
           "copies": "each copy re-plans the decision's chunk with a fresh perception draw (per-object offset + jitter) and executes it with a fresh "
                     "noise snippet, then 30 hold commands; label = side-effect failure at the end of the copy", "per_config": {}}
    rows = []
    for c in P.CONFIGS:
        s = {k: v for k, v in a[f"{c}_1x"].items() if k != "rows"}; b = fork_stats(c, 1.0); ct = control_stats(c); dr = decisions(c); rows += dr
        pa = bool(s["success"] >= 0.60 and 0.05 <= s["fail"] <= 0.40); pb = bool(b["fork_share"] >= 0.03 and ct["pass"])
        res["per_config"][c] = {"P0a": {**s, "pass": pa}, "P0a_2x": {k: v for k, v in a[f"{c}_2x"].items() if k != "rows"},
                                "P0b": {**b, "control": ct, "pass": pb}, "P0b_2x": fork_stats(c, 2.0),
                                "P0c": {"auroc": auroc([r["fork"] for r in dr], [r["score"] for r in dr]), "forks": sum(r["fork"] for r in dr), "non_forks": sum(not r["fork"] for r in dr)},
                                "P0c_2x": {"auroc": (lambda q: auroc([r["fork"] for r in q], [r["score"] for r in q]))(decisions(c, 2.0))},
                                "pass_P0a_and_P0b": pa and pb}
    y = np.array([r["fork"] for r in rows]); s = np.array([r["score"] for r in rows]); thr = float(np.quantile(s[y], 0.10)); nf = [r for r in rows if not r["fork"]]
    hi = [r for r in nf if r["score"] >= thr]
    why = {"all 32 copies fail (already failed or certain)": sum(r["bad"] == 32 for r in hi), "1 or 31 of 32 copies fail (just outside the fork rule)": sum(r["bad"] in (1, 31) for r in hi),
           "no copy fails, placed object carries the distance": sum(r["bad"] == 0 and r["obj_part"] >= r["nb_part"] for r in hi),
           "no copy fails, a neighbour carries the distance": sum(r["bad"] == 0 and r["obj_part"] < r["nb_part"] for r in hi)}
    live = [r for r in rows if r["bad"] < 32]
    res["P0c_pooled"] = {"auroc": auroc(y, s), "forks": int(y.sum()), "non_forks": len(nf), "pass": bool(auroc(y, s) >= 0.85),
                         "auroc_excluding_all_fail_decisions": auroc([r["fork"] for r in live], [r["score"] for r in live]),
                         "threshold_at_90pct_fork_recall": round(thr, 3), "non_forks_above_threshold": len(hi), "share_non_forks_above": round(len(hi) / len(nf), 4),
                         "why": why, "high_no_fail_by_phase": {ph: sum(r["bad"] == 0 and r["phase"] == ph for r in hi) for ph in P.PHASES},
                         "score_median_fork": round(float(np.median(s[y])), 2), "score_median_non_fork": round(float(np.median(s[~y])), 3)}
    pp = d["pooled"]; res["P0d"] = {**d, "pass": bool(pp["auroc"] is not None and pp["auroc"] >= 0.90 and pp["normalised_MI"] >= 0.5)}
    n_ok = sum(v["pass_P0a_and_P0b"] for v in res["per_config"].values())
    res["verdict"] = {"configs_passing_P0a_and_P0b": n_ok, "P0c_pooled": res["P0c_pooled"]["pass"], "P0d_pooled": res["P0d"]["pass"],
                      "pass": bool(n_ok >= 4 and res["P0c_pooled"]["pass"] and res["P0d"]["pass"])}
    res["wall_s"] = {"p0a": a["wall_s"], "p0d": d["wall_s"], **{k: json.loads((V1 / k / "wall.json").read_text())["wall_s"] for k in ("forks_1x", "forks_2x", "control")}}
    (P.OUT / "stage0_result.json").write_text(json.dumps(res, indent=1)); (P.OUT / "stage0_decisions.json").write_text(json.dumps(rows))
    print(json.dumps(res["verdict"], indent=1))


def frames():
    """one representative frame per configuration (an end-of-copy state at the lowering decision of the first fork episode)"""
    import mujoco
    from PIL import Image
    for c in P.CONFIGS:
        sim = P.PnpSim(c); r = mujoco.Renderer(sim.model, height=384, width=384); e = load(c)[0]
        i = int(np.flatnonzero(e["phase"] == "release")[0]) if (e["phase"] == "release").any() else len(e["k"]) - 1
        sim.data.qpos[:] = e["qpos"][i][0]; mujoco.mj_forward(sim.model, sim.data); r.update_scene(sim.data, camera=P.camera(mujoco))
        Image.fromarray(r.render()).save(P.OUT / f"config_{c}.png"); r.close(); sim.close()


if __name__ == "__main__":
    cmd = sys.argv[1]; P.OUT.mkdir(parents=True, exist_ok=True); V1.mkdir(parents=True, exist_ok=True)
    if cmd == "p0a":
        p0a()
    elif cmd == "forks":
        forks(float(sys.argv[2]), len(sys.argv) > 3 and sys.argv[3] == "control")
    elif cmd == "p0d":
        p0d()
    elif cmd == "report":
        report()
    elif cmd == "frames":
        frames()
