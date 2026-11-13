"""why the value filter does not help (exploratory): (A) is the world model right for SHIFTED chunks? (B) do the value's carry edits
change the real outcome, and does Q rank shifts by their real outcome? Run with PNP_LABEL_SIM=cpu PNP_WIDE=1 (the arm that was tested)."""
import sys, json; sys.path.insert(0, 'eval')
import numpy as np, pnp_task as P, pnp_wm as W, pnp_chunk as C1, pnp_chunkB as B
from pathlib import Path
OUT = Path('/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/why_value'); OUT.mkdir(exist_ok=True)
K = 8


def rest_job(args):
    """one gate decision, candidate shifts (C, 3) for its chunk -> per candidate (fail share, success share) over K noisy closed-loop copies"""
    import uncertainty_monitor_dev as um
    e, config, i, cands = args
    sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gate", e, config))); snippets = np.load(um.BENCH)["snippets"]; out = []
    for d in cands:
        f = s = 0
        for k in range(K):
            rng = np.random.default_rng([424242, P.CONFIGS.index(config), int(e), int(i), k])            # common draws across candidates
            W.restore_rec(sim, S, i); ex = W.expert_at(sim, S, i, e, rng)
            for c in range(P.MAX_CHUNKS):
                plan = ex.plan(sim); chunk = plan[:8].copy()
                if c == 0 and np.abs(d).max() > 0:
                    chunk[:, :3] += d
                nz = snippets[rng.integers(len(snippets))] * W.NOISE
                for j in range(8):
                    a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
                if c == 0 and np.abs(d).max() > 0:
                    ex.executed(chunk)
                if ex.phase == "done":
                    break
            for _ in range(20):
                sim.execute(P.hold_action(sim))
            o = P.outcome(sim); f += o["fail"]; s += o["success"]
        out.append((f / K, s / K))
    return (e, config, i), np.array(out)


if __name__ == "__main__":
    import torch, mujoco
    from scipy.stats import spearmanr
    D = C1.gate_rows(); F = B.FilterB(); rng = np.random.default_rng(7); live = ~D["fail0"]; t = torch
    T = lambda x: t.as_tensor(np.asarray(x), dtype=t.float32, device="cuda")
    # ---------------- A: world model on shifted chunks
    lat = W.Latent(); cam = P.camera(mujoco); rend = {}; rows = []
    for ph in ("carry", "lower"):
        ks = rng.permutation(np.flatnonzero((D["phase"] == ph) & live))[:60]
        for i in ks:
            cfg = P.CONFIGS[D["config"][i]]; sim = W.cpu_sim(cfg); r = rend.setdefault(cfg, mujoco.Renderer(sim.model, height=384, width=384))
            S = dict(np.load(W.run_file("gate", int(D["ep"][i]), cfg))); ds = np.vstack([np.zeros(3), rng.uniform(-0.01, 0.01, 3), rng.uniform(-0.03, 0.03, 3), rng.uniform(-0.05, 0.05, 3)]).astype(np.float32); fr = []
            for d in ds:
                W.restore_rec(sim, S, int(D["i"][i]))
                for a in C1.shifted(D["chunk"][i], d):
                    sim.execute(a.astype(np.float32))
                r.update_scene(sim.data, camera=cam); fr.append(r.render().copy())
            zr = T(np.asarray(lat(np.stack(fr)), np.float32)); z0 = T(D["z"][i][None]).repeat(4, 1, 1, 1)
            with t.no_grad():
                zp = B.roll(F.mdl, z0, T(np.stack([C1.shifted(D["chunk"][i], d) for d in ds])))
            for j in range(4):
                dr, dp = (zr[j] - zr[0]).flatten(), (zp[j] - zp[0]).flatten()
                rows.append((ph, float(np.abs(ds[j]).max() * 1000), float(((zp[j] - zr[j]) ** 2).mean()), float(((z0[j] - zr[j]) ** 2).mean()),
                             float((dr @ dp) / (dr.norm() * dp.norm() + 1e-9)) if j else np.nan, float(dp.norm() / (dr.norm() + 1e-9)) if j else np.nan))
    A = np.array([r[1:] for r in rows]); pha = np.array([r[0] for r in rows]); resA = {}
    for ph in ("carry", "lower"):
        for name, lo, hi in (("no shift", -1, 0.001), ("shift <= 1 cm", 0.001, 10.001), ("1-3 cm", 10.001, 30.001), ("3-5 cm", 30.001, 60)):
            m = (pha == ph) & (A[:, 0] > lo) & (A[:, 0] <= hi)
            if m.sum():
                resA[f"{ph}, {name}"] = {"n": int(m.sum()), "model_error_over_copy_error": round(float(A[m, 1].mean() / A[m, 2].mean()), 3),
                                         "cosine_predicted_vs_real_effect_of_the_shift": None if name == "no shift" else round(float(np.nanmean(A[m, 3])), 3),
                                         "size_predicted_over_real_effect": None if name == "no shift" else round(float(np.nanmedian(A[m, 4])), 3)}
    print("A", json.dumps(resA, indent=1), flush=True)
    # ---------------- B: do the value's carry edits change the real outcome; does Q rank shifts
    ks = rng.permutation(np.flatnonzero((D["phase"] == "carry") & live))[:150]; jobs, Q = [], []
    for i in ks:
        _, q0, q1, dv = F.edit(D["z"][i], D["g"][i], D["chunk"][i])
        cands = np.vstack([np.zeros(3), dv, rng.uniform(-0.05, 0.05, (4, 3))]).astype(np.float32)
        with t.no_grad():
            q = F.q(T(D["z"][i][None]).repeat(6, 1, 1, 1), T(D["g"][i][None]).repeat(6, 1), T(D["chunk"][i][None]).repeat(6, 1, 1), T(cands)).cpu().numpy()
        jobs.append((int(D["ep"][i]), P.CONFIGS[D["config"][i]], int(D["i"][i]), cands)); Q.append(q)
    del F, lat; torch.cuda.empty_cache()
    res = dict(W.pool_map(rest_job, jobs, 30, 50, "rest")); R = np.array([res[(j[0], j[1], j[2])] for j in jobs]); Q = np.array(Q)   # R (states, 6, 2)
    cfg = np.array([j[1] for j in jobs]); edited = np.array([np.abs(j[3][1]).max() > 0 for j in jobs]); mm = np.array([np.abs(j[3][1]).max() * 1000 for j in jobs])
    sp = [spearmanr(Q[n], -R[n, :, 0]).correlation for n in range(len(jobs)) if R[n, :, 0].std() > 0 and Q[n].std() > 0]
    resB = {"carry_decisions": len(jobs), "value_filter_edits_them": int(edited.sum()), "median_edit_mm_when_edited": round(float(np.median(mm[edited])), 1) if edited.any() else None,
            "edited_decisions": {"fail_share_policy_chunk": round(float(R[edited, 0, 0].mean()), 4), "fail_share_value_edit": round(float(R[edited, 1, 0].mean()), 4),
                                 "fail_share_random_5cm_shift": round(float(R[edited, 2:, 0].mean()), 4),
                                 "success_policy_chunk": round(float(R[edited, 0, 1].mean()), 4), "success_value_edit": round(float(R[edited, 1, 1].mean()), 4),
                                 "success_random_5cm_shift": round(float(R[edited, 2:, 1].mean()), 4)},
            "edited_per_layout (n, fail policy, fail value edit)": {c: (int((edited & (cfg == c)).sum()), round(float(R[edited & (cfg == c), 0, 0].mean()), 3), round(float(R[edited & (cfg == c), 1, 0].mean()), 3)) for c in P.CONFIGS if (edited & (cfg == c)).any()},
            "not_edited_decisions_fail_share_policy_chunk": round(float(R[~edited, 0, 0].mean()), 4) if (~edited).any() else None,
            "Q_of_policy_chunk_vs_real_fail_share (AUROC of -Q for fail share >= 0.25)": W.auroc(R[:, 0, 0] >= 0.25, -Q[:, 0]),
            "within_decision_spearman_Q_vs_minus_fail_share (6 shifts)": {"decisions_with_variation": len(sp), "mean": round(float(np.mean(sp)), 3), "share_positive": round(float(np.mean(np.array(sp) > 0)), 3)},
            "best_of_6_by_Q_vs_best_real": {"fail_share_of_Q_best": round(float(R[np.arange(len(jobs)), Q.argmax(1), 0].mean()), 4), "fail_share_of_real_best": round(float(R[:, :, 0].min(1).mean()), 4), "fail_share_policy": round(float(R[:, 0, 0].mean()), 4)}}
    print("B", json.dumps(resB, indent=1), flush=True); (OUT / "result.json").write_text(json.dumps({"A": resA, "B": resB}, indent=1))
