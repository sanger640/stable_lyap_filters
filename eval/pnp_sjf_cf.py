"""Why the filter's edits help (user 2026-11-15, items 1 and 3), for the current best state filter (option a) on the 300 varied-scene
episodes (seeds 130000+, same as the closed-loop test).
  record  : re-run the filter episodes (GPU, 6 workers); at every edit save the simulator snapshot, the expert, the chunk as sent so far,
            the policy's 2 commands and the filter's 2 commands, the critic's Q before / after, the state. Check: outcomes = the logged run.
  cf      : per edit, 16 noisy copies of each branch (policy's 2 commands vs the filter's), paired (same draws in both branches); copy
            draws = fresh execution-noise snippets + a fresh perception draw for the expert. Two tests:
              now  : the 2 commands, then hold 30 commands (3 s) -> registered side-effect failure (pnp_task.failure)
              rest : the 2 commands, the rest of the policy's chunk, then the policy alone to the end (no more filtering) + 20-command settle
                     -> episode failure (pnp_task.outcome)
  dirs    : each edit in a frame fixed to the nearest neighbour (horizontal centre distance to the held object): away (neighbour -> object,
            horizontal), up, along (the other horizontal axis); plus the step-length change (speed). Per phase and layout.
usage: PNP_VARY=1 JF_LABEL=a python3 eval/pnp_sjf_cf.py record|cf|dirs"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_sjf2 as V2  # noqa: E402

J = V2.J; P, W, SD = J.P, J.W, J.SD
OUT = J.BASE / V2.TAG / "cf"; COPIES, HOLD, SETTLE = 16, 30, 20; SEED0, N = 130000, 60


def episode(config, seed, M):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)]); edits = []
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE; pol = chunk.copy(); any_edit = False
        for j in range(8):
            if j % 2 == 0:
                x = SD.state(sim); a2, info = M.F.step(x, P.CONFIGS.index(config), chunk[j:j + 2])
                if info["edited"]:
                    if not P.failure(sim)[0]:
                        edits.append({"config": config, "ep": int(seed), "chunk": c, "j": j, "phase": ex.phase, "snap": P.snapshot(sim), "ex": pickle.dumps(ex),
                                      "sent": chunk.copy(), "orig": chunk[j:j + 2].copy(), "new": a2.astype(chunk.dtype), "policy_chunk": pol, "x": x,
                                      "q_orig": info["v0"], "q_new": info["v1"], "thr": info["thr"], "edit_mm": info["edit_mm"]})
                    chunk[j:j + 2] = a2.astype(chunk.dtype); any_edit = True
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if any_edit:
            ex.executed(chunk)
        if ex.phase == "done":
            break
    for _ in range(SETTLE):
        sim.execute(P.hold_action(sim))
    return {"config": config, "ep": int(seed), **P.outcome(sim)}, edits


def rec_worker(jobs):
    g = globals()
    if "_M" not in g:
        g["_M"] = J.Monitor()
    return [episode(c, s, g["_M"]) for c, s in jobs]


def record():
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); jobs = [(c, s) for s in range(SEED0, SEED0 + N) for c in P.CONFIGS]; shards = [jobs[i:i + 5] for i in range(0, len(jobs), 5)]
    rows, edits = [], []
    with mp.get_context("spawn").Pool(6) as pool:
        for res in pool.imap_unordered(rec_worker, shards):
            for r, e in res:
                rows.append(r); edits += e
    logged = {(r["config"], r["ep"]): r for r in map(json.loads, (J.C1.ROLL / f"vary_{V2.TAG}_smoke.jsonl").read_text().splitlines())}
    same = sum(r["fail"] == logged[(r["config"], r["ep"])]["fail"] and r["success"] == logged[(r["config"], r["ep"])]["success"] for r in rows)
    pickle.dump(edits, open(OUT / "edits.pkl", "wb")); json.dump({"episodes": len(rows), "same_outcome_as_logged": same, "edits": len(edits), "rows": rows}, open(OUT / "record.json", "w"))
    print("episodes", len(rows), "same outcome as logged", same, "edits", len(edits), flush=True)


def branch(e, cmds2, k, mode):
    """one noisy copy k of one branch; same draws for both branches of an edit"""
    import uncertainty_monitor_dev as um
    g = globals(); sn = g.setdefault("_SN", np.load(um.BENCH)["snippets"])
    sim = W.cpu_sim(e["config"]); P.restore(sim, e["snap"]); ex0 = pickle.loads(e["ex"])
    rng = np.random.default_rng([20261115, P.CONFIGS.index(e["config"]), e["ep"], e["chunk"], e["j"], k])
    nz = sn[rng.integers(len(sn))] * W.NOISE; j = e["j"]
    sent = e["sent"].copy(); sent[j:j + 2] = cmds2; sent[j + 2:] = e["policy_chunk"][j + 2:]
    if mode == "now":
        for i in range(2):
            a = sent[j + i].copy(); a[:3] -= nz[j + i]; sim.execute(a)
        for _ in range(HOLD):
            sim.execute(P.hold_action(sim))
        return bool(P.failure(sim)[0])
    ex = ex0.clone(ex0.state(), np.random.default_rng(rng.integers(2 ** 31)))
    for i in range(j, 8):
        a = sent[i].copy(); a[:3] -= nz[i]; sim.execute(a)
    ex.executed(sent)
    if ex.phase != "done":
        for c in range(e["chunk"] + 1, P.MAX_CHUNKS):
            chunk = ex.plan(sim)[:8]; nz = sn[rng.integers(len(sn))] * W.NOISE
            for i in range(8):
                a = chunk[i].copy(); a[:3] -= nz[i]; sim.execute(a)
            if ex.phase == "done":
                break
    for _ in range(SETTLE):
        sim.execute(P.hold_action(sim))
    return bool(P.outcome(sim)["fail"])


def cf_job(args):
    i, e = args
    return i, {m: [[branch(e, e[b], k, m) for k in range(COPIES)] for b in ("orig", "new")] for m in ("now", "rest")}


def cf():
    import multiprocessing as mp
    edits = pickle.load(open(OUT / "edits.pkl", "rb")); t0 = time.time(); res = [None] * len(edits)
    with mp.get_context("spawn").Pool(30) as pool:
        for i, r in pool.imap_unordered(cf_job, list(enumerate(edits)), chunksize=4):
            res[i] = r
    rec = {(r["config"], r["ep"]): r for r in json.load(open(OUT / "record.json"))["rows"]}
    pol = {(r["config"], r["ep"]): r for r in map(json.loads, (J.C1.ROLL / "vary_smoke_policy.jsonl").read_text().splitlines())}
    rows = []
    for e, r in zip(edits, res):
        k = (e["config"], e["ep"]); kind = "prevented" if pol[k]["fail"] and not rec[k]["fail"] else "caused" if rec[k]["fail"] and not pol[k]["fail"] else "both_fail" if rec[k]["fail"] else "both_fine"
        rows.append({"config": e["config"], "ep": e["ep"], "chunk": e["chunk"], "j": e["j"], "phase": e["phase"], "episode": kind, "edit_mm": e["edit_mm"], "q_orig": e["q_orig"], "q_new": e["q_new"], "thr": e["thr"],
                     **{f"{m}_{b}": int(np.sum(r[m][n])) for m in ("now", "rest") for n, b in enumerate(("orig", "new"))}})
    json.dump(rows, open(OUT / "cf_rows.json", "w"))
    summ = summary(rows); summ["wall_s"] = round(time.time() - t0); json.dump(summ, open(OUT / "cf_summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))


def summary(rows):
    def blk(rs):
        if not rs:
            return None
        o = {"edits": len(rs)}
        for m in ("now", "rest"):
            a, b = np.array([r[f"{m}_orig"] for r in rs]), np.array([r[f"{m}_new"] for r in rs])
            o[m] = {"mean_failing_copies_policy_of16": round(float(a.mean()), 2), "mean_failing_copies_filter_of16": round(float(b.mean()), 2),
                    "edits_with_risk_policy_ge2": int((a >= 2).sum()), "edits_with_risk_filter_ge2": int((b >= 2).sum()),
                    "edit_lowers_risk": int((b < a).sum()), "edit_raises_risk": int((b > a).sum()), "no_change": int((b == a).sum()),
                    "no_change_both_zero": int(((a == 0) & (b == 0)).sum())}
        return o
    return {"all": blk(rows), "by_episode": {k: blk([r for r in rows if r["episode"] == k]) for k in ("prevented", "caused", "both_fine", "both_fail")},
            "by_phase": {p: blk([r for r in rows if r["phase"] == p]) for p in P.PHASES if any(r["phase"] == p for r in rows)},
            "by_layout": {c: blk([r for r in rows if r["config"] == c]) for c in P.CONFIGS}}


def dirs():
    edits = pickle.load(open(OUT / "edits.pkl", "rb")); NO = J.NO; rows = []
    for e in edits:
        st = SD.static(e["config"]); x = e["x"]; obj = x[0:3]; hand = x[NO * 13:NO * 13 + 3]
        nb = [k for k in range(1, NO) if st[k, 5] > 0]; k = min(nb, key=lambda k: np.linalg.norm(x[k * 13:k * 13 + 2] - obj[:2]))
        away = obj[:2] - x[k * 13:k * 13 + 2]; dist = float(np.linalg.norm(away)); away = np.r_[away / max(dist, 1e-9), 0]; up = np.r_[0, 0, 1.0]; along = np.cross(up, away)
        d = (e["new"][:, :3] - e["orig"][:, :3]).mean(0)
        so = np.linalg.norm(np.diff(np.vstack([hand, e["orig"][:, :3]]), axis=0), axis=1).sum(); sn = np.linalg.norm(np.diff(np.vstack([hand, e["new"][:, :3]]), axis=0), axis=1).sum()
        rows.append({"config": e["config"], "phase": e["phase"], "away_mm": 1000 * float(d @ away), "up_mm": 1000 * float(d @ up), "along_mm": 1000 * abs(float(d @ along)),
                     "path_orig_mm": 1000 * float(so), "path_new_mm": 1000 * float(sn), "nb_dist_mm": 1000 * dist})
    def blk(rs):
        if not rs:
            return None
        f = lambda key: [round(float(np.percentile([r[key] for r in rs], q)), 1) for q in (25, 50, 75)]
        def md(r):
            v = {"away": r["away_mm"], "up": r["up_mm"], "along": r["along_mm"]}; k = max(v, key=lambda q: abs(v[q]))
            return k if k == "along" else k + ("+" if v[k] > 0 else "-")
        main = [md(r) for r in rs]
        return {"edits": len(rs), "away_mm_q25_50_75": f("away_mm"), "up_mm_q25_50_75": f("up_mm"), "along_abs_mm_q25_50_75": f("along_mm"),
                "path_orig_mm_median": round(float(np.median([r["path_orig_mm"] for r in rs])), 1), "path_new_mm_median": round(float(np.median([r["path_new_mm"] for r in rs])), 1),
                "slower_share": round(float(np.mean([r["path_new_mm"] < r["path_orig_mm"] for r in rs])), 3),
                "main_direction_share": {m: round(main.count(m) / len(rs), 3) for m in sorted(set(main))}}
    cfr = json.load(open(OUT / "cf_rows.json")) if (OUT / "cf_rows.json").exists() else None
    out = {"all": blk(rows), "by_phase": {p: blk([r for r in rows if r["phase"] == p]) for p in P.PHASES if any(r["phase"] == p for r in rows)},
           "by_layout": {c: blk([r for r in rows if r["config"] == c]) for c in P.CONFIGS}}
    if cfr:
        for r, c in zip(rows, cfr):
            r["helps"] = bool(c["rest_new"] < c["rest_orig"])
        out["edits_that_lower_rest_risk"] = blk([r for r in rows if r["helps"]]); out["other_edits"] = blk([r for r in rows if not r["helps"]])
    json.dump(rows, open(OUT / "dir_rows.json", "w"), default=float); json.dump(out, open(OUT / "dir_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))


def pol_episode(args):
    """policy alone (seeds as the closed-loop test): every 0.2 s decision as a record shaped like an edit record (orig = new = the policy's 2 commands)"""
    import uncertainty_monitor_dev as um
    config, seed = args; sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); out = []
    for c in range(P.MAX_CHUNKS):
        chunk = ex.plan(sim)[:8].copy(); nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if j % 2 == 0 and not P.failure(sim)[0]:
                out.append({"config": config, "ep": int(seed), "chunk": c, "j": j, "phase": ex.phase, "snap": P.snapshot(sim), "ex": pickle.dumps(ex), "sent": chunk.copy(),
                            "orig": chunk[j:j + 2].copy(), "new": chunk[j:j + 2].copy(), "policy_chunk": chunk.copy(), "x": SD.state(sim), "q_orig": 0.0, "q_new": 0.0, "thr": 0.0, "edit_mm": 0.0})
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if ex.phase == "done":
            break
    return out


def pol_cf_job(args):
    i, e = args
    return i, {m: [CF_branch(e, e["orig"], k, m) for k in range(COPIES)] for m in ("now", "rest")}


CF_branch = branch


def states(per_phase=120):
    """(user 2026-11-16) an offline set covering EVERY phase: decisions of the policy alone, stratified by phase (<= per_phase each, fixed seed),
    each with the real outcome of the policy's own move (16 paired copies, now / rest as cf)"""
    import multiprocessing as mp
    jobs = [(c, s) for s in range(SEED0, SEED0 + N) for c in P.CONFIGS]; allr = []
    with mp.get_context("spawn").Pool(30) as pool:
        for r in pool.imap_unordered(pol_episode, jobs, chunksize=2):
            allr += r
    rng = np.random.default_rng(20261116); pick = []
    for ph in P.PHASES:
        idx = [i for i, r in enumerate(allr) if r["phase"] == ph]
        pick += list(rng.choice(idx, min(per_phase, len(idx)), replace=False)) if idx else []
    E = [allr[i] for i in sorted(pick)]; res = [None] * len(E)
    with mp.get_context("spawn").Pool(30) as pool:
        for i, r in pool.imap_unordered(pol_cf_job, list(enumerate(E)), chunksize=4):
            res[i] = r
    rows = [{"config": e["config"], "ep": e["ep"], "chunk": e["chunk"], "j": e["j"], "phase": e["phase"], "now_orig": int(np.sum(r["now"])), "rest_orig": int(np.sum(r["rest"]))} for e, r in zip(E, res)]
    J.BASE.joinpath("policy_states").mkdir(exist_ok=True); pickle.dump(E, open(J.BASE / "policy_states" / "states.pkl", "wb")); json.dump(rows, open(J.BASE / "policy_states" / "rows.json", "w"))
    import collections
    print("states", len(E), "of", len(allr), dict(collections.Counter(r["phase"] for r in rows)),
          {ph: round(float(np.mean([r["now_orig"] >= 2 for r in rows if r["phase"] == ph])), 3) for ph in P.PHASES if any(r["phase"] == ph for r in rows)}, flush=True)


if __name__ == "__main__":
    {"record": record, "cf": cf, "dirs": dirs, "states": states}[sys.argv[1]]()
