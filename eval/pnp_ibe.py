"""Imagine before editing (user 2026-11-16; roadmap step 4, privileged state). The frozen best filter (simulator-trained critic, check
Q(s, a_policy) > 0.9 V(s), Adam edit, skip-when-lost) with ONE added step: when the check flags the policy's move, 8 rough copies are imagined
in the real simulator before any edit. Each copy starts from the exact current state, runs the flagged move (the policy's next 2 commands),
then the ACTUAL task policy keeps going for 1 s (the rest of its chunk, then its own re-plans) with fresh execution noise and a fresh perception
draw for the policy (the re-plan error model), then holds still 1 s. A copy "goes wrong" if a scored failure (definition v2: a neighbour
topples or leaves the table, the picked object leaves the table or ends tipped >= 45 deg) is present at the end and was not at the start.
0 of 8 wrong -> the policy's move passes unedited; >= 1 -> the usual Adam edit. No filtering inside the imagination; nothing is learned about the policy.
usage: PNP_VARY=1 JF_LABEL=a JF_GAMMA_END=0.99 JF_MAX_STEP=0.02 JF_NOCLIP=1 JF_SIMCRIT=1 JF_SKIP_LOST=1 python3 eval/pnp_ibe.py run|compare ..."""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_sjf2 as V2  # noqa: E402

J = V2.J; P, W, SD = J.P, J.W, J.SD
COPIES, POLICY_CMDS, HOLD_CMDS = 8, 10, 10
EARLY_STOP = "JF_IBE_EARLY" in os.environ
GRIP_CHOICE = "JF_IBE_GRIP" in os.environ              # discrete gripper choice (user 2026-11-16): when an edit is needed and the policy changes the gripper in these
                                                        # 2 commands, also try "keep the gripper as it is now"; imagination (all 8 copies) picks the one with fewer copies wrong              # off by default: then identical to the registered run
V2.TAG = V2.TAG + "_ibe" + ("g" if "JF_IBE_GRIP" in os.environ else ""); J.TAG = V2.TAG; J.RES = J.BASE / V2.TAG; J.RES.mkdir(parents=True, exist_ok=True); J.W.RES = J.RES


def scored_failure(sim):
    """failure definition v2 per kind: neighbour toppled / neighbour off table / object off table (pnp_task.failure) + picked object tipped"""
    _, kinds = P.failure(sim); kinds = dict(kinds); kinds["object_tipped"] = bool(P.tilts(sim)[0] >= P.TOPPLE_DEG)
    return kinds


class FilterIBE(V2.Filter2):
    def _scratch(self, config):
        sims = self.__dict__.setdefault("_ibe_sims", {})
        if config not in sims:
            s = P.PnpSim(config); s.renderer.close(); s.segment_renderer.close(); sims[config] = s
        return sims[config]

    def imagine(self, a, early=None):
        """-> number of the 8 copies that go wrong (see module doc); early=False forces all 8 (needed to compare two candidates)"""
        import uncertainty_monitor_dev as um
        sim0, ex0, chunk, j, key = self.cur_sim, self.cur_ex, self.cur_chunk, self.cur_j, self.cur_key
        snips = self.__dict__.setdefault("_snips", np.load(um.BENCH)["snippets"]); snap = P.snapshot(sim0); sim = self._scratch(sim0.config)
        P.restore(sim, snap); start = scored_failure(sim); wrong = 0
        for k in range(COPIES):
            rng = np.random.default_rng(list(key) + [k]); P.restore(sim, snap)
            ex = ex0.clone(ex0.state(), np.random.default_rng(rng.integers(2 ** 31)))       # the policy with a fresh perception draw
            cmds = [np.asarray(a, np.float32)[0], np.asarray(a, np.float32)[1]] + [chunk[i] for i in range(j + 2, 8)]
            nz = snips[rng.integers(len(snips))] * W.NOISE; sent = 0
            for c in cmds[:2 + POLICY_CMDS]:
                u = np.array(c, np.float32).copy(); u[:3] -= nz[sent % 8]; sim.execute(u); sent += 1
            while sent < 2 + POLICY_CMDS and ex.phase != "done":
                nxt = ex.plan(sim)[:8]; nz = snips[rng.integers(len(snips))] * W.NOISE
                for i in range(8):
                    if sent >= 2 + POLICY_CMDS:
                        break
                    u = nxt[i].copy(); u[:3] -= nz[i]; sim.execute(u); sent += 1
            for _ in range(HOLD_CMDS):
                sim.execute(P.hold_action(sim))
            end = scored_failure(sim); wrong += int(any(end[q] and not start[q] for q in end))
            if (EARLY_STOP if early is None else early) and wrong:                     # JF_IBE_EARLY (user 2026-11-16): the decision only needs 0 vs >= 1 wrong; each copy has its own seed, so decisions are unchanged
                break
        return wrong

    def _edit(self, x, config, a):
        t = self.t; X = t.as_tensor(np.asarray(x, np.float32)[None], device=self.dev); cfg = t.full((J.NOISE_N,), int(config), device=self.dev)
        with t.no_grad():
            vnow = float(self.V(X, cfg[:1])); xs = J.perceive(X.repeat(J.NOISE_N, 1), self.rng)
        thr = (1 - J.GAMMA_CBF) * vnow; A0 = t.as_tensor(np.asarray(a, np.float32), device=self.dev)
        if V2.SKIP_LOST and vnow < 0:
            return a, {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": float("nan"), "edited": False, "edit_mm": 0.0, "lost": True}

        def qmin(Ax, soft=False):
            q = self.V.q(xs, cfg, V2.d_policy(xs, Ax[None].expand(J.NOISE_N, -1, -1)))
            return -0.05 * (t.logsumexp(-q / 0.05, 0) - np.log(J.NOISE_N)) if soft else q.min()
        with t.no_grad():
            v0 = float(qmin(A0))
        info = {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": round(v0, 4)}
        if v0 > thr:
            return a, dict(info, edited=False, edit_mm=0.0)
        t0 = time.time(); wrong = self.imagine(a); info.update(ibe_wrong=wrong, ibe_ms=round(1000 * (time.time() - t0)))    # NEW: imagine before editing
        if wrong == 0:
            return a, dict(info, edited=False, edit_mm=0.0, cleared=True)
        def adam(A0, a):
            with t.no_grad():
                q0 = float(qmin(A0))
            n = len(a); xv = t.zeros(n, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([xv], lr=1e-3); best = (q0, np.zeros((n, 3), np.float32))
            for _ in range(10):                                      # the frozen best's Adam edit, unchanged
                Ax = t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)
                with t.no_grad():
                    vm = float(qmin(Ax))
                if vm > best[0]:
                    best = (vm, xv.detach().cpu().numpy().copy())
                if vm > thr:
                    break
                loss = -qmin(Ax, soft=True); opt.zero_grad(); loss.backward(); opt.step()
            out = np.asarray(a, np.float32).copy(); out[:, :3] += best[1]
            return out, best, q0
        out, best, _ = adam(A0, a)
        changed = best[0] > v0
        res = dict(info, edited=bool(changed), v1=round(best[0], 4) if changed else None, passed=bool(best[0] > thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2) if changed else 0.0)
        if GRIP_CHOICE:
            cur = float(x[-1]); a_np = np.asarray(a, np.float32)
            if np.any(np.sign(a_np[:, 3]) != np.sign(cur)):          # the policy opens or closes within these 2 commands
                a_keep = a_np.copy(); a_keep[:, 3] = cur; out_k, best_k, _ = adam(t.as_tensor(a_keep, device=self.dev), a_keep)
                cand_p = out if changed else a_np
                w_p, w_k = self.imagine(cand_p, early=False), self.imagine(out_k, early=False)
                res.update(grip_wrong_policy=w_p, grip_wrong_keep=w_k)
                if w_k < w_p:                                          # waiting is safer: keep the gripper as it is now
                    return out_k, dict(res, edited=True, grip="keep", edit_mm=round(float(np.linalg.norm(best_k[1], axis=1).max()) * 1000, 2))
                res["grip"] = "policy"
        if not changed:
            return a, res
        return out, res


J.Filter = FilterIBE


def episode(config, seed, M=None, settle=20):
    """V2.episode (option a: the next 2 commands checked every 0.2 s) + the hooks the imagination needs (simulator, policy, chunk, position)"""
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    if M is not None:
        M.F.rng = np.random.default_rng([J.SEED, P.CONFIGS.index(config), int(seed)]); M.F.cur_sim = sim; M.F.cur_ex = ex
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if M is not None and j % 2 == 0:
                M.F.cur_chunk, M.F.cur_j, M.F.cur_key = chunk.copy(), j, (20261116, P.CONFIGS.index(config), int(seed), c, j)
                a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), chunk[j:j + 2]); row["checks"].append(info)
                if info["edited"]:
                    chunk[j:j + 2] = a2.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a)
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(P.hold_action(sim))
    return {"ep": int(seed), "config": config, **P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"IBE:{V2.TAG}", "log": log}


J.episode = episode; J.C1.episode = episode; J.C1.Monitor = J.Monitor

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: J.C1.compare(*a)}[sys.argv[1]]()
