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
if "JF_FAST" in os.environ:                             # exact simulator speedups (user 2026-11-17, tier 1): see fastsim.py
    import fastsim
    fastsim.patch()
COPIES, POLICY_CMDS, HOLD_CMDS = 8, 10, 10
EARLY_STOP = "JF_IBE_EARLY" in os.environ
IBE_TR = "JF_IBE_TR" in os.environ                    # trust region guided by imagination (user 2026-11-17): replaces the Adam edit on flagged moves where copies go wrong
ADAM_SCALE = "JF_ADAM_SCALE" in os.environ              # the edit's scale from the policy's own pace (user 2026-11-17): Adam budget = median moving step of the
                                                        # policy's last 10 commands (1 s; holds < 0.5 mm left out; start: the play-data median), step = budget / 10
TR_CL = "JF_TR_CL" in os.environ                       # trust region judged with the filter still acting inside imagination (user 2026-11-17)
TR_INNER_D = "JF_TR_INNER_D" in os.environ            # option a (user 2026-11-17): the nudges inside imagination use the trust region's current radius D
                                                        # as their budget (Adam lr = D / 10, 10 steps) instead of 1 mm, so no hand-set scale remains
TR_SMALL = "JF_TR_SMALL" in os.environ                # 2b (user 2026-11-17): if no try lowered the count, use the smallest try that did not raise it (else no edit)
TR_2DIR = "JF_TR_2DIR" in os.environ                  # 2a (user 2026-11-17): each try also tests Adam's path (each axis rescaled) with the same radius; imagination picks
CONSIST = "JF_IBE_CONSIST" in os.environ               # consistent imagination (user 2026-11-17): the first check and the gripper's "keep" option are imagined with the
                                                        # filter on (closed loop, as the trust region judges); the first check's count is the trust region's k0
TR_PLATEAU = "JF_TR_PLATEAU" in os.environ             # expand on a plateau instead of shrinking (user 2026-11-17)
TR_REACH = 0.17                                         # radius cap: the Franka's Cartesian limit 1.7 m/s x 0.1 s per command (only reached after 4-5 doublings)
GRIP_CHOICE = "JF_IBE_GRIP" in os.environ              # discrete gripper choice (user 2026-11-16): when an edit is needed and the policy changes the gripper in these
                                                        # 2 commands, also try "keep the gripper as it is now"; imagination (all 8 copies) picks the one with fewer copies wrong              # off by default: then identical to the registered run
V2.TAG = V2.TAG + "_ibe" + ("g" if "JF_IBE_GRIP" in os.environ else "") + ("t" if "JF_IBE_TR" in os.environ else "") + ("p" if "JF_TR_PLATEAU" in os.environ else "") + ("s" if "JF_ADAM_SCALE" in os.environ else "") + ("c" if "JF_TR_CL" in os.environ else "") + ("d" if "JF_TR_INNER_D" in os.environ else "") + ("m" if "JF_TR_SMALL" in os.environ else "") + ("2" if "JF_TR_2DIR" in os.environ else "") + ("x" if "JF_IBE_CONSIST" in os.environ else ""); J.TAG = V2.TAG; J.RES = J.BASE / V2.TAG; J.RES.mkdir(parents=True, exist_ok=True); J.W.RES = J.RES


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

    def _nudge_batch(self, X, ci, A):
        """the deployed check + Adam nudge for several imagined copies at once: X (n, 56) states, A (n, 2, 4) the policy's next 2 commands
        -> edited commands (n, 2, 4); per copy min over 8 perceived states, bar 0.9 V, no edit if V < 0 (skip-when-lost), 10 x 1 mm Adam on positions"""
        t = self.t; n = len(X); NN = J.NOISE_N
        Xt = t.as_tensor(np.asarray(X, np.float32), device=self.dev); cfg = t.full((n * NN,), ci, device=self.dev)
        with t.no_grad():
            v = self.V(Xt, cfg[:n]); xs = J.perceive(Xt.repeat_interleave(NN, 0), self.rng)
        bar = (1 - J.GAMMA_CBF) * v; A0 = t.as_tensor(np.asarray(A, np.float32), device=self.dev)

        def qall_eager(xs, cfg, A0, xv):
            Ax = t.cat([A0[..., :3] + xv, A0[..., 3:]], -1)
            q = self.V.q(xs, cfg, V2.d_policy(xs, Ax.repeat_interleave(NN, 0))).view(n, NN)
            return q.min(1).values, -0.05 * (t.logsumexp(-q / 0.05, 1) - np.log(NN))
        G = self.__dict__.setdefault("_qgraphs", {})
        if "JF_FAST" in os.environ and (n, NN) not in G:   # exact speedup (tier 1): the same forward / backward replayed as one recorded GPU call
            sample = (xs.clone(), cfg.clone(), A0.clone(), t.zeros(n, A0.shape[1], 3, device=self.dev, requires_grad=True))
            G[(n, NN)] = t.cuda.make_graphed_callables(qall_eager, sample)
        qf = G.get((n, NN), qall_eager) if "JF_FAST" in os.environ else qall_eager

        def qall(xv):
            return qf(xs, cfg, A0, xv)
        xv = t.zeros(n, A0.shape[1], 3, device=self.dev, requires_grad=True)
        with t.no_grad():
            h0, _ = qall(xv)
        live = (h0 <= bar) & (v >= 0); best_v, best_x = h0.clone(), t.zeros_like(xv)
        if bool(live.any()):
            opt = t.optim.Adam([xv], lr=(self._inner_D / 10) if TR_INNER_D else 1e-3)
            for _ in range(10):
                hard, soft = qall(xv)
                with t.no_grad():
                    imp = live & (hard > best_v); best_v = t.where(imp, hard, best_v); best_x[imp] = xv.detach()[imp]; live = live & ~(hard > bar)
                if not bool(live.any()):
                    break
                g, = t.autograd.grad(-(soft * live).sum(), xv); xv.grad = g; opt.step()
        out = np.asarray(A, np.float32).copy(); out[..., :3] += best_x.detach().cpu().numpy()
        return out

    def imagine_cl(self, a):
        """closed-loop imagination: 8 copies side by side; the candidate move, then the policy carries on for 10 commands WITH the filter's usual
        check + Adam nudge every 2 commands (no imagination inside), then 10 commands holding still; -> copies (of 8) with a new scored failure"""
        import uncertainty_monitor_dev as um
        sim0, ex0, chunk, j, key = self.cur_sim, self.cur_ex, self.cur_chunk, self.cur_j, self.cur_key
        snips = self.__dict__.setdefault("_snips", np.load(um.BENCH)["snippets"]); snap = P.snapshot(sim0); ci = P.CONFIGS.index(sim0.config)
        pool = self.__dict__.setdefault("_cl_sims", {})
        if sim0.config not in pool:
            ss = []
            for _ in range(COPIES):
                q = P.PnpSim(sim0.config); q.renderer.close(); q.segment_renderer.close(); ss.append(q)
            pool[sim0.config] = ss
        sims = pool[sim0.config]; P.restore(sims[0], snap); start = scored_failure(sims[0])
        rngs, exs, queues = [], [], []
        for k in range(COPIES):
            rng = np.random.default_rng(list(key) + [k]); P.restore(sims[k], snap)
            exs.append(ex0.clone(ex0.state(), np.random.default_rng(rng.integers(2 ** 31)))); rngs.append(rng)
            nz = snips[rng.integers(len(snips))] * W.NOISE
            q = [(np.asarray(a, np.float32)[i].copy(), nz[i % 8]) for i in range(2)] + [(chunk[i].copy(), nz[i % 8]) for i in range(j + 2, 8)]
            queues.append(q)

        def refill(k):
            while len(queues[k]) < 2:
                nxt = exs[k].plan(sims[k])[:8]; nz = snips[rngs[k].integers(len(snips))] * W.NOISE
                queues[k] += [(nxt[i].copy(), nz[i]) for i in range(8)]
        for seg in range(1 + POLICY_CMDS // 2):
            if seg > 0:                                         # the filter acts on each copy's next 2 policy commands
                for k in range(COPIES):
                    refill(k)
                X = np.stack([SD.state(s_) for s_ in sims]); A = np.stack([[queues[k][0][0], queues[k][1][0]] for k in range(COPIES)])
                Ae = self._nudge_batch(X, ci, A)
                for k in range(COPIES):
                    queues[k][0] = (Ae[k, 0], queues[k][0][1]); queues[k][1] = (Ae[k, 1], queues[k][1][1])
            for k in range(COPIES):
                for _ in range(2):
                    c, nzc = queues[k].pop(0); u = np.array(c, np.float32).copy(); u[:3] -= nzc; sims[k].execute(u)
        wrong = 0
        for k in range(COPIES):
            for _ in range(HOLD_CMDS):
                sims[k].execute(P.hold_action(sims[k]))
            end = scored_failure(sims[k]); wrong += int(any(end[q] and not start[q] for q in end))
        return wrong

    def _tr_imagine(self, a, A0, qmin, v0, thr, k0=None):
        """trust region guided by imagination: k = copies (of 8) that go wrong; step = the critic's jump toward the bar cut to radius D per command
        (D0 = median moving per-command step in the play data); actual = (k - k')/k, predicted = (Q' - Q)/(bar - Q), rho = actual / predicted;
        accept if k' < k; D x2 if rho > 0.75, /4 if rho < 0.25; stop at k' = 0 or 5 tries; best = fewest copies wrong"""
        t = self.t; a_np = np.asarray(a, np.float32)
        if not hasattr(self, "_d0"):
            self._d0 = V2._play_step_median()
        cmd = lambda xv: np.concatenate([a_np[:, :3] + xv, a_np[:, 3:]], 1)
        judge = self.imagine_cl if TR_CL else (lambda c: self.imagine(c, early=False))
        self._inner_D = self._d0
        k0 = judge(a_np) if k0 is None else k0
        xv = np.zeros((len(a_np), 3), np.float32); q_a, k_a, D = v0, k0, self._d0; d_best = self._d0
        best = (k0, xv.copy()); rhos, ks, it = [], [], 0; notworse, xv0 = [], xv.copy(); dir_used = []
        for it in range(5):
            if k_a == 0:
                break
            x_ = t.as_tensor(xv, device=self.dev).requires_grad_(True); g, = t.autograd.grad(qmin(t.cat([A0[:, :3] + x_, A0[:, 3:]], 1), soft=True), x_)
            g = g.detach().cpu().numpy(); gn = float((g ** 2).sum())
            if gn < 1e-12:
                break
            dl = (thr + 1e-3 - q_a) / gn * g; m = float(np.linalg.norm(dl, axis=1).max()); dl = dl * min(1.0, D / max(m, 1e-12)); xn = xv + dl
            self._inner_D = D                                   # the imagined future corrections are as large as the step being tested
            d_try = D
            k_n = judge(cmd(xn))
            if TR_2DIR:                                         # second direction: Adam's path from xv (lr = D / 10, 10 steps), cut to the same radius
                xa = t.as_tensor(xv.copy(), device=self.dev).requires_grad_(True); oa = t.optim.Adam([xa], lr=D / 10)
                for _ in range(10):
                    la = -qmin(t.cat([A0[:, :3] + xa, A0[:, 3:]], 1), soft=True); oa.zero_grad(); la.backward(); oa.step()
                da = xa.detach().cpu().numpy() - xv; ma = float(np.linalg.norm(da, axis=1).max()); da = da * min(1.0, D / max(ma, 1e-12)); xa_n = xv + da
                k_a2 = judge(cmd(xa_n)); dir_used.append("raw")
                if k_a2 < k_n:
                    xn, k_n = xa_n, k_a2; dir_used[-1] = "adam"
            with t.no_grad():
                q_n = float(qmin(t.as_tensor(cmd(xn), device=self.dev)))
            ks.append(k_n)
            if k_n <= k0:
                notworse.append((float(np.linalg.norm(xn - xv0, axis=1).max()), xn.copy()))
            actual = (k_a - k_n) / max(k_a, 1); pred = (q_n - q_a) / (thr - q_a) if thr > q_a else 0.0
            rho = actual / pred if pred > 1e-6 else (1.0 if actual > 0 else -1.0); rhos.append(round(rho, 3))
            if k_n < k_a:
                xv, q_a, k_a = xn, q_n, k_n
                if k_a < best[0]:
                    best = (k_a, xv.copy()); d_best = d_try
                D = D * 2 if rho > 0.75 else D / 4 if rho < 0.25 else D
            elif k_n == k_a and TR_PLATEAU:                    # plateau (user 2026-11-17): the step was too small to change the count -> try twice as far
                D = min(D * 2, TR_REACH)
            else:                                              # worse (or plateau without the switch): shrink
                D = D / 4
        small = False
        if TR_SMALL and best[0] == k0 and k0 > 0 and notworse:          # stuck: smallest step that imagination says is not worse
            best = (k0, min(notworse, key=lambda z: z[0])[1]); small = True
        out = cmd(best[1]).astype(np.float32)
        with t.no_grad():
            q_best = float(qmin(t.as_tensor(out, device=self.dev)))
        return out, (q_best, best[1]), best[0], {"tr_k0": k0, "tr_ks": ks, "tr_rhos": rhos, "tr_kbest": best[0], "tr_mm": round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 1), "tr_small": small, "tr_dirs": dir_used, "tr_dbest": round(d_best * 1000, 2)}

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
        t0 = time.time()
        if CONSIST:                                             # the first check imagined as the trust region judges: filter on, nudges at the start radius
            if not hasattr(self, "_d0"):
                self._d0 = V2._play_step_median()
            self._inner_D = self._d0; wrong = self.imagine_cl(a)
        else:
            wrong = self.imagine(a)
        info.update(ibe_wrong=wrong, ibe_ms=round(1000 * (time.time() - t0)))    # NEW: imagine before editing
        if wrong == 0:
            return a, dict(info, edited=False, edit_mm=0.0, cleared=True)
        def adam(A0, a):
            with t.no_grad():
                q0 = float(qmin(A0))
            lr = (self.cur_scale / 10) if ADAM_SCALE else 1e-3
            n = len(a); xv = t.zeros(n, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([xv], lr=lr); best = (q0, np.zeros((n, 3), np.float32))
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
        if IBE_TR:
            out, best, k_best, trinfo = self._tr_imagine(a, A0, qmin, v0, thr, k0=wrong if CONSIST else None); info.update(trinfo)
            changed = k_best < trinfo["tr_k0"] or trinfo.get("tr_small", False)
        else:
            out, best, _ = adam(A0, a)
            changed = best[0] > v0
        res = dict(info, edited=bool(changed), v1=round(best[0], 4) if changed else None, passed=bool(best[0] > thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2) if changed else 0.0)
        if GRIP_CHOICE:
            cur = float(x[-1]); a_np = np.asarray(a, np.float32)
            if np.any(np.sign(a_np[:, 3]) != np.sign(cur)):          # the policy opens or closes within these 2 commands
                a_keep = a_np.copy(); a_keep[:, 3] = cur
                if IBE_TR:                                     # the same position edit, gripper kept as it is
                    out_k = (out if changed else a_np).copy(); out_k[:, 3] = cur; best_k = (None, out_k[:, :3] - a_np[:, :3])
                else:
                    out_k, best_k, _ = adam(t.as_tensor(a_keep, device=self.dev), a_keep)
                cand_p = out if changed else a_np
                w_p = (k_best if changed else trinfo["tr_k0"]) if IBE_TR else self.imagine(cand_p, early=False)
                if CONSIST and IBE_TR:                         # "keep" judged as the trust region judged its best point: filter on, the same inner radius
                    self._inner_D = trinfo["tr_dbest"] / 1000; w_k = self.imagine_cl(out_k)
                else:
                    w_k = self.imagine(out_k, early=False)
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
        hist = [np.asarray(sim.target, np.float32)]; M.F.cur_scale = V2._play_step_median()
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if M is not None and j % 2 == 0:
                if ADAM_SCALE:
                    h = np.array(hist[-11:]); st = np.linalg.norm(np.diff(h, axis=0), axis=1) if len(h) > 1 else np.zeros(0); mv = st[st > 5e-4]
                    if len(mv):
                        M.F.cur_scale = float(np.median(mv))
                M.F.cur_chunk, M.F.cur_j, M.F.cur_key = chunk.copy(), j, (20261116, P.CONFIGS.index(config), int(seed), c, j)
                a2, info = M.F.step(SD.state(sim), P.CONFIGS.index(config), chunk[j:j + 2]); info = dict(info, scale_mm=round(M.F.cur_scale * 1000, 2)) if ADAM_SCALE else info; row["checks"].append(info)
                if info["edited"]:
                    chunk[j:j + 2] = a2.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
            if M is not None:
                hist.append(plan[j][:3].astype(np.float32))      # the policy's own command (before any edit)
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
