"""Smooth edits (user 2026-11-22: "why are the filter edits so jerky?"). Wraps pnp_ibe at runtime (pnp_ibe itself is not edited: running jobs
import it) and adds:
  measurement  every episode gets "smooth": from the commanded hand target per 0.1 s command (after edits, before execution noise) and the
               hand site after each command: max command jump (mm), peak hand speed (m/s), peak hand acceleration (m/s^2), RMS jerk (m/s^3)
  JF_SMOOTH_A  smallest good-enough edit: among the trust region's tries, the smallest edit whose imagined copies-wrong is <= max(best, 1)
               (default selection: fewest copies wrong, which grows edits to 7-14 cm in clutter)
  JF_SMOOTH_B  persistent edit: after an edit the last edited command's offset is carried through the rest of the 0.8 s chunk, fading
               linearly to zero at its end, instead of snapping back to the policy's plan after 0.2 s (the carried commands are still checked)
With neither flag this reproduces pnp_ibe exactly (same draws), plus the measurement.
usage: <the usual pnp_ibe env> python eval/pnp_smooth.py run <tag> <seed0> <n> [procs]"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_ibe as I  # noqa: E402

SMOOTH_A = "JF_SMOOTH_A" in os.environ
SMOOTH_B = "JF_SMOOTH_B" in os.environ
SMOOTH_TOL = int(os.environ.get("JF_SMOOTH_TOL", 1))
DT = 0.1


def smoothness(cmds, sites):
    """cmds (n+1, 3) commanded targets incl. the start target, sites (n+1, 3) hand positions incl. the start"""
    jump = np.linalg.norm(np.diff(cmds, axis=0), axis=1); v = np.diff(sites, axis=0) / DT; a = np.diff(v, axis=0) / DT; jk = np.diff(a, axis=0) / DT
    nv = np.linalg.norm(v, axis=1)
    return {"max_cmd_jump_mm": round(float(jump.max()) * 1000, 2) if len(jump) else 0.0, "peak_speed": round(float(nv.max()), 4) if len(nv) else 0.0,
            "peak_acc": round(float(np.linalg.norm(a, axis=1).max()), 3) if len(a) else 0.0,
            "rms_jerk": round(float(np.sqrt((np.linalg.norm(jk, axis=1) ** 2).mean())), 2) if len(jk) else 0.0, "path_m": round(float(np.linalg.norm(np.diff(sites, axis=0), axis=1).sum()), 4)}


class FilterSmooth(I.FilterIBE):
    def _tr_imagine(self, a, A0, qmin, v0, thr, k0=None):
        """trust region guided by imagination: k = copies (of 8) that go wrong; step = the critic's jump toward the bar cut to radius D per command
        (D0 = median moving per-command step in the play data); actual = (k - k')/k, predicted = (Q' - Q)/(bar - Q), rho = actual / predicted;
        accept if k' < k; D x2 if rho > 0.75, /4 if rho < 0.25; stop at k' = 0 or 5 tries; best = fewest copies wrong"""
        t = self.t; a_np = np.asarray(a, np.float32)
        if not hasattr(self, "_d0"):
            self._d0 = I.V2._play_step_median()
        cmd = lambda xv: np.concatenate([a_np[:, :3] + xv, a_np[:, 3:]], 1)
        judge = self.imagine_cl if I.TR_CL else (lambda c: self.imagine(c, early=False))
        self._inner_D = self._d0
        k0 = judge(a_np) if k0 is None else k0
        xv = np.zeros((len(a_np), 3), np.float32); q_a, k_a, D = v0, k0, self._d0; d_best = self._d0
        best = (k0, xv.copy()); rhos, ks, it = [], [], 0; notworse, xv0 = [], xv.copy(); dir_used = []; tried = []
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
            if I.TR_2DIR:                                         # second direction: Adam's path from xv (lr = D / 10, 10 steps), cut to the same radius
                xa = t.as_tensor(xv.copy(), device=self.dev).requires_grad_(True); oa = t.optim.Adam([xa], lr=D / 10)
                for _ in range(10):
                    la = -qmin(t.cat([A0[:, :3] + xa, A0[:, 3:]], 1), soft=True); oa.zero_grad(); la.backward(); oa.step()
                da = xa.detach().cpu().numpy() - xv; ma = float(np.linalg.norm(da, axis=1).max()); da = da * min(1.0, D / max(ma, 1e-12)); xa_n = xv + da
                k_a2 = judge(cmd(xa_n)); dir_used.append("raw")
                if k_a2 < k_n:
                    xn, k_n = xa_n, k_a2; dir_used[-1] = "adam"
            with t.no_grad():
                q_n = float(qmin(t.as_tensor(cmd(xn), device=self.dev)))
            ks.append(k_n); tried.append((float(np.linalg.norm(xn - xv0, axis=1).max()), xn.copy(), k_n, d_try))
            if k_n <= k0:
                notworse.append((float(np.linalg.norm(xn - xv0, axis=1).max()), xn.copy()))
            actual = (k_a - k_n) / max(k_a, 1); pred = (q_n - q_a) / (thr - q_a) if thr > q_a else 0.0
            rho = actual / pred if pred > 1e-6 else (1.0 if actual > 0 else -1.0); rhos.append(round(rho, 3))
            if k_n < k_a:
                xv, q_a, k_a = xn, q_n, k_n
                if k_a < best[0]:
                    best = (k_a, xv.copy()); d_best = d_try
                D = D * 2 if rho > 0.75 else D / 4 if rho < 0.25 else D
            elif k_n == k_a and I.TR_PLATEAU:                    # plateau (user 2026-11-17): the step was too small to change the count -> try twice as far
                D = min(D * 2, I.TR_REACH)
            else:                                              # worse (or plateau without the switch): shrink
                D = D / 4
        small = False
        if I.TR_SMALL and best[0] == k0 and k0 > 0 and notworse:          # stuck: smallest step that imagination says is not worse
            best = (k0, min(notworse, key=lambda z: z[0])[1]); small = True
        small_a = False
        if SMOOTH_A and best[0] < k0:
            ok_ = [z for z in tried if z[2] <= max(best[0], SMOOTH_TOL)]
            if ok_:
                z = min(ok_, key=lambda z: z[0])
                if z[0] < float(np.linalg.norm(best[1] - xv0, axis=1).max()) - 1e-9:
                    best = (z[2], z[1]); d_best = z[3]; small_a = True
        out = cmd(best[1]).astype(np.float32)
        with t.no_grad():
            q_best = float(qmin(t.as_tensor(out, device=self.dev)))
        return out, (q_best, best[1]), best[0], {"tr_k0": k0, "tr_ks": ks, "tr_rhos": rhos, "tr_kbest": best[0], "tr_mm": round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 1), "tr_small": small, "tr_dirs": dir_used, "tr_dbest": round(d_best * 1000, 2), "sm_a": small_a}


I.J.Filter = FilterSmooth
I.V2.TAG = I.V2.TAG + ("_smA" if SMOOTH_A else "") + ("_smB" if SMOOTH_B else "")
def episode(config, seed, M=None, settle=20):
    """V2.episode (option a: the next 2 commands checked every 0.2 s) + the hooks the imagination needs (simulator, policy, chunk, position)"""
    import uncertainty_monitor_dev as um
    sim = I.W.cpu_sim(config); sim.reset(seed); ex = I.P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, I.P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    cmds, sites = [np.asarray(sim.target, np.float64).copy()], [sim.data.site_xpos[sim.site].astype(np.float64).copy()]
    if M is not None:
        M.F.rng = np.random.default_rng([I.J.SEED, I.P.CONFIGS.index(config), int(seed)]); M.F.cur_sim = sim; M.F.cur_ex = ex
        hist = [np.asarray(sim.target, np.float32)]; M.F.cur_scale = I.V2._play_step_median()
    for c in range(I.P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = I.P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * I.W.NOISE
        for j in range(8):
            if M is not None and j % 2 == 0:
                if I.ADAM_SCALE:
                    h = np.array(hist[-11:]); st = np.linalg.norm(np.diff(h, axis=0), axis=1) if len(h) > 1 else np.zeros(0); mv = st[st > 5e-4]
                    if len(mv):
                        M.F.cur_scale = float(np.median(mv))
                M.F.cur_chunk, M.F.cur_j, M.F.cur_key = chunk.copy(), j, (20261116, I.P.CONFIGS.index(config), int(seed), c, j)
                a2, info = M.F.step(I.SD.state(sim), I.P.CONFIGS.index(config), chunk[j:j + 2]); info = dict(info, scale_mm=round(M.F.cur_scale * 1000, 2)) if I.ADAM_SCALE else info; row["checks"].append(info)
                if info["edited"]:
                    off = a2[-1, :3].astype(np.float64) - chunk[j + 1, :3]
                    chunk[j:j + 2] = a2.astype(chunk.dtype); row["intervened"] = True; row["edit_mm"] = max(row["edit_mm"], info["edit_mm"])
                    if SMOOTH_B:
                        rest = np.arange(j + 2, 8)
                        if len(rest):
                            fade = (8 - rest) / (8 - (j + 1))
                            chunk[rest, :3] += (fade[:, None] * off[None]).astype(chunk.dtype)
            if M is not None:
                hist.append(plan[j][:3].astype(np.float32))      # the policy's own command (before any edit)
            cmds.append(chunk[j, :3].astype(np.float64).copy())
            a = chunk[j].copy(); a[:3] -= nz[j]; sim.execute(a); sites.append(sim.data.site_xpos[sim.site].astype(np.float64).copy())
        if row["intervened"]:
            ex.executed(chunk)
        log.append(row)
        if ex.phase == "done":
            break
    for _ in range(settle):
        sim.execute(I.P.hold_action(sim))
    return {"ep": int(seed), "config": config, **I.P.outcome(sim), "chunks": c + 1, "seconds": round(time.time() - t0, 1),
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"IBE:{I.V2.TAG}", "smooth": smoothness(np.array(cmds), np.array(sites)), "log": log}


I.J.episode = episode; I.J.C1.episode = episode

if __name__ == "__main__":
    a = sys.argv[2:]
    {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)}[sys.argv[1]]()
