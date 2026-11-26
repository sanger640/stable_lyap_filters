"""C10g with a learned world model as its imagination (pnp_protocol state_filter_v2 wm_imagination, user 2026-11-24: state world model,
generic-play data, single model; not part of the RSS paper).
  train <out.pt> [steps]   object-token state world model (pnp_sjf2 toknet + WM2, object-relative waypoints: one step = 2 commands = 0.2 s, residual pose / velocity
                           head, inherited recipe: AdamW 3e-4, cosine, batch 256, 4-step unroll, input noise) on results/program_b/wm_play
                           (C10g's own generic play v2 on c000-c009, re-recorded per command by eval/wm_play_data.py); val = seeds >= 110180
  gate <model.pt>          (reported) on val windows of 11 steps (2.2 s, the imagination's length): object position error vs copying the
                           start; failure events (definition v2 on the predicted state) at the end vs the recorded truth
  run <tag> <seed0> <n> [procs]   the C10g filter (pnp_rss with no RSS_* switch) where every imagined copy's OBJECTS follow the world
                           model: each pair of commands is executed by the scratch simulator for the ROBOT (its own controller and
                           kinematics), then every tracked object's pose and velocity is overwritten with the world model's prediction from
                           the state at the start of the pair. The simulator never moves an object in imagination; the real world is untouched.
env: WMI_MODEL (default results/program_b/wm_play/wm_c10g.pt) + the usual C10g env (scripts/best_filter_env.sh, PNP_ARM=chunk PNP_NOBJ=8
     JF_SUFFIX=_C10g)"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results/program_b/wm_play"
MODEL = Path(os.environ.get("WMI_MODEL", DATA / "wm_c10g.pt"))
VAL_FROM = 110180
U, BATCH = 4, 256


def load_play():
    import pnp_task as P
    eps = []
    for f in sorted(DATA.glob("c*.npz")):
        d = np.load(f); ci = P.ALL_CONFIGS.index(f.stem); st = d["ep_start"]
        for e in range(len(st) - 1):
            a = d["a"][st[e]:st[e + 1]]; s = d["s"][st[e] + e:st[e + 1] + e + 1]
            eps.append((int(d["seed"][e]), ci, s, a))
    return eps


def windows(eps, nsteps):
    """(episode, start command) for every even start with nsteps full 2-command steps left"""
    out = []
    for i, (_, _, s, a) in enumerate(eps):
        for c in range(0, len(a) - 2 * nsteps + 1, 2):
            out.append((i, c))
    return np.array(out)


def stack(eps, W, nsteps):
    x0 = np.stack([eps[i][2][c] for i, c in W]); cmds = np.stack([eps[i][3][c:c + 2 * nsteps] for i, c in W])
    tgt = np.stack([eps[i][2][c + 2:c + 2 * nsteps + 1:2] for i, c in W]); cfg = np.array([eps[i][1] for i, _ in W])
    return x0, cmds, tgt, cfg


def arch():
    """the stack's own state world model architecture (pnp_sjf2: object tokens + object-relative waypoints, WM2), as deployed since 2026-11-14"""
    import pnp_sjf2 as V2
    return V2.J, V2.J.toknet, V2.WM2


def train(out, steps):
    import torch
    S, toknet, WMc = arch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); NO = S.NO
    eps = load_play(); tr = [e for e in eps if e[0] < VAL_FROM]; W = windows(tr, U)
    x0, cmds, tgt, cfg = (torch.as_tensor(v, device=dev) for v in stack(tr, W, U)); cmds = cmds.float()
    net = toknet(8, out_obj=12).to(dev); m = WMc(net); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time()
    print("windows", len(W), "episodes", len(tr), "device", dev, flush=True)
    for it in range(steps):
        b = torch.as_tensor(rng.integers(len(W), size=BATCH), device=dev); x = x0[b].clone(); cf = cfg[b]; ex = net.st[cf][..., 5]
        xo = x[:, :NO * 13].view(BATCH, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0
        for u in range(U):
            x = m.step(x, cf, cmds[b, 2 * u:2 * u + 2]); loss = loss + S.state_err(x, tgt[b, u], ex).mean() * (1.0 if u == 0 else 0.5)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(net.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


def load_wm(path=MODEL, dev="cpu"):
    import torch
    S, toknet, WMc = arch()
    net = toknet(8, out_obj=12).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return WMc(net)


def events(x, ex, NO):
    """failure definition v2 on states (B, DIM): neighbour toppled (not off table), neighbour off table, object off table, object tipped"""
    import pnp_task as P
    B = len(x); o = x[:, :NO * 13].reshape(B, NO, 13); w, qx, qy, qz = (o[..., 3 + i] for i in range(4))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1))); off = o[..., 2] < P.TABLE_Z - 0.02; nb = ex.copy(); nb[:, 0] = False
    return {"neighbour_toppled": ((tilt >= P.TOPPLE_DEG) & ~off & nb).any(1), "neighbour_off_table": (off & nb).any(1),
            "object_off_table": off[:, 0] & ex[:, 0], "object_tipped": (tilt[:, 0] >= P.TOPPLE_DEG) & ex[:, 0]}


def gate(path):
    import torch
    S = arch()[0]
    NO, H = S.NO, 11; m = load_wm(path, "cuda" if torch.cuda.is_available() else "cpu"); dev = next(m.net.parameters()).device
    eps = [e for e in load_play() if e[0] >= VAL_FROM]; W = windows(eps, H); x0, cmds, tgt, cfg = stack(eps, W, H)
    pred = []
    with torch.no_grad():
        for i in range(0, len(W), 4096):
            x = torch.as_tensor(x0[i:i + 4096], device=dev); cf = torch.as_tensor(cfg[i:i + 4096], device=dev); cm = torch.as_tensor(cmds[i:i + 4096], device=dev).float()
            for t in range(H):
                x = m.step(x, cf, cm[:, 2 * t:2 * t + 2])
            pred.append(x.cpu().numpy())
    pred = np.concatenate(pred); ex = S.STATIC[cfg][..., 5] > 0.5; end = tgt[:, -1]
    pos = lambda z: z[:, :NO * 13].reshape(len(z), NO, 13)[..., :3]
    em = (np.linalg.norm(pos(pred) - pos(end), axis=-1) * ex).sum(1) / ex.sum(1); ec = (np.linalg.norm(pos(x0) - pos(end), axis=-1) * ex).sum(1) / ex.sum(1)
    e0, et, ep = events(x0, ex, NO), events(end, ex, NO), events(pred, ex, NO)
    new = lambda E: np.any([E[k] & ~e0[k] for k in E], 0)
    T_, Pd = new(et), new(ep)
    out = {"time": time.strftime("%Y-%m-%d %H:%M"), "model": str(path), "val_windows": int(len(W)), "horizon_s": 2.2,
           "end_pos_err_mm_model": round(float(em.mean() * 1000), 2), "end_pos_err_mm_copy": round(float(ec.mean() * 1000), 2),
           "ratio": round(float(em.mean() / ec.mean()), 4), "end_err_q50_q90_mm": np.quantile(em * 1000, [0.5, 0.9]).round(2).tolist(),
           "new_failure_true": int(T_.sum()), "new_failure_pred": int(Pd.sum()), "recall": round(float((T_ & Pd).sum() / max(1, T_.sum())), 3),
           "precision": round(float((T_ & Pd).sum() / max(1, Pd.sum())), 3),
           "per_kind_true_pred_both": {k: [int((et[k] & ~e0[k]).sum()), int((ep[k] & ~e0[k]).sum()), int((et[k] & ~e0[k] & ep[k]).sum())] for k in et}}
    (DATA / "gate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


# ------------------------------------------------------------------------------------------------ the filter with WM imagination
def install():
    import torch
    import pnp_rss as R
    import pnp_sdata as SD
    P, I = R.P, R.I
    torch.set_num_threads(1); wm = load_wm(MODEL, "cpu"); NO = SD.NOBJ; STAT = {"pairs": 0, "wm_ms": 0.0}

    def wrap(s):
        if getattr(s, "_wm", False):
            return s
        ex0 = type(s).execute; ci = P.ALL_CONFIGS.index(s.config); s._wm_buf = None

        def ex(u, _s=s):
            if _s._wm_buf is None:
                _s._wm_buf = (SD.state(_s), [np.asarray(u, np.float32)[:4].copy()]); return ex0(_s, u)
            x0, us = _s._wm_buf; us.append(np.asarray(u, np.float32)[:4].copy()); r = ex0(_s, u); _s._wm_buf = None; t0 = time.time()
            with torch.no_grad():
                y = wm.step(torch.as_tensor(x0[None]), torch.as_tensor([ci]), torch.as_tensor(np.stack(us)[None])).numpy()[0]
            o = y[:NO * 13].reshape(NO, 13); m, d = _s.model, _s.data
            for n, b in enumerate(_s.bodies[:NO]):
                a = P.adr(_s, b); dof = m.jnt_dofadr[m.body_jntadr[b]]
                d.qpos[a:a + 3] = o[n, :3]; d.qpos[a + 3:a + 7] = o[n, 3:7] / np.linalg.norm(o[n, 3:7]); d.qvel[dof:dof + 6] = o[n, 7:13]
            _s.mj.mj_forward(m, d); STAT["pairs"] += 1; STAT["wm_ms"] += 1000 * (time.time() - t0)
            return r
        s.execute = ex; s._wm = True
        return s

    _restore = P.restore

    def restore(sim, snap):
        _restore(sim, snap)
        if getattr(sim, "_wm", False):
            sim._wm_buf = None
    P.restore = restore

    class FilterWM(R.FilterDev):
        def _scratch(self, config):
            return wrap(super()._scratch(config))

        def imagine_cl(self, a):
            pool = self.__dict__.setdefault("_cl_sims", {}); cfg = self.cur_sim.config
            if cfg not in pool:
                ss = []
                for _ in range(I.COPIES):
                    q = P.PnpSim(cfg); q.renderer.close(); q.segment_renderer.close(); ss.append(wrap(q))
                pool[cfg] = ss
            return super().imagine_cl(a)

        def step(self, x, config, a):
            p0, w0 = STAT["pairs"], STAT["wm_ms"]
            out, info = super().step(x, config, a)
            return out, dict(info, wm_pairs=STAT["pairs"] - p0, wm_ms=round(STAT["wm_ms"] - w0, 1))
    R.J.Filter = FilterWM
    return R


if os.environ.get("WMI_RUN") == "1":                    # spawn workers re-import this file as __mp_main__: install there too
    _R = install()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(a[1], int(a[2]) if len(a) > 2 else 20000)
    elif a[0] == "gate":
        gate(a[1])
    elif a[0] == "run":
        assert os.environ.get("WMI_RUN") == "1", "set WMI_RUN=1 so the spawn workers install the world model too"
        _R.I.J.C1.run(a[1], int(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 6)
