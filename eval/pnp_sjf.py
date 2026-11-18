"""State-first Jenga filter (user 2026-11-14): the faithful lfc000 filter of eval/pnp_jf2.py on privileged STATE, with an
object-centric transformer world model as the "rough mental simulation".
  tokens      one per object: absolute and hand-relative position, rotation (6-number form), linear / angular velocity, size, shape,
              role (handled / neighbour); a robot token: hand target, gripper, and (when given) the action / move. Padding masked.
  world model transformer (4 layers, width 128) over the tokens; per object it predicts the change over one model step (2 commands):
              position, rotation (axis-angle), next velocities; applied and fed back (autoregressive rollout). Trained with a one-step +
              4-step rollout loss and input noise (graph-network simulators, Sanchez-Gonzalez et al. 2020).
  margin, SAC value: the same token transformer (own weights), read at the robot token. Label options a (2-command moves) / b (chunks)
              exactly as pnp_jf2. Filter: as pnp_jf2 (every 2 commands, 8 noisy futures = perception shift of object positions
              (pnp_wm.perception_shift's distribution) x execution snippets, one model step, min V > (1 - 0.1) V, else 10 Adam steps on the
              2 commands' xyz, unbounded, no fallback).
usage: PNP_VARY=1 JF_LABEL=a|b python3 eval/pnp_sjf.py <wm | wgate | margin | sac | gates | run tag seed0 n [w] | compare p f name>"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
import pnp_chunk as C1  # noqa: E402
import pnp_sdata as SD  # noqa: E402
import pnp_tax as T_  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

assert P.VARY, "run with PNP_VARY=1"
LABEL = os.environ.get("JF_LABEL", "b"); LM = 2 if LABEL == "a" else 8; GRIP = "JF_GRIP" in os.environ; GRIP_KEEP = "JF_GRIP_KEEP" in os.environ; DET_TARGET = "JF_DET_TARGET" in os.environ; DD = (4 if GRIP else 3) * LM;   # JF_GRIP (user 2026-11-15, fix B): + a gripper number per command (> 0 close, else open)
MAX_STEP = float(os.environ.get("JF_MAX_STEP", 0.01));   # actor step per command (user 2026-11-15: 1.5 cm covers the driver's 1.2 cm)
D_SCALE = 0.015 if LABEL == "a" else 0.05
GAMMA_CBF, NOISE_N, SEED, VAL_FROM = float(os.environ.get("JF_GAMMA", 0.1)), 8, 20261114, 110180
HORIZON = int(os.environ.get("JF_HORIZON", 15 if LABEL == "a" else 4));   # imagined rollout length in actions (user 2026-11-15: a also with 30 = 6 s)
UPDATES = int(os.environ.get("JF_UPDATES", 20000))
SDIR = ROOT / "results/program_b/pnp_vary_state"; WMF = SDIR / "wm_state.pt"
GAMMA_END = float(os.environ.get("JF_GAMMA_END", 0.9999))   # SAC discount anneal target; 0.9999 with the Jenga schedule reached only 0.88 in 20k updates; user 2026-11-15: 0.99 within the run
CLIP = "JF_NOCLIP" not in os.environ                 # JF_NOCLIP (user 2026-11-15, "remove MAX_STEP"): the critic sees the policy's / edited steps unclipped; MAX_STEP is then only the actor's range
ADV, ADV_N, ADV_FROM = "JF_ADV" in os.environ, 64, int(os.environ.get("JF_ADV_FROM", 4000))   # edit-in-the-loop (user 2026-11-15): from update 4000, 64 of the 256 states per imagined step get a policy-like move + the deployed edit as extra critic rows
ADV_EDIT = os.environ.get("JF_ADV_EDIT", "adam")     # the edit run inside training: adam | minnorm (jump) | minnorm_ls (line search); jump / line search use the hard-min gap (user 2026-11-15)
TAG = f"sjf{LABEL}" + (f"_s{round(MAX_STEP * 1000)}" if MAX_STEP != 0.01 else "") + (f"_h{HORIZON}" if "JF_HORIZON" in os.environ else "") + (f"_g{round(GAMMA_END * 100)}" if "JF_GAMMA_END" in os.environ else "") + ("_nc" if not CLIP else "") + (("_adv" + {"adam": "", "minnorm": "mn", "minnorm_ls": "mnls"}[ADV_EDIT]) if ADV else "") + (("_grip" + ("k" if GRIP_KEEP else "")) if GRIP else "") + ("_det" if DET_TARGET else "") + ("_rel" if "JF_REL" in os.environ else "") + ("_sim" if "JF_SIMCRIT" in os.environ else "") + ("_frag" if "JF_FRAG" in os.environ else "") + ("_v2fail" if "JF_FAILV2" in os.environ else "") + ("_blind" if "JF_BLIND" in os.environ else "") + (("_ho" + os.environ["JF_HOLDOUT"]) if "JF_HOLDOUT" in os.environ else "") + os.environ.get("JF_SUFFIX", ""); BASE = ROOT / "results/pnp/vary/state"; RES = BASE / TAG; RES.mkdir(parents=True, exist_ok=True)
MARGIN, SACF = SDIR / f"margin_sjf{LABEL}.pt", SDIR / f"value_{TAG}.pt"      # the margin depends only on the label option      # the margin does not depend on the actor's step
C1.ROLL = BASE / "rollouts"; W.RES = RES
LAB = {"a": [W.V1 / "labels_vary_play_m2"], "b": [W.V1 / "labels_vary_play_wide", W.V1 / "labels_vary_play_rand"]}[LABEL]
STATIC = np.stack([SD.static(c) for c in P.ALL_CONFIGS])            # (layouts, NOBJ, 6): A-E first, then generated layouts (fixed order)
NO = SD.NOBJ


# ------------------------------------------------------------------------------------------------ geometry (torch)
def quat_mul(a, b):
    import torch
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def aa_to_quat(v):
    import torch
    ang = v.norm(dim=-1, keepdim=True).clamp(min=1e-8); h = ang / 2
    return torch.cat([torch.cos(h), torch.sin(h) * v / ang], -1)


def rot6(q):
    w, x, y, z = q.unbind(-1)
    import torch
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], -1)
    c1 = torch.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], -1)
    return torch.cat([c0, c1], -1)


# ------------------------------------------------------------------------------------------------ token transformer
REL = "JF_REL" in os.environ
TABLE_C, TABLE_HALF, TABLE_TOP = (0.5, 0.0), (0.2, 0.4), 0.425      # the scene's table box (centre x y, half extents x y, top z), the same in all layouts


_CENTRE = {}


def _centre(dev):
    """the workspace centre (0.56, 0, 0.4) as a tensor, made once per device (same values as before; no host-to-GPU copy per call, so the
    critic can be recorded as one GPU call)"""
    import torch
    if dev not in _CENTRE:
        _CENTRE[dev] = torch.tensor([0.56, 0.0, 0.4], device=dev)
    return _CENTRE[dev]


def toknet(act_dim, out_obj=0, out_robot=0, d=128, layers=4):
    import torch
    from torch import nn

    class TokNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.st = torch.nn.Parameter(torch.as_tensor(STATIC), requires_grad=False)
            self.eo = nn.Sequential(nn.Linear(26, d), nn.ReLU(), nn.Linear(d, d)); self.er = nn.Sequential(nn.Linear(4 + act_dim, d), nn.ReLU(), nn.Linear(d, d))
            self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers)
            self.ho = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out_obj)) if out_obj else None
            self.hr = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out_robot)) if out_robot else None

        def load_state_dict(self, sd, strict=True, **kw):
            """the layout table `st` is a constant rebuilt from pnp_task at construction: a checkpoint's own (maybe fewer layouts) is ignored"""
            sd = {k: v for k, v in sd.items() if k != "st"}; r = super().load_state_dict(sd, strict=False, **kw)
            bad = [k for k in r.missing_keys if k != "st"] + list(r.unexpected_keys)
            if strict and bad:
                raise RuntimeError(f"state dict mismatch: {bad}")
            return r

        def forward(self, x, cfg, act=None):
            """x (B, 56) state, cfg (B,) layout index, act (B, act_dim) -> (per-object out (B, NO, out_obj), robot out (B, out_robot))"""
            B = len(x); o = x[:, :NO * 13].view(B, NO, 13); hand = x[:, NO * 13:NO * 13 + 3]; grip = x[:, -1:]; st = self.st[cfg]
            role = torch.zeros(B, NO, 2, device=x.device); role[:, 0, 0] = 1; role[:, 1:, 1] = 1
            if REL and not out_obj:                      # JF_REL (user 2026-11-15): strictly relative critic / actor inputs, no world positions:
                tab = lambda p: torch.stack([(p[..., 2] - TABLE_TOP) / 0.05,                         # height above the tabletop
                                             (TABLE_HALF[0] - (p[..., 0] - TABLE_C[0]).abs()) / 0.1,   # signed distance to the nearest table edge in x
                                             (TABLE_HALF[1] - (p[..., 1] - TABLE_C[1]).abs()) / 0.1], -1)   # ... and in y (inside > 0)
                tok = torch.cat([(o[..., :3] - hand[:, None]) / 0.05, tab(o[..., :3]), rot6(o[..., 3:7]),
                                 o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, st[..., :3] / 0.02, st[..., 3:5], role, st[..., 5:6]], -1)
                r = torch.cat([tab(hand), grip] + ([act] if act is not None else []), -1)
            else:
                tok = torch.cat([(o[..., :3] - hand[:, None]) / 0.05, (o[..., :3] - _centre(x.device)) / 0.2, rot6(o[..., 3:7]),
                                 o[..., 7:10] / 0.1, o[..., 10:13] / 2.0, st[..., :3] / 0.02, st[..., 3:5], role, st[..., 5:6]], -1)
                r = torch.cat([(hand - _centre(x.device)) / 0.2, grip] + ([act] if act is not None else []), -1)
            h = torch.cat([self.er(r)[:, None], self.eo(tok)], 1); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), st[..., 5] < 0.5], 1)
            h = self.tr(h, src_key_padding_mask=pad)
            return (self.ho(h[:, 1:]) if self.ho is not None else None), (self.hr(h[:, 0]) if self.hr is not None else None)
    return TokNet()


def act_feats(x, cmds):
    """the commands (B, L, 4) relative to the hand target -> (B, 4 L)"""
    import torch
    hand = x[:, NO * 13:NO * 13 + 3]; return torch.cat([((cmds[..., :3] - hand[:, None]) / 0.04).flatten(1), cmds[..., 3]], 1)


class WM:
    """object-centric transformer world model: one step = 2 commands"""

    def __init__(self, net):
        self.net = net

    def step(self, x, cfg, cmd2):
        import torch
        out, _ = self.net(x, cfg, act_feats(x, cmd2)); B = len(x); o = x[:, :NO * 13].view(B, NO, 13)
        pos = o[..., :3] + out[..., 0:3] * 0.01; q = quat_mul(aa_to_quat(out[..., 3:6] * 0.1), o[..., 3:7]); q = q / q.norm(dim=-1, keepdim=True)
        lv, av = out[..., 6:9] * 0.1, out[..., 9:12] * 2.0; ex = self.net.st[cfg][..., 5:6]
        o2 = torch.cat([pos, q, lv, av], -1) * ex + o * (1 - ex)
        return torch.cat([o2.flatten(1), cmd2[:, -1, :3], cmd2[:, -1, 3:4]], 1)

    def roll(self, x, cfg, cmds):
        for j in range(cmds.shape[1] // 2):
            x = self.step(x, cfg, cmds[:, 2 * j:2 * j + 2])
        return x


def wm_load(dev="cuda"):
    import torch
    net = toknet(8, out_obj=12).to(dev); net.load_state_dict(torch.load(WMF, map_location=dev)); net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return WM(net)


def state_err(a, b, ex):
    """per-object normalised error between states (B, 56): position / 2 mm, rotation (6-number form), velocities"""
    B = len(a); oa, ob = a[:, :NO * 13].view(B, NO, 13), b[:, :NO * 13].view(B, NO, 13)
    e = ((oa[..., :3] - ob[..., :3]) / 0.002).pow(2).sum(-1) + (rot6(oa[..., 3:7]) - rot6(ob[..., 3:7])).pow(2).sum(-1) * 10 + ((oa[..., 7:10] - ob[..., 7:10]) / 0.02).pow(2).sum(-1) * 0.1 + ((oa[..., 10:13] - ob[..., 10:13]) / 0.5).pow(2).sum(-1) * 0.1
    return (e * ex).sum(1) / ex.sum(1)


def wm(steps=int(os.environ.get("SWM_STEPS", 20000)), U=4, batch=256):
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0); D = np.load(SDIR / "train.npz")
    S0k, S, A, CF = (torch.as_tensor(D[k], device=dev) for k in ("s0k", "s", "actions", "config")); A = A.float(); N, K, Tn = S.shape[:3]
    net = toknet(8, out_obj=12).to(dev); m = WM(net); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time()
    for it in range(steps):
        n = torch.as_tensor(rng.integers(N, size=batch), device=dev); k = torch.as_tensor(rng.integers(K, size=batch), device=dev); t = torch.as_tensor(rng.integers(0, Tn - U + 1, size=batch), device=dev)
        x = torch.where((t == 0)[:, None], S0k[n, k], S[n, k, (t - 1).clamp(min=0)]); cfg = CF[n]; ex = net.st[cfg][..., 5]
        x = x.clone(); xo = x[:, :NO * 13].view(batch, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01   # input noise (GNS)
        loss = 0.0
        for u in range(U):
            tt = t + u; cmd = A[n, k][torch.arange(batch, device=dev)[:, None], (2 * tt)[:, None] + torch.arange(2, device=dev)]
            x = m.step(x, cfg, cmd); loss = loss + state_err(x, S[n, k, tt], ex).mean() * (1.0 if u == 0 else 0.5)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0:
            W.log("state wm step", it, "loss", round(float(loss), 4), "wall", round(time.time() - t0), "s")
    torch.save(net.state_dict(), WMF); W.log("state wm saved", steps, "steps wall_s", round(time.time() - t0, 1))


def wgate():
    """rollout over the 19 steps from each val future's start: object position error at the end vs copying the start"""
    import torch
    dev = "cuda"; m = wm_load(dev); D = np.load(SDIR / "val.npz"); S0k, S, A, CF = (torch.as_tensor(D[k], device=dev) for k in ("s0k", "s", "actions", "config")); A = A.float()
    N, K, Tn = S.shape[:3]; em, ec, e1 = [], [], []
    with torch.no_grad():
        for k in range(K):
            x = S0k[:, k]; ex = m.net.st[CF][..., 5]
            for t in range(Tn):
                x = m.step(x, CF, A[:, k, 2 * t:2 * t + 2])
                if t == 0:
                    e1.append(((x[:, :NO * 13].view(N, NO, 13)[..., :3] - S[:, k, 0, :NO * 13].view(N, NO, 13)[..., :3]).norm(dim=-1) * ex).sum(1) / ex.sum(1))
            pe = (x[:, :NO * 13].view(N, NO, 13)[..., :3] - S[:, k, -1, :NO * 13].view(N, NO, 13)[..., :3]).norm(dim=-1); pc = (S0k[:, k, :NO * 13].view(N, NO, 13)[..., :3] - S[:, k, -1, :NO * 13].view(N, NO, 13)[..., :3]).norm(dim=-1)
            em.append((pe * ex).sum(1) / ex.sum(1)); ec.append((pc * ex).sum(1) / ex.sum(1))
    em, ec, e1 = torch.cat(em).cpu().numpy(), torch.cat(ec).cpu().numpy(), torch.cat(e1).cpu().numpy()
    out = {"time": W.now(), "val_futures": int(len(em)), "end_pos_err_mm_model": round(float(em.mean() * 1000), 2), "end_pos_err_mm_copy": round(float(ec.mean() * 1000), 2),
           "ratio": round(float(em.mean() / ec.mean()), 4), "one_step_pos_err_mm": round(float(e1.mean() * 1000), 3), "end_err_q50_q90_mm": np.quantile(em * 1000, [0.5, 0.9]).round(2).tolist()}
    (BASE / "wgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


# ------------------------------------------------------------------------------------------------ data tables
def table(tag):
    D = {k: [] for k in ("ep", "config", "i", "k", "g", "plan", "phase", "fail0")}
    for e, c, p in W.episodes(tag):
        S = dict(np.load(p))
        for i in range(len(S["chunk_index"])):
            for key, v in (("ep", e), ("config", P.CONFIGS.index(c)), ("i", i), ("k", int(S["chunk_index"][i])), ("g", S["plan16"][i][0]), ("plan", S["plan16"][i][1:9]),
                           ("phase", str(S["phase"][i])), ("fail0", bool(S["fail0"][i]))):
                D[key].append(v)
    D = {k: np.array(v) for k, v in D.items()}; enc = np.load(SDIR / f"dec_{tag}.npz"); assert np.array_equal(enc["meta"], np.c_[D["ep"], D["config"], D["i"]]); D["x"] = enc["z"]
    return D


def margin(epochs=40):
    import torch
    D = table("playv"); xi, Mv, Dd, R, E = [], [], [], [], []
    for n in range(len(D["ep"])):
        key = (int(D["ep"][n]), P.CONFIGS[D["config"][n]], int(D["k"][n])); g = D["g"][n].astype(np.float32)
        for lab in LAB:
            L = np.load(lab / C1.label_file(key).name); r = T_.unsafe_share(L); ch = L["chunk"].astype(np.float32)
            mv = [ch] * len(L["d"]) if "moves" not in L.files else [ch] + list(L["moves"].astype(np.float32)); dd = L["d"] if "moves" not in L.files else np.zeros((len(mv), 3), np.float32)
            for j, (m_, d_) in enumerate(zip(mv, dd)):
                if lab != LAB[0] and j == 0:
                    continue
                xi.append(n); Mv.append(m_); Dd.append(d_); R.append(r[j]); E.append(key[0])
        xi.append(n); Mv.append(np.tile(g[None], (LM, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(key[0])
    xi, R, E = np.array(xi), np.array(R, np.float32), np.array(E); tgt = np.tanh(1.5 - 16 * R); val = E >= VAL_FROM
    dev = "cuda"; torch.manual_seed(0); net = toknet(4 * LM + 3, out_robot=1).to(dev); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    Tt_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev); X = Tt_(D["x"]); CF = torch.as_tensor(D["config"], device=dev); xit = torch.as_tensor(xi, device=dev)
    Mt, Dt, Tt = Tt_(np.stack(Mv)), Tt_(np.stack(Dd)), Tt_(tgt); tr, va = np.flatnonzero(~val), np.flatnonzero(val)
    f = lambda i: torch.tanh(net(X[xit[i]], CF[xit[i]], torch.cat([act_feats(X[xit[i]], Mt[i]), Dt[i] / D_SCALE], 1))[1][:, 0])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // 256 + 1)); best = (1e9, None, None)
    for ep in range(epochs):
        net.train(); perm = np.random.default_rng(ep).permutation(tr)
        for b in range(0, len(perm), 256):
            i = torch.as_tensor(perm[b:b + 256], device=dev); loss = ((f(i) - Tt[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([f(i) for i in torch.as_tensor(va, device=dev).split(2048)]).cpu().numpy()
        mse = float(((pv - tgt[va]) ** 2).mean())
        if mse < best[0]:
            best = (mse, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, pv)
    out = {"time": W.now(), "tag": TAG, "rows": int(len(R)), "unsafe_share": round(float((R >= 2 / 16).mean()), 4), "val_auroc_unsafe": W.auroc(R[va] >= 2 / 16, -best[2]), "best_val_mse": round(best[0], 4)}
    torch.save(best[1], MARGIN); (RES / "margin.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


def load_margin(dev="cuda"):
    import torch
    net = toknet(4 * LM + 3, out_robot=1).to(dev); net.load_state_dict(torch.load(MARGIN, map_location=dev)); net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return lambda x, cfg, mv, d: torch.tanh(net(x, cfg, torch.cat([act_feats(x, mv), d / D_SCALE], 1))[1][:, 0])


def move_from_d(x, d):
    import torch
    hand = x[:, NO * 13:NO * 13 + 3]; grip = x[:, -1:]
    if GRIP:                                       # the actor's own gripper commands: > 0 close (+1), else open (-1)
        dv = d.view(-1, LM, 4)
        if GRIP_KEEP:                              # option A (user 2026-11-16): the simulator's own rule, > 0.9 close, < -0.9 open, else keep the current state
            g = torch.where(dv[..., 3:] > 0.9, 1.0, torch.where(dv[..., 3:] < -0.9, -1.0, grip[:, None].expand(-1, LM, 1)))
        else:
            g = torch.where(dv[..., 3:] > 0, 1.0, -1.0)
        return torch.cat([hand[:, None] + torch.cumsum(dv[..., :3] * MAX_STEP, 1), g], 2)
    return torch.cat([hand[:, None] + torch.cumsum(d.view(-1, LM, 3) * MAX_STEP, 1), grip[:, None].expand(-1, LM, 1)], 2)


def perceive(x, rng):
    """the perceived state: object xy shifted by pnp_wm.perception_shift's distribution (offset N(0, s) + jitter N(0, s / 3)); while the
    object is held (gripper closed) it stays in the hand and the neighbours move by their draw minus its"""
    import torch
    B = len(x); s = P.PERC_SIGMA; e = torch.as_tensor(rng.normal(0, s, (B, NO, 2)) + rng.normal(0, s / 3, (B, NO, 2)), dtype=torch.float32, device=x.device)
    held = (x[:, -1] > 0)[:, None, None]; e = torch.where(held, e - e[:, :1], e); e[:, 0] = torch.where(held[:, 0], torch.zeros_like(e[:, 0]), e[:, 0])
    y = x.clone(); o = y[:, :NO * 13].view(B, NO, 13); o[..., :2] += e
    return y


def sac():
    """eval/lsf.py stage_sac on states: perceived starts, 8 noisy executions per imagined step keeping the worst (lowest target value),
    margin of the transition's own action, twin critics, entropy, learned alpha, gamma 0.85 -> 0.9999"""
    import copy
    import lookahead_check as la
    import torch
    import uncertainty_monitor_dev as um
    dev = "cuda"; torch.manual_seed(SEED); rng = np.random.default_rng(SEED); m = wm_load(dev); M = load_margin(dev)
    q1, q2 = toknet(DD, out_robot=1).to(dev), toknet(DD, out_robot=1).to(dev); A = toknet(0, out_robot=2 * DD).to(dev); q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    Q = lambda net, x, cfg, d: net(x, cfg, d)[1][:, 0]

    def a_dist(x, cfg):
        mu, ls = A(x, cfg)[1].chunk(2, 1); return mu, ls.clamp(-5, 2)

    def a_sample(x, cfg):
        mu, ls = a_dist(x, cfg); u = mu + ls.exp() * torch.randn_like(mu); d = torch.tanh(u)
        return d, (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.9189385).sum(1) - torch.log(1 - d.pow(2) + 1e-6).sum(1)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4); oa = torch.optim.Adam(A.parameters(), lr=1e-4)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True); oal = torch.optim.Adam([log_alpha], lr=1e-4)
    D = table("playv"); tr = np.flatnonzero(D["ep"] < VAL_FROM); RX = torch.as_tensor(D["x"][tr], device=dev); RC = torch.as_tensor(D["config"][tr], device=dev)
    snip = torch.as_tensor(np.stack([la.noise_for(np.load(um.BENCH)["snippets"], j)[:LM] for j in range(64)]) * W.NOISE, dtype=torch.float32, device=dev)
    cap, envs, batch = 400_000, 256, 512; buf = {k: torch.zeros(cap, 56, device=dev) for k in ("x", "x2")}
    buf.update(c=torch.zeros(cap, dtype=torch.long, device=dev), d=torch.zeros(cap, DD, device=dev), l=torch.zeros(cap, device=dev), done=torch.zeros(cap, dtype=torch.bool, device=dev))
    n, ptr, upd, log = 0, 0, 0, []; zero3 = torch.zeros(envs, 3, device=dev); t0 = time.time(); adv_st = []

    def add_rows(xr, cr, dr, last):
        """one-step branch rows for actions dr at states xr (same 8 noisy executions + worst by the target critic as the actor's rows)"""
        nonlocal ptr, n
        k_ = len(xr); mv = move_from_d(xr, dr); l_ = M(xr, cr, mv, zero3[:k_])
        nz_ = snip[torch.as_tensor(rng.integers(64, size=(NOISE_N, k_)), device=dev)]; ex_ = mv[None].repeat(NOISE_N, 1, 1, 1).clone(); ex_[..., :3] = ex_[..., :3] - nz_
        xx_ = m.roll(xr.repeat(NOISE_N, 1), cr.repeat(NOISE_N), ex_.flatten(0, 1)); cc_ = cr.repeat(NOISE_N); da_ = torch.tanh(a_dist(xx_, cc_)[0])
        vv_ = torch.minimum(Q(q1t, xx_, cc_, da_), Q(q2t, xx_, cc_, da_)).view(NOISE_N, k_); x2_ = xx_.view(NOISE_N, k_, 56)[vv_.argmin(0), torch.arange(k_, device=dev)]
        kk = torch.arange(ptr, ptr + k_, device=dev) % cap
        buf["x"][kk], buf["x2"][kk], buf["c"][kk], buf["d"][kk], buf["l"][kk] = xr, x2_, cr, dr, l_; buf["done"][kk] = last
        ptr = (ptr + k_) % cap; n = min(n + k_, cap)

    def adv_edit(xa, ca, ap):
        """the deployed filter's edit (pnp_sjf2.Filter2._edit, batched): check min over 8 perceived states of min(Q1, Q2)(s_i, a) > (1 - gamma_cbf) V(s);
        else Adam lr 1 mm x 10 on the soft-min, first passing iterate else best, unchanged if nothing improves; with the current (online) critic"""
        k_ = len(xa); hand = xa[:, NO * 13:NO * 13 + 3]
        with torch.no_grad():
            xs = perceive(xa.repeat(NOISE_N, 1), rng); cc_ = ca.repeat(NOISE_N); da_ = torch.tanh(a_dist(xa, ca)[0])
            bar = (1 - GAMMA_CBF) * torch.minimum(Q(q1, xa, ca, da_), Q(q2, xa, ca, da_)); c0 = move_from_d(xa, ap)[..., :3]
        hs = xs[:, NO * 13:NO * 13 + 3]

        def qq(xv):
            cm = (c0 + xv).repeat(NOISE_N, 1, 1); dd = (torch.diff(torch.cat([hs[:, None], cm], 1), dim=1) / MAX_STEP).flatten(1)
            dd = dd.clamp(-1, 1) if CLIP else dd
            q = torch.minimum(Q(q1, xs, cc_, dd), Q(q2, xs, cc_, dd)).view(NOISE_N, k_)
            return q.min(0).values, -0.05 * (torch.logsumexp(-q / 0.05, 0) - np.log(NOISE_N))
        if ADV_EDIT != "adam":                       # pnp_sjf2.Filter2._minnorm, batched: d += (bar - hard Q) g / |g|^2 (g of the soft min), cap 0.17 m per command,
            REACH = 0.17                            # minnorm_ls: halve (<= 5 times) until the hard min improves, stop when none does; first passing iterate else best
            xv = torch.zeros_like(c0)
            with torch.no_grad():
                h0, _ = qq(xv)
            best_v, best_x, live = h0.clone(), torch.zeros_like(c0), h0 <= bar; cur = h0.clone()
            for _ in range(5):
                if not bool(live.any()):
                    break
                x_ = xv.clone().requires_grad_(True); _, soft = qq(x_); g_, = torch.autograd.grad(soft.sum(), x_)
                with torch.no_grad():
                    gn = (g_ ** 2).sum((1, 2)).clamp_min(1e-12); step = ((bar + 1e-3 - cur) / gn)[:, None, None] * g_
                    capf = lambda v: v * torch.clamp(0.17 / v.norm(dim=2, keepdim=True).clamp_min(1e-12), max=1.0)
                    acc = torch.zeros_like(live); new_x = xv.clone(); new_v = cur.clone()
                    for h in range(6 if ADV_EDIT == "minnorm_ls" else 1):
                        cand = capf(xv + step * 0.5 ** h); hv, _ = qq(cand)
                        ok = live & ~acc & ((hv > cur) if ADV_EDIT == "minnorm_ls" else torch.ones_like(live))
                        new_x[ok] = cand[ok]; new_v[ok] = hv[ok]; acc |= ok
                    if ADV_EDIT == "minnorm_ls":
                        live = live & acc
                    xv = torch.where(live[:, None, None], new_x, xv); cur = torch.where(live, new_v, cur)
                    imp = live & (cur > best_v); best_v = torch.where(imp, cur, best_v); best_x[imp] = xv[imp]; live = live & ~(cur > bar)
            with torch.no_grad():
                return (torch.diff(torch.cat([hand[:, None], c0 + best_x], 1), dim=1) / MAX_STEP).flatten(1)
        xv = torch.zeros_like(c0, requires_grad=True); opt = torch.optim.Adam([xv], lr=1e-3)
        with torch.no_grad():
            h0, _ = qq(xv)
        best_v, best_x, live = h0.clone(), torch.zeros_like(c0), h0 <= bar
        for _ in range(10):
            hard, soft = qq(xv)
            with torch.no_grad():
                imp = live & (hard > best_v); best_v = torch.where(imp, hard, best_v); best_x[imp] = xv.detach()[imp]; live = live & ~(hard > bar)
            if not bool(live.any()):
                break
            g_, = torch.autograd.grad(-(soft * live).sum(), xv); xv.grad = g_; opt.step()
        with torch.no_grad():
            return (torch.diff(torch.cat([hand[:, None], c0 + best_x], 1), dim=1) / MAX_STEP).flatten(1)
    while upd < UPDATES:
        i = torch.as_tensor(rng.integers(len(tr), size=envs), device=dev); c = RC[i]
        with torch.no_grad():
            x = perceive(RX[i], rng)
        for t in range(HORIZON):
            with torch.no_grad():
                d, _ = a_sample(x, c); mv = move_from_d(x, d); l = M(x, c, mv, zero3)
                nz = snip[torch.as_tensor(rng.integers(64, size=(NOISE_N, envs)), device=dev)]; ex = mv[None].repeat(NOISE_N, 1, 1, 1).clone(); ex[..., :3] = ex[..., :3] - nz
                xx = m.roll(x.repeat(NOISE_N, 1), c.repeat(NOISE_N), ex.flatten(0, 1)); cc = c.repeat(NOISE_N); da = torch.tanh(a_dist(xx, cc)[0])
                vv = torch.minimum(Q(q1t, xx, cc, da), Q(q2t, xx, cc, da)).view(NOISE_N, envs); x2 = xx.view(NOISE_N, envs, 56)[vv.argmin(0), torch.arange(envs, device=dev)]
                k = torch.arange(ptr, ptr + envs, device=dev) % cap
                buf["x"][k], buf["x2"][k], buf["c"][k], buf["d"][k], buf["l"][k] = x, x2, c, d, l; buf["done"][k] = t == HORIZON - 1
                ptr = (ptr + envs) % cap; n = min(n + envs, cap); x0 = x; x = x2
            if ADV and upd >= ADV_FROM:
                sel = torch.as_tensor(rng.choice(envs, ADV_N, replace=False), device=dev); xa, ca = x0[sel], c[sel]
                sc = torch.as_tensor(np.exp(rng.uniform(np.log(1e-3), np.log(1e-2), ADV_N)) / MAX_STEP, dtype=torch.float32, device=dev)   # 1 mm .. 1 cm per command
                ap = (d[sel] + torch.randn_like(d[sel]) * sc[:, None]).detach(); ae = adv_edit(xa, ca, ap)
                adv_st.append((float((ae - ap).abs().amax(1).gt(1e-6).float().mean()), float(((ae - ap).view(-1, LM, 3).norm(dim=2).amax(1) * MAX_STEP * 1000).mean())))
                with torch.no_grad():
                    add_rows(xa, ca, ap, t == HORIZON - 1); add_rows(xa, ca, ae, t == HORIZON - 1)
            for _ in range(4):
                gam = (0.9999 - (0.9999 - 0.85) * 0.95 ** (upd // 4000)) if "JF_GAMMA_END" not in os.environ else GAMMA_END - (GAMMA_END - 0.85) * 0.5 ** (upd // 2000)   # new: 0.85 -> 0.92 (2k) -> 0.97 (6k) -> 0.989 (14k) -> 0.99
                alpha = float(log_alpha.exp())
                j = torch.as_tensor(rng.integers(0, n, batch), device=dev); xb, x2b, cb, db, lb, dn = (buf[q][j] for q in ("x", "x2", "c", "d", "l", "done"))
                with torch.no_grad():
                    d2, lp2 = a_sample(x2b, cb); vn = torch.minimum(Q(q1t, x2b, cb, d2), Q(q2t, x2b, cb, d2)) - alpha * lp2
                    y = torch.where(dn, lb, gam * torch.minimum(lb, vn) + (1 - gam) * lb)
                lq = ((Q(q1, xb, cb, db) - y) ** 2).mean() + ((Q(q2, xb, cb, db) - y) ** 2).mean(); oq.zero_grad(); lq.backward(); oq.step()
                dn_, lp = a_sample(xb, cb); la_ = (alpha * lp - torch.minimum(Q(q1, xb, cb, dn_), Q(q2, xb, cb, dn_))).mean(); oa.zero_grad(); la_.backward(); oa.step()
                lal = -(log_alpha * (lp.detach() - DD).mean()); oal.zero_grad(); lal.backward(); oal.step()
                with torch.no_grad():
                    for net, tgt in ((q1, q1t), (q2, q2t)):
                        for p_, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(0.995).add_(0.005 * p_)
                upd += 1
                if upd % 2000 == 0:
                    log.append({"update": upd, "gamma": round(gam, 4), "alpha": round(alpha, 4), "critic_loss": round(float(lq), 4), "l_mean": round(float(lb.mean()), 4), "l_fail_share": round(float((lb < 0).float().mean()), 4), "wall_s": round(time.time() - t0),
                                "adv_edited_share": round(float(np.mean([a for a, _ in adv_st])), 3) if adv_st else None, "adv_edit_mm_mean": round(float(np.mean([b for _, b in adv_st])), 2) if adv_st else None}); adv_st.clear()
                    print(log[-1], flush=True)
    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict(), "actor": A.state_dict()}, SACF); (RES / "sac_log.json").write_text(json.dumps(log, indent=1))


class Value:
    def __init__(self, dev="cuda"):
        import torch
        w = torch.load(SACF, map_location=dev); self.q1, self.q2, self.a = toknet(DD, out_robot=1).to(dev), toknet(DD, out_robot=1).to(dev), toknet(0, out_robot=2 * DD).to(dev)
        self.q1.load_state_dict(w["q1"]); self.q2.load_state_dict(w["q2"]); self.a.load_state_dict(w["actor"])
        for net in (self.q1, self.q2, self.a):
            net.eval()
            for q in net.parameters():
                q.requires_grad_(False)

    def __call__(self, x, cfg):
        import torch
        d = torch.tanh(self.a(x, cfg)[1].chunk(2, 1)[0]); return torch.minimum(self.q1(x, cfg, d)[1][:, 0], self.q2(x, cfg, d)[1][:, 0])


class Filter:
    def __init__(self, dev="cuda"):
        import torch
        import uncertainty_monitor_dev as um
        self.t, self.dev = torch, dev; self.m = wm_load(dev) if "JF_USE_WM" in os.environ else None; self.V = Value(dev); self.rng = np.random.default_rng(SEED)   # world model off unless asked (user 2026-11-16)
        self.snip = torch.as_tensor(np.load(um.BENCH)["snippets"], dtype=torch.float32, device=dev) * W.NOISE

    def vmin(self, xs, cfg, off, a, soft=False):
        t = self.t; ex = a[None].repeat(NOISE_N, 1, 1).clone(); ex[..., :3] = ex[..., :3] - off; x2 = self.m.step(xs, cfg, ex); v = self.V(x2, cfg)
        return -0.05 * (t.logsumexp(-v / 0.05, 0) - np.log(NOISE_N)) if soft else v.min()

    def step(self, x, config, a):
        """x (56,) state now, config index, a (2, 4) the policy's next 2 commands -> (commands to execute, info)"""
        t = self.t; X = t.as_tensor(np.asarray(x, np.float32)[None], device=self.dev); cfg = t.full((NOISE_N,), int(config), device=self.dev)
        with t.no_grad():
            vnow = float(self.V(X, cfg[:1])); xs = perceive(X.repeat(NOISE_N, 1), self.rng)
        i = t.as_tensor(self.rng.integers(64, size=NOISE_N), device=self.dev); r = t.as_tensor(self.rng.integers(0, 7, size=NOISE_N), device=self.dev)
        off = t.stack([self.snip[i, r], self.snip[i, r + 1]], 1); thr = (1 - GAMMA_CBF) * vnow; A0 = t.as_tensor(np.asarray(a, np.float32), device=self.dev)
        with t.no_grad():
            v0 = float(self.vmin(xs, cfg, off, A0))
        info = {"vnow": round(vnow, 4), "thr": round(thr, 4), "v0": round(v0, 4)}
        if v0 > thr:
            return a, dict(info, edited=False, edit_mm=0.0)
        xv = t.zeros(2, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([xv], lr=1e-3); best = (v0, np.zeros((2, 3), np.float32))
        for _ in range(10):
            Ax = t.cat([A0[:, :3] + xv, A0[:, 3:]], 1)
            with t.no_grad():
                vm = float(self.vmin(xs, cfg, off, Ax))
            if vm > best[0]:
                best = (vm, xv.detach().cpu().numpy().copy())
            if vm > thr:
                break
            loss = -self.vmin(xs, cfg, off, Ax, soft=True); opt.zero_grad(); loss.backward(); opt.step()
        if best[0] <= v0:
            return a, dict(info, edited=False, edit_mm=0.0)
        out = np.asarray(a, np.float32).copy(); out[:, :3] += best[1]
        return out, dict(info, edited=True, v1=round(best[0], 4), passed=bool(best[0] > thr), edit_mm=round(float(np.linalg.norm(best[1], axis=1).max()) * 1000, 2))


class Monitor:
    def __init__(self):
        self.F = Filter()


def episode(config, seed, M=None, settle=20):
    import uncertainty_monitor_dev as um
    sim = W.cpu_sim(config); sim.reset(seed); ex = P.Expert(sim, seed); snippets = np.load(um.BENCH)["snippets"]
    rng = np.random.default_rng([20261111, 17, P.CONFIGS.index(config), int(seed)]); log, t0 = [], time.time()
    if M is not None:
        M.F.rng = np.random.default_rng([SEED, P.CONFIGS.index(config), int(seed)])
    for c in range(P.MAX_CHUNKS):
        plan = ex.plan(sim); chunk = plan[:8].copy(); fail0 = P.failure(sim)[0]; row = {"chunk": c, "phase": ex.phase, "fail0": bool(fail0), "intervened": False, "edit_mm": 0.0, "checks": []}
        nz = snippets[rng.integers(len(snippets))] * W.NOISE
        for j in range(8):
            if M is not None and j % 2 == 0:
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
            "chunks_intervened": sum(x["intervened"] for x in log), "edit_mm_total": round(sum(x["edit_mm"] for x in log), 1), "filter": f"StateJF:{TAG}", "log": log}


C1.episode, C1.Monitor = episode, Monitor


def gates():
    from scipy.stats import spearmanr
    D = table("gatev"); Dt = W.decisions("gatev"); F = Filter(); s = []
    for i in range(len(D["ep"])):
        _, info = F.step(D["x"][i], D["config"][i], D["plan"][i][:2]); s.append(info["v0"] - info["thr"])
    s = np.array(s); live = ~Dt["fail0"]; lw = (Dt["phase"] == "lower") & live; bad = Dt["bad"] / 32; fork = Dt["fork"]; cfg = Dt["config"]
    out = {"tag": TAG, "gamma": GAMMA_CBF, "all_decisions_auroc_forks": W.auroc(fork[live], -s[live]),
           "within_lowering": {"auroc_forks": W.auroc(fork[lw], -s[lw]), "spearman_with_true_failing_share": round(float(spearmanr(-s[lw], bad[lw]).correlation), 4),
                               "flagged_forks": round(float((s[lw & fork] <= 0).mean()), 4), "flagged_non_forks": round(float((s[lw & ~fork] <= 0).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(-s[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}},
           "flagged_by_phase": {p: round(float((s[(Dt["phase"] == p) & live] <= 0).mean()), 3) for p in P.PHASES if ((Dt["phase"] == p) & live).any()}}
    (RES / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    {"wm": wm, "wgate": wgate, "margin": margin, "sac": sac, "gates": gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6),
     "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
