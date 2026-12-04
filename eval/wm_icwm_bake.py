"""Test harness for the in-context world model (pnp_protocol state_filter_v2.wm_gso.in_context_wm; user 2026-12-02 "yes go ahead with 1-3").
Bakes one test layout's context into the model: the first n recorded task episodes of the layout (results/program_b/wm_gso/site/<L>_play.npz,
the same episodes the site specialisation fine-tuned on) give K = 64 transitions, sampled as in training (half where a neighbour moved
> 1 mm, half uniform, fixed seed); one forward pass of the context encoder gives the layout's codes, stored as buffers next to the
trained weights. The baked model then runs anywhere wm_v3 runs (W3.load -> W3.net), with no gradient step on site.
Selecting it: env WM_ARCH=icwm and import this module after wm_d3 and before wm_v3.install / fit / damp (wmi/wmt_icwm_replay.py does).
  bake <wm_icwm.pt> <L>_play.npz <n episodes> <out.pt> [seed]    -> baked model + a line of code statistics
  fit  <baked.pt> <npz> ...                                       (as wm_d3 fit: recall / false alarms / rank AUC on held-out windows)
  damp <baked.pt> <npz> ...                                       (as wm_d3 damp: predicted fall tilt of real topplers)
  nocontext <wm_icwm.pt> <out.pt>                                 codes = 0, i.e. the trained network with the context switched off
usage: PNP_NOBJ=8 PNP_VARY=1 WM_ARCH=icwm python3 eval/wm_icwm_bake.py bake results/program_b/wm_gso/icwm/wm_icwm.pt \
         results/program_b/wm_gso/site/k03_play.npz 10 results/program_b/wm_gso/icwm/test/icwm_k03_e10.pt"""
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_d3  # noqa: E402  (patches W3.net from WM_ARCH; this module patches it again below)
import wm_v3 as W3  # noqa: E402
import wm_icwm as IC  # noqa: E402

NO, D1, K, DC = W3.NO, W3.D1, IC.K, IC.DC
_V3NET = wm_d3._V3NET                                  # wm_v3's own builder (IC.build calls W3.net(d, layers))


def _icwm():
    saved = W3.net; W3.net = _V3NET
    try:
        return IC.build()
    finally:
        W3.net = saved


def baked_net():
    """the in-context model with one layout's codes as buffers (shape (1, NO, DC) / (1, DC); expanded to any batch)"""
    import torch
    from torch import nn

    class Baked(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = _icwm()
            self.register_buffer("bco", torch.zeros(1, NO, DC)); self.register_buffer("bcg", torch.zeros(1, DC))

        def forward(self, x, st, cmd2):
            self.m.co, self.m.cg = self.bco, self.bcg
            return self.m(x, st, cmd2)
    return Baked()


if os.environ.get("WM_ARCH") == "icwm":
    W3.net = baked_net


def context(play, n, seed=0):
    """first n episodes of a recorded layout -> K context transitions as in wm_icwm.Data / sample (state, 2 commands, state 0.2 s later)"""
    d = np.load(play); st = d["ep_start"]; S = d["s"].astype(np.float32); A = d["a"].astype(np.float32); static = d["static"].astype(np.float32)
    ex = static[1:, 12] > 0.5; rows, near = [], []
    ne = min(int(n), len(st) - 1)
    for e in range(ne):
        m = int(st[e + 1] - st[e]); s0 = int(st[e]) + e; a0 = int(st[e])
        o = S[s0:s0 + m + 1, :NO * 13].reshape(-1, NO, 13)[:, :, :3]
        for c in range(0, m - 1, 2):
            rows.append((s0 + c, a0 + c)); near.append(bool((np.linalg.norm(o[c + 2, 1:] - o[c, 1:], axis=1)[ex] > 0.001).any()))
    rows, near = np.array(rows), np.array(near); rng = np.random.default_rng(seed)
    nr = rows[near] if near.any() else rows
    pick = np.concatenate([nr[rng.integers(len(nr), size=K // 2)], rows[rng.integers(len(rows), size=K - K // 2)]])
    cx, cnx = S[pick[:, 0]], S[pick[:, 0] + 2]; ccm = np.stack([A[pick[:, 1]], A[pick[:, 1] + 1]], 1)
    return cx, ccm, cnx, static, {"episodes": ne, "transitions": len(rows), "neighbour_moved_share": round(float(near.mean()), 4)}


def bake(model, play, n, out, seed=0):
    import torch
    ic = _icwm(); ic.load_state_dict(torch.load(model, map_location="cpu")); ic.eval()
    cx, ccm, cnx, static, info = context(play, n, seed); T = lambda v: torch.as_tensor(v)[None]
    with torch.no_grad():
        co, cg = ic.encode(T(cx), T(ccm), T(cnx), T(static), torch.ones(1, K, dtype=torch.bool))
        b = baked_net(); b.m.load_state_dict(ic.state_dict()); b.bco.copy_(co); b.bcg.copy_(cg)
        ex = torch.as_tensor(static[:, 12] > 0.5)
        info.update(code_norm=round(float(co[0, ex].norm(dim=-1).mean()), 4), injected_obj=round(float(ic.zo(co)[0, ex].norm(dim=-1).mean()), 4),
                    injected_robot=round(float(ic.zg(cg).norm()), 4))
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(b.state_dict(), out)
    print("baked", Path(out).name, "from", Path(model).name, Path(play).name, "seed", seed, json.dumps(info), flush=True)
    return info


def nocontext(model, out):
    import torch
    b = baked_net(); b.m.load_state_dict(torch.load(model, map_location="cpu")); torch.save(b.state_dict(), out)
    print("baked (no context, codes 0)", Path(out).name, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    assert os.environ.get("WM_ARCH") == "icwm", "run with WM_ARCH=icwm"
    if a[0] == "bake":
        bake(a[1], a[2], int(a[3]), a[4], int(a[5]) if len(a) > 5 else 0)
    elif a[0] == "nocontext":
        nocontext(a[1], a[2])
    elif a[0] == "fit":
        res = {Path(p).stem: W3.fit(a[1], p) for p in a[2:]}; print(json.dumps(res), flush=True)
    elif a[0] == "damp":
        import wm_fitdiag as FD
        for p in a[2:]:
            print("icwm", Path(a[1]).name, Path(p).name, json.dumps(FD.damp(a[1], p)), flush=True)
