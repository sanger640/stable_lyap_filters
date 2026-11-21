"""Learned task policy by behaviour cloning (user 2026-11-20, RSS plan experiment 2; design OK'd 2026-11-20): the policy the filter must
protect zero-shot, learned from the scripted expert's demonstrations (eval/bc_collect.py).
  input   privileged state (sdata.state, PNP_NOBJ = 8 slots), plus the task: target spot xy (sim.T) and the layout (one-hot over the
          demo layouts). The goal is part of the task, as for any goal-conditioned policy; the expert reads it from perceived neighbours.
  output  16 commands like the expert: xyz targets as offsets from the current hand target, gripper (open / close), and a done flag;
          the first 8 are executed, re-planned every 0.8 s
  model   MLP (3 x 512) predicting the whole chunk at once; L1 on offsets (in cm), cross-entropy on gripper and done
  data    successful demo episodes only, all demo layouts; 10% of episodes held out for validation
Same interface as pnp_task.Expert (plan / phase / state / clone / executed), so the filter's imagination runs it as it runs the expert.
It is deterministic: imagined copies differ only by execution noise (the expert's copies also differ by a perception draw).
usage: python eval/pnp_bc.py train <demos.npz> <out.pt>
       PNP_BC=<out.pt> PNP_NOBJ=8 <the usual pnp_ibe env> python eval/pnp_bc.py run|compare ...   (patches pnp_ibe, then runs as it)"""
import os
from pathlib import Path
import sys

import numpy as np
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
H, CM = 16, 0.01


class Net(t.nn.Module):
    def __init__(self, din, w=512):
        super().__init__()
        self.f = t.nn.Sequential(t.nn.Linear(din, w), t.nn.ReLU(), t.nn.Linear(w, w), t.nn.ReLU(), t.nn.Linear(w, w), t.nn.ReLU(), t.nn.Linear(w, H * 4 + 1))
        self.register_buffer("mu", t.zeros(din)); self.register_buffer("sd", t.ones(din))

    def forward(self, x):
        y = self.f((x - self.mu) / self.sd)
        return y[:, :H * 3].view(-1, H, 3), y[:, H * 3:H * 4], y[:, -1]


def features(S, goal, lay, nlay):
    oh = np.zeros((len(S), nlay), np.float32); oh[np.arange(len(S)), lay] = 1
    return np.concatenate([S, goal, oh], 1).astype(np.float32)


def goals(D):
    """target spot xy per row, recomputed by resetting each demo episode (reset is deterministic in config and seed)"""
    import pnp_task as P
    import pnp_wm as W
    cfgs = D["configs"]; out = np.zeros((len(D["ep"]), 2), np.float32); cache = {}
    for i, (c, e) in enumerate(zip(D["config"], D["ep"])):
        key = (int(c), int(e))
        if key not in cache:
            sim = W.cpu_sim(str(cfgs[c])); sim.reset(int(e)); cache[key] = np.asarray(sim.T[:2], np.float32)
        out[i] = cache[key]
    return out


def train(src, dst, epochs=int(os.environ.get("BC_EPOCHS", 60))):
    D = dict(np.load(src)); ok = D["ep_success"]
    lays = sorted(set(D["config"][ok].tolist())); lay = np.array([lays.index(c) for c in D["config"]])
    G = goals(D); X = features(D["S"], G, lay, len(lays))
    tgt = D["S"][:, -4:-1]; Y = (D["plan"][:, :, :3] - tgt[:, None]) / CM; Gr = (D["plan"][:, :, 3] > 0).astype(np.float32); Dn = (D["phase"] == 7).astype(np.float32)
    eps = np.unique(D["ep"] * 100 + D["config"]); rng = np.random.default_rng(20261120); val_eps = set(rng.choice(eps, len(eps) // 10, replace=False).tolist())
    isval = np.array([e * 100 + c in val_eps for e, c in zip(D["ep"], D["config"])]); tr, va = ok & ~isval, ok & isval
    dev = "cuda" if t.cuda.is_available() else "cpu"; net = Net(X.shape[1]).to(dev)
    net.mu.copy_(t.as_tensor(X[tr].mean(0))); net.sd.copy_(t.as_tensor(np.maximum(X[tr].std(0), 1e-3)))
    T = lambda a, m: t.as_tensor(a[m], device=dev)  # noqa: E731
    xt, yt, gt, dt = T(X, tr), T(Y, tr), T(Gr, tr), T(Dn, tr); xv, yv, gv, dv = T(X, va), T(Y, va), T(Gr, va), T(Dn, va)
    opt = t.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = t.nn.functional.binary_cross_entropy_with_logits; best = (1e9, None)
    for ep in range(epochs):
        net.train(); perm = t.randperm(len(xt), device=dev)
        for i in range(0, len(xt), 256):
            j = perm[i:i + 256]; p, g, d = net(xt[j]); loss = (p - yt[j]).abs().mean() + bce(g, gt[j]) + bce(d, dt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        with t.no_grad():
            p, g, d = net(xv); l1 = float((p - yv).abs().mean()); gacc = float(((g > 0) == (gv > 0.5)).float().mean()); dacc = float(((d > 0) == (dv > 0.5)).float().mean())
            first8 = float((p[:, :8] - yv[:, :8]).norm(dim=2).mean()) * 10
        if best[1] is None or l1 < best[0]:
            best = (l1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"epoch {ep} val L1 {l1:.3f} cm, first-8 position error {first8:.2f} mm, gripper acc {gacc:.4f}, done acc {dacc:.4f}", flush=True)
    t.save({"state": best[1], "din": X.shape[1], "layouts": [str(D["configs"][c]) for c in lays]}, dst)
    print(f"train rows {int(tr.sum())}, val rows {int(va.sum())}, layouts {[str(D['configs'][c]) for c in lays]} -> {dst}", flush=True)


_NET = {}


def _load(path):
    if path not in _NET:
        ck = t.load(path, map_location="cpu"); net = Net(ck["din"]); net.load_state_dict(ck["state"]); net.eval(); t.set_num_threads(1)
        _NET[path] = (net, ck["layouts"])
    return _NET[path]


class BCPolicy:
    """drop-in for pnp_task.Expert: plan(sim) -> (16, 4) commands; phase is 'done' once the done head fires"""

    def __init__(self, sim, ep_seed, *a, **k):
        import pnp_sdata as SD
        self.SD = SD; self.net, lays = _load(os.environ["PNP_BC"]); self.lay = lays.index(sim.config); self.nlay = len(lays)
        self.phase = "approach"

    def state(self):
        return self.phase

    def clone(self, state, rng):
        import copy
        ex = copy.copy(self); ex.phase = state
        return ex

    def plan(self, sim):
        S = self.SD.state(sim); x = features(S[None], np.asarray(sim.T[:2], np.float32)[None], np.array([self.lay]), self.nlay)
        with t.no_grad():
            p, g, d = self.net(t.as_tensor(x))
        xyz = S[-4:-1] + p[0].numpy() * CM; grip = np.where(g[0].numpy() > 0, 1.0, -1.0)
        self.phase = "done" if float(d[0]) > 0 else "bc"
        return np.c_[xyz, grip].astype(np.float32)

    def executed(self, chunk):
        pass


if "PNP_BC" in os.environ:
    import pnp_ibe as I
    I.P.Expert = BCPolicy
    I.V2.TAG = I.V2.TAG + "_bc" + Path(os.environ["PNP_BC"]).stem; I.J.TAG = I.V2.TAG

if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3])
    else:
        import pnp_ibe as I
        a = sys.argv[2:]
        {"run": lambda: I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: I.J.C1.compare(*a)}[sys.argv[1]]()
