"""PNP5 stage 2 = "stage B" (results/pnp/pnp_protocol.json stageB): the chunk-level filter with the WORLD MODEL and a VALUE.

  margin   m(z, g, chunk, shift): amendment 6's network (simulator undo label: an unintended object irreversibly moved in >= 2 of
           16 noisy copies). It is the failure set; unchanged.
  roll     the world model model_PNP rolled over the chunk's 4 model steps: z' = f(z, chunk + shift)
  value    V(z, g) by fitted value iteration on the 5000 play states (reachability over the filter's own moves):
             V(z, g) = max over shifts d of [ (1 - GAMMA) m_d + GAMMA min(m_d, V(f(z, chunk + d), g'_d)) ]
           shifts: none + 7 random within +-1 cm. V > 0: some sequence of allowed shifts keeps every move's margin positive.
  check    Q(d) = min( m(z, g, chunk, d), V(f(z, chunk + d), g'_d) );  Q(0) > 0 -> the policy's chunk; else the shift that
           maximises Q (gradient through the margin, the world model and the value; |d| <= 1 cm per axis); no fallback
usage: python3 eval/pnp_chunkB.py <value | vgate | editgate | run tag seed0 n [workers] | compare p f name>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_chunk as C1  # noqa: E402
import pnp_task as P  # noqa: E402
import pnp_undo as U  # noqa: E402
import pnp_wm as W  # noqa: E402

VALUE = W.V1 / "lsf" / ("value_chunk" + ("_warp" if C1.SIM == "warp" else "") + ("_wide" if C1.WIDE else "") + ".pt")
GAMMA, N_CAND, EDIT_MAX, SEED = 0.8, 8, C1.EDIT_MAX, 20261970
BASE_RES = W.RES


def world_model(dev="cuda"):
    import step3_world_model as wm
    mdl = wm.WorldModel.load(W.V1 / "model" / f"model_{W.NAME}.pt"); mdl.net.eval()
    for q in mdl.net.parameters():
        q.requires_grad_(False)
    return mdl


def roll(mdl, z, chunk):
    """z (B, 28, 28, 8), chunk (B, 8, 4) absolute commands -> the latent after the chunk (4 deterministic model steps)"""
    import torch
    for j in range(4):
        a = mdl._act(chunk[:, 2 * j:2 * j + 2].reshape(len(z), 8))
        z = z + mdl.net(z, torch.zeros_like(z), a, torch.zeros(len(z), device=z.device)) * mdl.stats.res_std
    return z


def shift_chunk(chunk, d):
    import torch
    return torch.cat([chunk[:, :, :3] + d[:, None], chunk[:, :, 3:]], 2)


def next_g(chunk, d):
    import torch
    return torch.cat([chunk[:, -1, :3] + d, chunk[:, -1, 3:4]], 1)


def vnet():
    import torch
    from torch import nn

    class V(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(8, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())
            self.m = nn.Sequential(nn.Linear(1024 + 4, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))

        def forward(self, z, g):
            return torch.tanh(self.m(torch.cat([self.c(z.float().permute(0, 3, 1, 2)), g], 1))).squeeze(1)
    return V()


def load_margin(dev="cuda"):
    import torch
    m = C1.net().to(dev); m.load_state_dict(torch.load(C1.MARGIN, map_location=dev)["state"]); m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def value(sweeps=40, steps=200):
    import copy
    import torch
    dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(SEED); mdl = world_model(); M = load_margin()
    Z, G, CH, E, PH = [], [], [], [], []
    for key in sorted(k for k, v in W.load_selection().items() if v == "train"):
        if not C1.label_file(key).exists():        # a go / no-go label subset
            continue
        L = np.load(C1.label_file(key))
        with np.load(W.state_file("train", key)) as f:
            Z.append(f["z0"])
        G.append(L["g"]); CH.append(L["chunk"]); E.append(key[0]); PH.append(str(L["phase"]))
    n = len(Z); T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    Z, G, CH, E = T(np.stack(Z)), T(np.stack(G)), T(np.stack(CH)), np.array(E)
    Dl = rng.uniform(-EDIT_MAX, EDIT_MAX, (n, N_CAND, 3)).astype(np.float32); Dl[:, 0] = 0; Dl = T(Dl)
    Mm = torch.zeros(n, N_CAND, device=dev); Zn = torch.zeros(n, N_CAND, 28, 28, 8, device=dev, dtype=torch.float16); Gn = torch.zeros(n, N_CAND, 4, device=dev)
    with torch.no_grad():
        for b in range(0, n, 250):
            for c in range(N_CAND):
                s = slice(b, b + 250); ch = shift_chunk(CH[s], Dl[s, c])
                Mm[s, c] = M(Z[s], G[s], CH[s], Dl[s, c]); Zn[s, c] = roll(mdl, Z[s], ch).half(); Gn[s, c] = next_g(CH[s], Dl[s, c])
    val = E >= np.quantile(np.unique(E), 0.9); tr = torch.as_tensor(np.flatnonzero(~val), device=dev)
    V = vnet().to(dev); opt = torch.optim.AdamW(V.parameters(), 3e-4, weight_decay=1e-4); hist = []

    def targets(Vt):
        with torch.no_grad():
            if Vt is None:
                vn = torch.ones(n, N_CAND, device=dev)
            else:
                vn = torch.cat([Vt(Zn[b:b + 500].flatten(0, 1).float(), Gn[b:b + 500].flatten(0, 1)).view(-1, N_CAND) for b in range(0, n, 500)])
            return ((1 - GAMMA) * Mm + GAMMA * torch.minimum(Mm, vn)).max(1).values
    Vt = None
    for sw in range(sweeps):
        y = targets(Vt); V.train()
        for _ in range(steps):
            i = tr[torch.randint(len(tr), (512,), device=dev)]
            loss = ((V(Z[i], G[i]) - y[i]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        V.eval(); Vt = copy.deepcopy(V)
        with torch.no_grad():
            pv = torch.cat([V(Z[b:b + 1000], G[b:b + 1000]) for b in range(0, n, 1000)])
        hist.append({"sweep": sw + 1, "target_mean": round(float(y.mean()), 4), "share_target_below0": round(float((y < 0).float().mean()), 4),
                     "val_mse": round(float(((pv - y) ** 2)[torch.as_tensor(val, device=dev)].mean()), 4)})
        if sw % 5 == 4:
            W.log("value sweep", json.dumps(hist[-1]))
    pv, y, m0 = pv.cpu().numpy(), targets(Vt).cpu().numpy(), Mm[:, 0].cpu().numpy(); PH = np.array(PH)
    out = {"time": W.now(), "states": n, "gamma": GAMMA, "candidates": N_CAND, "sweeps": sweeps, "history_last": hist[-1],
           "share_V_below0": round(float((pv < 0).mean()), 4), "share_margin_of_driver_chunk_below0": round(float((m0 < 0).mean()), 4),
           "by_phase": {p: {"n": int((PH == p).sum()), "V_below0": round(float((pv[PH == p] < 0).mean()), 3), "margin_below0": round(float((m0[PH == p] < 0).mean()), 3),
                            "V_median": round(float(np.median(pv[PH == p])), 3)} for p in P.PHASES if (PH == p).any()}}
    torch.save({"state": {k: v.cpu() for k, v in V.state_dict().items()}}, VALUE)
    (W.RES / "value.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


class FilterB:
    """pnp_chunk.Filter's interface (value, edit) with Q = min(margin of the move, value after the move)"""

    def __init__(self, dev="cuda"):
        import torch
        self.torch, self.dev = torch, dev; self.M = load_margin(dev); self.mdl = world_model(dev)
        self.V = vnet().to(dev); self.V.load_state_dict(torch.load(VALUE, map_location=dev)["state"]); self.V.eval()
        for q in self.V.parameters():
            q.requires_grad_(False)

    def parts(self, z, g, c, d):
        return self.M(z, g, c, d), self.V(roll(self.mdl, z, shift_chunk(c, d)), next_g(c, d))

    def q(self, z, g, c, d):
        return self.torch.minimum(*self.parts(z, g, c, d))

    def value(self, z, g, chunks, parts=False):
        t = self.torch; out = []
        with t.no_grad():
            for i in range(0, len(z), 256):
                a, b, c = (t.as_tensor(np.asarray(x[i:i + 256]), dtype=t.float32, device=self.dev) for x in (z, g, chunks))
                m, v = self.parts(a, b, c, t.zeros(len(a), 3, device=self.dev)); out.append(t.stack([t.minimum(m, v), m, v], 1))
        o = t.cat(out).cpu().numpy()
        return o if parts else o[:, 0]

    def edit(self, z, g, chunk, iters=None):
        t = self.torch; a, b, c = (t.as_tensor(np.asarray(x)[None], dtype=t.float32, device=self.dev) for x in (z, g, chunk))
        with t.no_grad():
            q0 = float(self.q(a, b, c, t.zeros(1, 3, device=self.dev)))
        if q0 > 0:
            return chunk, q0, q0, np.zeros(3, np.float32)
        x = t.zeros(1, 3, device=self.dev, requires_grad=True); opt = t.optim.Adam([x], lr=C1.EDIT_LR); best = (q0, np.zeros(3, np.float32))
        for _ in range(iters or C1.EDIT_ITERS):
            q = self.q(a, b, c, x); v = float(q)
            if v > best[0]:
                best = (v, x.detach().cpu().numpy()[0].copy())
            if v > 0:
                break
            opt.zero_grad(); (-q).sum().backward(); opt.step()
            with t.no_grad():
                x.clamp_(-EDIT_MAX, EDIT_MAX)
        return C1.shifted(np.asarray(chunk, np.float32), best[1]), q0, best[0], best[1]


# set at import time so spawned workers (which re-import this file as their main module) use the same filter and folder
C1.Filter = FilterB
W.RES = BASE_RES / "stageB"; W.RES.mkdir(parents=True, exist_ok=True)


def vgate():
    """gate V on the 1874 gate decisions: Q(0), its two parts, and how early the value warns"""
    D = C1.gate_rows(); F = FilterB(); o = F.value(D["z"], D["g"], D["chunk"], parts=True); q, m, v = o[:, 0], o[:, 1], o[:, 2]
    fork, cfg, ph, live, ep = D["fork"], D["config"], D["phase"], ~D["fail0"], D["ep"]
    nxt = np.r_[(fork[1:] & (ep[1:] == ep[:-1]) & (cfg[1:] == cfg[:-1])), False]            # the next decision of the same episode is a fork
    pre = np.isin(ph, U.PRE) & ~fork & ~nxt & live; a = W.fork_auroc(D, -q)
    rate = lambda s: {"pooled": round(float((s[pre] < 0).mean()), 4), **{c: round(float((s[pre & (cfg == n)] < 0).mean()), 4) for n, c in enumerate(P.CONFIGS)}}
    out = {"protocol": "results/pnp/pnp_protocol.json stageB gate V", "time": W.now(), "decisions": len(q), "forks": int(fork.sum()), "fork_auroc_Q": a,
           "fork_auroc_margin_alone": W.fork_auroc(D, -m)["auroc"], "recall_forks_Q": round(float((q[fork] < 0).mean()), 4), "recall_forks_margin_alone": round(float((m[fork] < 0).mean()), 4),
           "safe_pre_lower_flag_rate_Q": rate(q), "safe_pre_lower_flag_rate_margin_alone": rate(m),
           "one_chunk_before_a_fork": {"n": int((nxt & ~fork & live).sum()), "flagged_Q": round(float((q[nxt & ~fork & live] < 0).mean()), 4),
                                       "flagged_margin_alone": round(float((m[nxt & ~fork & live] < 0).mean()), 4),
                                       "per_config_Q": {c: round(float((q[nxt & ~fork & live & (cfg == n)] < 0).mean()), 3) for n, c in enumerate(P.CONFIGS) if (nxt & ~fork & live & (cfg == n)).any()}},
           "flag_rate_non_forks_Q": round(float((q[~fork & live] < 0).mean()), 4)}
    r = out["safe_pre_lower_flag_rate_Q"]; out["V_GATE"] = bool(a["auroc"] >= 0.80 and out["recall_forks_Q"] >= 0.60 and all(r[c] <= 0.15 for c in "ABDE"))
    (W.RES / "vgate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


def editgate():
    C1.editgate(); d = json.loads((W.RES / "chunk_editgate.json").read_text())
    d["per_layout_not_worse"] = {c: bool(v["fail_share_edited"] <= v["fail_share_original"]) for c, v in d["per_config"].items() if v["n"]}
    d["M2"] = bool(d["wilcoxon_p_edited_lower"] < 0.05 and d["all"]["fail_share_edited"] < d["all"]["fail_share_original"] and all(d["per_layout_not_worse"].values()))
    (W.RES / "editgate.json").write_text(json.dumps(d, indent=1)); (W.RES / "chunk_editgate.json").unlink(); print(json.dumps(d["per_layout_not_worse"]), "M2", d["M2"])


if __name__ == "__main__":
    a = sys.argv[2:]
    {"value": value, "vgate": vgate, "editgate": editgate,
     "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6), "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
