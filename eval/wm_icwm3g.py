"""In-context world model v3, 'no-op empty context' fix (pnp_protocol state_filter_v2.wm_gso.in_context_wm_v3 'no-op fix'; user
2026-12-03 "yes do the no-op fix retrain now"). Arm A / B (wm_icwm3) added the context through layers WITH biases (zo, zg, and the
retrieval v / o), so an empty context (codes 0, tokens 0) still shifted every token by a learned constant: empty != the start, and
the C1 / C2 bars (matched vs empty / shuffled) were measured against the wrong reference.
Only change: zo, zg, v, o are bias-free (zo, zg, o zero-initialised as before; v keeps its default weight init). Codes 0 and context
tokens 0 -> every added term is exactly 0 -> the model IS the frozen start (exact no-op; checked by `check`). Same data, steps, dropout,
loss, neighbours, arms (ICWM3_CTX=task | probe) as wm_icwm3; screen = matched vs the start (none_nom), not vs empty.
  train <out.pt>   evalb <out.json> <arm.pt>...   check <arm.pt>   (check: max |empty - start| on held-out windows, must be 0)
usage: PNP_NOBJ=8 PNP_VARY=1 ICWM3_STEPS=20000 python3 eval/wm_icwm3g.py train results/program_b/wm_gso/icwm3g/armA/retrieval_nom.pt"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm3 as M  # noqa: E402  (applies the probe-context patches when ICWM3_CTX=probe)

B, I2, IC = M.B, M.I2, M.IC
_build3_0 = M.build3


def build3g(arch, hidden, d=128):
    from torch import nn
    net = _build3_0(arch, hidden, d); ic = net.ic
    ic.zo = nn.Linear(ic.zo.in_features, ic.zo.out_features, bias=False); ic.zg = nn.Linear(ic.zg.in_features, ic.zg.out_features, bias=False)
    for z in (ic.zo, ic.zg):
        nn.init.zeros_(z.weight)
    if arch == "retrieval":
        net.v = nn.Linear(d, d, bias=False); net.o = nn.Linear(d, d, bias=False); nn.init.zeros_(net.o.weight)
    return net


M.build3 = build3g                                                                       # wm_icwm3.train builds through M.build3
I2.build2 = build3g                                                                      # evalb builds arms through I2.build2


def check(path):
    """empty context vs no context on a few held-out windows: must be exactly equal"""
    import numpy as np
    import torch
    dev = os.environ.get("WM_DEV", "cuda"); net = build3g("retrieval", 0).to(dev); net.load_state_dict(torch.load(path, map_location=dev)); net.eval()
    D = B.DataB(None).use("nom"); to = lambda v: torch.as_tensor(np.asarray(v), device=dev); rng = np.random.default_rng(0)
    S, A, ST = to(D.S), to(D.A), to(D.ST); j = len(D.eps) - 1; ci, cm_, prow = D.sample(rng, [j])[:3]
    p = to(D.pw[prow]); x = S[p[:, 0]]; cmd = torch.stack([A[p[:, 1]], A[p[:, 1] + 1]], 1); st = ST[p[:, 2]]
    with torch.no_grad():
        net.ctx = None; o0, h0 = net(x, st, cmd)
        net.ctx = B._empty(net, 1, 64, dev); o1, h1 = net(x, st, cmd); net.ctx = None
    dm = max(float((o0 - o1).abs().max()), float((h0 - h1).abs().max()))
    print("NOOP_CHECK windows", len(x), "max |empty - start|", dm, "OK" if dm == 0.0 else "FAIL", flush=True)
    return dm


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        M.train(a[1])
    elif a[0] == "evalb":
        B.evalb(a[1], a[2:])
    elif a[0] == "check":
        check(a[1])
