"""Plain-model control for the in-context world model v1 (pnp_protocol state_filter_v2.wm_gso.in_context_wm, 'plain-model control';
user 2026-12-03 "yes set it up, show me the design first"). Question: is the v1 result with its context zeroed (R 0.64 inside C10g) simply
what v3 becomes when trained on the 1,000 generated scenes, or did training WITH a context branch shape the body?
Exactly wm_icwm.train (same v3 start, data, sampling and rng stream, loss, AdamW 3e-4 cosine, 279,932 steps, checkpoints), with one change:
the context encoder returns zero codes and the injection layers zo / zg are frozen at zero, so the network is plain v3 throughout
(the context batches are still drawn so the target windows match v1's stream). The saved file has v1's layout, so the same
'wm_icwm_bake.py nocontext' conversion and filter harness as the context-zeroed arm apply unchanged.
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm_plain.py train results/program_b/wm_gso/icwm_plain/wm_plain.pt 279932 69983"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm as IC  # noqa: E402

_build0 = IC.build


def build_plain(d=128, layers=4):
    import torch
    net = _build0(d, layers)
    for z in (net.zo, net.zg):
        for p in z.parameters():
            p.requires_grad_(False)                                   # stays exactly zero (no gradient, so AdamW skips it)

    def encode(cx, ccm, cnx, cst, cmask):
        Gc = cx.shape[0]
        return torch.zeros(Gc, IC.NO, IC.DC, device=cx.device), torch.zeros(Gc, IC.DC, device=cx.device)
    net.encode = encode
    return net


IC.build = build_plain

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        IC.train(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 0)
