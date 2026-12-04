"""Contact features trained from the start (pnp_protocol state_filter_v2.wm_gso.contact_features 'from-scratch run'; user 2026-12-04
"go ahead with the from-scratch contact run tonight"). The fine-tuned contact arm (20k steps from the converged 0.64 model) did not move
scanned objects (0.390 vs control 0.388), but every 20k-step fine-tune also lost catches vs the untrained model, so fine-tuning may be
unable to re-learn from a new input. Here the contact features are present for the WHOLE v1 recipe.
One change vs v1 (wm_icwm.train: warm start wm_v3.pt, context branch, 1,000 scenes, G scenes / step, v3 loss + input noise, AdamW 3e-4
cosine, 279,932 steps, checkpoints every 69,983, seed 0): the object token gets + cf(contact_feats(...)), the 21 per-object contact
numbers of wm_points.contact_feats (posed 128 convex-hull points: support margins in 8 directions, COM height, height above table,
nearest neighbour distance / offset / touched height / soft count, the same for the 9 gripper points), cf = 21 -> 128 -> d with the last
layer zero-initialised (the start is v3 exactly). The contact term enters through a forward hook on base.eo, so wm_v3.pt loads unchanged.
Readout as the contact arm: context-zeroed (codes 0, as wm_icwm_bake nocontext), wm_points.fit per-object recall, next to v1's own
checkpoints (icwm_scale/fits_v1.txt; v1 final = points_wm/fit_start.json).
  train <out.pt> <steps> [every]       fit <model.pt> <out.json>
usage: PNP_NOBJ=8 PNP_VARY=1 python3 eval/wm_icwm_contact.py train results/program_b/wm_gso/icwm_contact/wm.pt 279932 69983"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_icwm as IC  # noqa: E402
import wm_points as WP  # noqa: E402

_build0, _Data0 = IC.build, IC.Data


def build_c(d=128, layers=4):
    import torch
    from torch import nn
    net = _build0(d, layers); b = net.base
    net.cf = nn.Sequential(nn.Linear(WP.NCF, 128), nn.ReLU(), nn.Linear(128, d)); nn.init.zeros_(net.cf[2].weight); nn.init.zeros_(net.cf[2].bias)
    net._cadd = None
    b.eo.register_forward_hook(lambda mod, inp, out: out + net._cadd if net._cadd is not None else out)
    fwd0 = net.forward

    def forward(x, st, cmd2):
        B = len(x); pb = st[..., 13:].reshape(B, IC.NO, WP.NP_, 3)
        net._cadd = net.cf(WP.contact_feats(x, st[..., :13], pb))
        try:
            return fwd0(x, st[..., :13], cmd2)
        finally:
            net._cadd = None
    net.forward = forward
    return net


class DataC(_Data0):
    """v1's data with each scene's 128 hull points per object appended to its descriptor table (8, 13 + 384)"""

    def __init__(self, maxsc=None):
        super().__init__(maxsc)
        self.ST = np.concatenate([self.ST, WP._pts_for(self.names, self.ST, "contact", 11)], -1).astype(np.float32)


IC.build, IC.Data = build_c, DataC


def fit(model, out):
    import torch

    def nc(arm):
        net = build_c(); net.load_state_dict(torch.load(model, map_location="cpu"))
        net.co = torch.zeros(1, IC.NO, IC.DC); net.cg = torch.zeros(1, IC.DC)        # context switched off: codes 0 (wm_icwm_bake nocontext)
        return net
    WP.build = nc
    WP.fit("contact", "start", out)                                                    # 'start': no reload (loaded above), real points
    import json
    r = json.load(open(out)); r["model"] = str(model); r["arm"] = "contact from scratch (context zeroed)"; json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        IC.train(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 0)
    elif a[0] == "fit":
        fit(a[1], a[2])
