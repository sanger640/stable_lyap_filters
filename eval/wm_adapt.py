"""World-model learner (a), adaptation test (pnp_protocol state_filter_v2.wm_gso.wm_learner.test). Fine-tune a START model (wm_v3.pt
or the Reptile meta start) on ONE site layout with a budget of on-site episodes and steps, wm_site.finetune's recipe otherwise unchanged
(AdamW 3e-4, cosine over the steps, v3's loss and input noise, batch 256 play + 128 bundle windows; task-only: all 384 from play).
  adapt <layout> <start.pt> <out.pt> <episodes> <steps> [task]
      episodes = the first n recorded task episodes of the layout (seeds 300000 + i) and the bundles recorded in them
usage: PNP_NOBJ=8 PNP_VARY=1 SITE_LAYOUT=k03 python3 eval/wm_adapt.py adapt k03 results/program_b/wm_gso/learner/wm_meta.pt out.pt 10 2000"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_site as WS  # noqa: E402  (registers the layout from SITE_LAYOUT; OUT)


def adapt(config, start, out, n_eps, steps, task=False):
    import torch
    import wm_v2 as V
    import wm_v3 as W3
    import wm_meta as MT
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    d = np.load(WS.OUT / f"{config}_play.npz"); st = d["ep_start"]; order = np.argsort(d["seed"])[:n_eps]; keep = set(int(d["seed"][e]) for e in order)
    eps = [(int(d["seed"][e]), d["static"], d["s"][st[e] + e:st[e + 1] + e + 1], d["a"][st[e]:st[e + 1]]) for e in sorted(order)]
    to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    P0 = [to(v) for v in V.play_windows(eps)]; N0 = None
    if not task:
        b = np.load(WS.OUT / f"{config}_bundles.npz"); sel = np.isin(b["scene"].astype(int), list(keep))
        if sel.sum() == 0:
            task = True
        else:
            tmp = Path(out).with_suffix(".bundles.npz"); Path(out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(tmp, X=b["X"][sel], U=b["U"][sel], S=b["S"][sel]); N0 = [to(v) for v in V.bundle_windows(str(tmp))]; tmp.unlink()
    nt = W3.net().to(dev); nt.load_state_dict(torch.load(start, map_location=dev)); m = W3.WMv3(nt)
    opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    t0 = time.time(); B = V.B_PLAY + V.B_NEW
    print("adapt", config, "from", Path(start).name, "episodes", len(eps), "play windows", len(P0[0]), "bundle windows", 0 if N0 is None else len(N0[0]),
          "task-only" if task else "", "steps", steps, flush=True)
    for it in range(steps):
        if task:
            b0 = torch.as_tensor(rng.integers(len(P0[0]), size=B), device=dev); x, cm, tg, s_ = (p[b0] for p in P0)
        else:
            b0 = torch.as_tensor(rng.integers(len(P0[0]), size=V.B_PLAY), device=dev); b1 = torch.as_tensor(rng.integers(len(N0[0]), size=V.B_NEW), device=dev)
            x, cm, tg, s_ = (torch.cat([p[b0], n_[b1]]) for p, n_ in zip(P0, N0))
        loss, lo, lh = MT.v3_loss(m, x, cm, tg, s_)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 1000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(lo, 4), "hand", round(lh, 4), "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "adapt":
        adapt(a[1], a[2], a[3], int(a[4]), int(a[5]), len(a) > 6 and a[6] == "task")
