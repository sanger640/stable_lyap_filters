"""Site specialisation, TASK-ONLY arm (pnp_protocol state_filter_v2.wm_gso.site_specialisation.task_only_arm; user 2026-12-01:
"yes go with (a) first and add the task-only arm"). Question: how much of the specialisation gain survives when the on-site data is
only what a real robot could record, i.e. its own task episodes, with no near-miss bundles (those need simulator resets)?
One change vs wm_site.finetune: the data. Same warm start (wm_v3.pt), loop, loss, optimiser, input noise, steps; the whole batch
(B_PLAY + B_NEW = 384 windows) is drawn from the layout's recorded task episodes (<layout>_play.npz, seeds 300000-300179).
  finetune <layout> <out.pt> <steps>
usage: PNP_NOBJ=8 PNP_VARY=1 SITE_LAYOUT=k03 python3 eval/wm_site_task.py finetune k03 results/program_b/wm_gso/site/wm_site_k03_task.pt 20000"""
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wm_site as WS  # noqa: E402  (registers the layout from SITE_LAYOUT; OUT)


def finetune(config, out, steps):
    import torch
    import wm_v2 as V
    import wm_v3 as W3
    dev = os.environ.get("WM_DEV", "cuda"); torch.manual_seed(0); rng = np.random.default_rng(0)
    d = np.load(WS.OUT / f"{config}_play.npz"); st = d["ep_start"]
    eps = [(int(d["seed"][e]), d["static"], d["s"][st[e] + e:st[e + 1] + e + 1], d["a"][st[e]:st[e + 1]]) for e in range(len(st) - 1)]
    to = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=dev)
    P0 = [to(v) for v in V.play_windows(eps)]
    nt = W3.net().to(dev); nt.load_state_dict(torch.load(W3.V.OUT / "wm_v3.pt", map_location=dev)); m = W3.WMv3(nt)
    opt = torch.optim.AdamW(nt.parameters(), 3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time(); B = V.B_PLAY + V.B_NEW; NO, D1 = W3.NO, W3.D1
    print("site finetune TASK-ONLY", config, "play windows", len(P0[0]), "bundle windows 0", "from wm_v3.pt", flush=True)
    for it in range(steps):
        b0 = torch.as_tensor(rng.integers(len(P0[0]), size=B), device=dev)
        x, cm, tg, s_ = (p[b0] for p in P0); x = x.clone(); ex = s_[..., 12]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        x[:, D1:D1 + 3] += torch.randn_like(x[:, D1:D1 + 3]) * 0.0005; x[:, D1 + 7:D1 + 10] += torch.randn_like(x[:, D1 + 7:D1 + 10]) * 0.01
        lo = lh = 0.0
        for u in range(V.U):
            x = m.step(x, s_, cm[:, 2 * u:2 * u + 2]); w = 1.0 if u == 0 else 0.5
            lo = lo + V.state_err(x, tg[:, u], ex).mean() * w; lh = lh + W3.hand_err(x, tg[:, u]).mean() * w
        loss = lo + lh
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(nt.parameters(), 1.0); opt.step(); sch.step()
        if it % 1000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "objects", round(float(lo), 4), "hand", round(float(lh), 4), "wall_s", round(time.time() - t0), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True); torch.save(nt.state_dict(), out); print("saved", out, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "finetune":
        finetune(a[1], a[2], int(a[3]))
