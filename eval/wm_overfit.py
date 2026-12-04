"""Overfit test (pnp_protocol state_filter_v2 wm_topple_diagnosis.overfit_test, user 2026-11-27): can the object-token state world model
learn the onset of a fall at all? ONE change vs wm_c10g (eval/wm_imag.py train, everything else identical): each batch of 256 = 192
uniform play windows + 64 windows from the 1600 real Fig. A trajectories (results/program_b/wm_diag/traj.npz, eval/wm_diag.py record).
usage: source scripts/best_filter_env.sh; PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=chunk python3 eval/wm_overfit.py train [steps]"""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
import wm_imag as WI  # noqa: E402

import os  # noqa: E402
OUT = Path(os.environ.get("WMO_OUT", ROOT / "results/program_b/wm_diag/wm_overfit.pt"))
N_FIGA = int(os.environ.get("WMO_NEW", 64))   # WMO_NEW (2026-11-27 bigger_share): new windows per batch
DATA = Path(os.environ.get("WMO_DATA", ROOT / "results/program_b/wm_diag/traj.npz"))   # WMO_DATA (2026-11-27 lean_data): lean.npz (X, U, cfg)
ADD = os.environ.get("WMO_ADD") == "1"      # WMO_ADD=1 (user 2026-11-27): batch = 256 play + 64 extra instead of 192 + 64


def figa_eps():
    """Fig. A trajectories as wm_imag episodes (seed, config index, per-command states, commands). States were recorded every 2
    commands; windows only read even command indices, so odd entries are filled with the previous state and never used."""
    import pnp_task as P
    import sep_phase as SP
    d = np.load(DATA); X, U = d["X"], d["U"]
    if X.ndim == 4:                                                          # Fig. A grid (NT, NW, 11, DIM), layout B
        X, U = X.reshape(-1, *X.shape[2:]), U.reshape(-1, *U.shape[2:]); cfg = np.full(len(X), P.ALL_CONFIGS.index(SP.CONFIG))
    else:
        cfg = d["cfg"].astype(int)
    eps = []
    for i in range(len(X)):
        s = np.repeat(X[i], 2, axis=0)[:2 * (X.shape[1] - 1) + 1]            # index 2t = state t
        eps.append((-1, int(cfg[i]), s, U[i]))
    return eps


def train(steps):
    import torch
    S, toknet, WMc = WI.arch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); rng = np.random.default_rng(0); NO = S.NO; U = WI.U; B = WI.BATCH
    eps = WI.load_play(); tr = [e for e in eps if e[0] < WI.VAL_FROM]; W = WI.windows(tr, U)
    fa = figa_eps(); Wf = WI.windows(fa, U)
    to = lambda v: torch.as_tensor(v, device=dev)
    x0, cmds, tgt, cfg = (to(v) for v in WI.stack(tr, W, U)); cmds = cmds.float()
    fx0, fcmds, ftgt, fcfg = (to(v) for v in WI.stack(fa, Wf, U)); fcmds = fcmds.float()
    assert torch.allclose(ftgt[:, 0], to(np.stack([fa[i][2][c + 2] for i, c in Wf]))), "Fig. A window targets misaligned"
    net = toknet(8, out_obj=12).to(dev); m = WMc(net); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); t0 = time.time(); nb = B if ADD else B - N_FIGA; B = nb + N_FIGA
    print("play windows", len(W), "extra windows", len(Wf), "from", DATA, "batch", nb, "+", N_FIGA, "device", dev, flush=True)
    for it in range(steps):
        b = to(rng.integers(len(W), size=nb)); bf = to(rng.integers(len(Wf), size=N_FIGA))
        x = torch.cat([x0[b], fx0[bf]]).clone(); cf = torch.cat([cfg[b], fcfg[bf]]); cm = torch.cat([cmds[b], fcmds[bf]]); tg = torch.cat([tgt[b], ftgt[bf]])
        ex = net.st[cf][..., 5]
        xo = x[:, :NO * 13].view(B, NO, 13); xo[..., :3] += torch.randn_like(xo[..., :3]) * 0.0005; xo[..., 7:13] += torch.randn_like(xo[..., 7:13]) * 0.01
        loss = 0.0
        for u in range(U):
            x = m.step(x, cf, cm[:, 2 * u:2 * u + 2]); loss = loss + S.state_err(x, tg[:, u], ex).mean() * (1.0 if u == 0 else 0.5)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 2000 == 0 or it == steps - 1:
            print("step", it, "loss", round(float(loss), 4), "wall_s", round(time.time() - t0), flush=True)
    torch.save(net.state_dict(), OUT); print("saved", OUT, "wall_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        train(int(a[1]) if len(a) > 1 else 20000)
