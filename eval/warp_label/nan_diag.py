"""Root-cause the NaN in the N=10 sweep critic (user 2026-11-18). Runs sac_sim2.train unchanged, with instruments patched in from
outside (no edit to the trainer): before every launch, the full world state of each multi-layout env is kept; after every step, the
next states are checked for non-finite values and for extreme object speeds (> 20 m/s linear or > 200 rad/s angular). The first bad
worlds are saved (state before, commands, state after, layout) to results/pnp/vary/state/nan_diag/ for a CPU replay. Also logs, per
1000 updates, the largest object speed seen and the share of worlds above 5 m/s.
usage: (the sweep env) python eval/warp_label/nan_diag.py"""
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import sac_sim2 as S2  # noqa: E402

OUT = S2.J.BASE / "nan_diag"; OUT.mkdir(parents=True, exist_ok=True)
STAT = {"steps": 0, "max_lin": 0.0, "max_ang": 0.0, "fast": 0, "worlds": 0, "saved": 0}
_orig_launch, _orig_step = S2.EnvMulti.launch, S2.step_all


def launch(self, cmds):
    self._pre = {k: v.clone() for k, v in self.T.items()}; self._cmds = cmds.clone()
    return _orig_launch(self, cmds)


def step_all(envs, cm):
    import torch
    X2, EV = _orig_step(envs, cm)
    NO = S2.J.SD.NOBJ; o = X2[..., :NO * 13].reshape(*X2.shape[:2], NO, 13)
    lin = o[..., 7:10].norm(dim=-1).amax(-1); ang = o[..., 10:13].norm(dim=-1).amax(-1)       # (E, COPIES)
    fin = torch.isfinite(X2).all(-1)
    STAT["steps"] += 1; STAT["worlds"] += int(fin.numel())
    good = fin
    if bool(good.any()):
        STAT["max_lin"] = max(STAT["max_lin"], float(lin[good].max())); STAT["max_ang"] = max(STAT["max_ang"], float(ang[good].max()))
    STAT["fast"] += int(((lin > 5.0) & good).sum())
    bad = (~fin) | (lin > 20.0) | (ang > 200.0)
    if bool(bad.any()) and STAT["saved"] < 20:
        off = np.cumsum([0] + [e.n for e in envs]); C = X2.shape[1]
        for r, c in zip(*[t.tolist() for t in torch.nonzero(bad, as_tuple=True)]):
            k = int(np.searchsorted(off, r, side="right") - 1); e = envs[k]; rr = r - off[k]; w = rr * C + c
            cfg = e.configs[rr // e.per]
            np.savez(OUT / f"bad_{STAT['saved']:02d}.npz", **{f"pre_{q}": v[w].detach().cpu().numpy() for q, v in e._pre.items()},
                     cmds=e._cmds[w].detach().cpu().numpy(), post=X2[r, c].detach().cpu().numpy(), config=cfg, finite=bool(fin[r, c]),
                     lin=float(lin[r, c]) if bool(fin[r, c]) else float("nan"), ang=float(ang[r, c]) if bool(fin[r, c]) else float("nan"), step=STAT["steps"])
            print("BAD world", STAT["saved"], "layout", cfg, "finite", bool(fin[r, c]), "lin", float(lin[r, c]), "ang", float(ang[r, c]), "step", STAT["steps"], flush=True)
            STAT["saved"] += 1
            if STAT["saved"] >= 20:
                break
    if STAT["steps"] % 250 == 0:
        print("diag", json.dumps(STAT), flush=True)
    return X2, EV


S2.EnvMulti.launch = launch; S2.step_all = step_all

if __name__ == "__main__":
    S2.train()
