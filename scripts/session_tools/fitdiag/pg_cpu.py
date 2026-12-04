import os, sys, time, numpy as np, torch
os.environ["WM_ARCH"] = "pg"; sys.path.insert(0, "eval")
import wm_d3 as D, wm_v2 as V, wm_v3 as W3
d = np.load(V.OUT / "trainsub3k.npz"); X, Uc, S_ = d["X"], d["U"], d["S"]; idx = np.arange(0, 3072, 96)
t = lambda a: torch.as_tensor(np.asarray(a, np.float32))
x0, cm, tg, st = t(X[idx, 0]), t(Uc[idx, :8]), t(X[idx, 1:5]), t(S_[idx])
nt = D.build(); m = W3.WMv3(nt); print("params", sum(p.numel() for p in nt.parameters()))
N, E = nt.graph(x0, st, cm[:, :2])
print({k: tuple(v.shape) for k, v in N.items()}); print({k: len(v[0]) for k, v in E.items()})
sd = E["pj"][2][:, 0] * 0.02; print("contact sdf mm: min/median/max", (sd.min()*1000).item(), (sd.median()*1000).item(), (sd.max()*1000).item())
print("objects per sample", (st[..., 12] > 0.5).sum(1).float().mean().item(), "point heights < 2cm share", ((N["p"][:, 9] * 0.02) < 0.02).float().mean().item())
t0 = time.time(); x = x0.clone(); loss = 0
for u in range(4):
    x = m.step(x, st, cm[:, 2*u:2*u+2]); loss = loss + V.state_err(x, tg[:, u], st[..., 12]).mean() + W3.hand_err(x, tg[:, u]).mean()
loss.backward(); print("loss", loss.item(), "grad finite", all(torch.isfinite(p.grad).all().item() for p in nt.parameters() if p.grad is not None), "cpu s", round(time.time()-t0, 2))
