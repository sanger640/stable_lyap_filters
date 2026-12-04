"""memory probe for wmi_collect (OOM 2026-11-29 14:39): in-process episodes, RSS + container sizes after each"""
import os, sys, gc, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["A2_TAG"] = "leak_probe"
import wmi_collect as WC
J = WC.R.J; C1 = WC.R.I.J.C1
def rss(): return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**30
M = C1.Monitor(); CF = ["c000", "c001", "c002", "c003", "c000"]
for i, e in enumerate(range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2]))):
    cfg = CF[i % len(CF)]; C1.episode(cfg, e, M); gc.collect()
    f = M if isinstance(M, WC.FilterCollect) else getattr(M, "filter", M)
    sizes = {k: (len(v) if hasattr(v, "__len__") else "") for k, v in vars(f).items() if hasattr(v, "__len__") and not isinstance(v, (str, bytes))}
    print(cfg, e, "rss GB", round(rss(), 2), "REC trajs", len(WC.REC["trajs"]), "monitor", type(M).__name__, sizes, flush=True)
