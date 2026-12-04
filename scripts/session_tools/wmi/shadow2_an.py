import json, sys, numpy as np
D = "/home/corey/wksp/stable_lyap_filters/results/pnp/vary/state/rollouts/"
for tag in sys.argv[1:]:
    try:
        rows = [ch for l in open(D + tag + ".jsonl") for c in json.loads(l)["log"] for ch in c["checks"]]
    except FileNotFoundError:
        continue
    print("==", tag)
    for mv in ("pol", "app"):
        R = [r for r in rows if f"q_{mv}_wm_cl" in r]
        if not R: continue
        g = lambda k: np.array([r[f"q_{mv}_{k}"] for r in R])
        wcl, scl, wol, sol = g("wm_cl"), g("sim_cl"), g("wm_ol"), g("sim_ol")
        fs = lambda w, s: f"{int(((w == 0) & (s > 0)).sum())}/{int((w == 0).sum())} ({((w == 0) & (s > 0)).sum() / max((w == 0).sum(), 1):.0%})"
        ag = lambda w, s: f"{((w > 0) == (s > 0)).mean():.0%}"
        V = [r for r in R if f"q_{mv}_V_wm" in r]
        vw = np.array([r[f"q_{mv}_V_wm"] for r in V]); vs = np.array([r[f"q_{mv}_V_sim"] for r in V]); vg = np.array([r[f"q_{mv}_Vgap"] for r in V])
        nw = np.array([r[f"q_{mv}_nudge_wm"] for r in V]); ns = np.array([r[f"q_{mv}_nudge_sim"] for r in V])
        print(f"  {'policy move' if mv == 'pol' else 'applied edit'} (n={len(R)}): false-safe closed loop {fs(wcl, scl)}, open loop {fs(wol, sol)} | agree on 'any copy fails' closed {ag(wcl, scl)}, open {ag(wol, sol)}")
        print(f"    critic V inside imagination: on WM copies {vw.mean():.2f}, on simulator copies {vs.mean():.2f}, mean paired gap {vg.mean():.2f}; WM > sim on {np.mean(vw > vs):.0%}; nudge mm WM {nw.mean():.1f} vs sim {ns.mean():.1f}")
        print(f"    mean copies failing: WM closed {wcl.mean():.1f} open {wol.mean():.1f} | sim closed {scl.mean():.1f} open {sol.mean():.1f}")
