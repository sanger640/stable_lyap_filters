"""why the label and the truth disagree in layout A: same failure definition (P.failure after chunk + hold, no undo), two error models, 32 copies each:
  truth  = the stored fork truth (the expert RE-PLANS the chunk from a fresh perception draw; world unchanged)
  shift  = the labels' model (the recorded chunk is kept; every object is moved by a perception draw)"""
import sys; sys.path.insert(0, 'eval')
import numpy as np, pnp_task as P, pnp_wm as W

def job(args):
    import uncertainty_monitor_dev as um, lookahead_check as la
    e, config = args; sim = W.cpu_sim(config); S = dict(np.load(W.run_file("gate", e, config))); snippets = np.load(um.BENCH)["snippets"]; out = []
    for i in range(len(S["chunk_index"])):
        if str(S["phase"][i]) != "lower" or bool(S["fail0"][i]):
            continue
        rng = np.random.default_rng([99, P.CONFIGS.index(config), int(e), i]); plan = S["plan16"][i].astype(np.float32); bad = 0
        for c in range(32):
            W.restore_rec(sim, S, i); W.perception_shift(sim, np.random.default_rng(int(rng.integers(2 ** 31)))); nz = snippets[rng.integers(len(snippets))] * W.NOISE
            for j in range(8):
                a = plan[1 + j].copy(); a[:3] -= nz[j]; sim.execute(a)
            for _ in range(P.HOLD):
                sim.execute(P.hold_action(sim))
            bad += P.failure(sim)[0]
        out.append((e, config, i, bad / 32))
    return out

if __name__ == "__main__":
    from scipy.stats import spearmanr
    res = [r for rr in W.pool_map(job, [(e, c) for e, c, _ in W.episodes("gate")], 30, 50, "errmodel") for r in rr]
    D = W.decisions("gate"); idx = {(int(e), P.CONFIGS[c], int(i)): n for n, (e, c, i) in enumerate(zip(D["ep"], D["config"], D["i"]))}
    t = np.array([D["bad"][idx[(e, c, i)]] / 32 for e, c, i, _ in res]); s = np.array([r[3] for r in res]); cf = np.array([r[1] for r in res])
    print("lowering decisions", len(res), "| pooled Spearman(truth, world-shift model) %.3f | mean failing share truth %.3f, world-shift %.3f" % (spearmanr(t, s).correlation, t.mean(), s.mean()))
    for c in P.CONFIGS:
        k = cf == c; print(c, "n", int(k.sum()), "Spearman %.2f" % spearmanr(t[k], s[k]).correlation, "| mean failing share: truth %.3f, world-shift %.3f" % (t[k].mean(), s[k].mean()))
