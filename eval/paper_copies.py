"""The 8 imagined copies for the RSS method figure (user 2026-11-27: method figure with real thumbnails, "go ahead").
Re-runs one layout E episode with the headline filter (_C10g, pnp_ibe as evaluated; same hook point as eval/sep_figB.py) and, at the filter's
first edit while lowering, judges the policy's move and the filter's edit with the filter's own closed-loop imagination (FilterIBE.imagine_cl,
inner nudges at the trust region's radius, as sep_figB does) and keeps each copy's simulator state at the end of its imagined future
(the move, 1 s of the policy, 1 s holding still), whether that copy shows a new failure, and the real state at the decision.
A re-run: imagination draws are seeded by the decision, but the critic's perception draws use the filter's running generator, so counts can
differ from the logged episode (sep_figB's re-run of the same episode: policy 8 of 8, edit 0 of 8).
usage: source scripts/best_filter_env.sh; [HELDOUT_RUN=1 for h* layouts] PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl python eval/paper_copies.py E:140018
       -> results/pnp/paper_figs/copies_E_140018.{npz,json}"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent.parent / "results/pnp/paper_figs"


def main(spec):
    import os
    if os.environ.get("HELDOUT_RUN") == "1":
        import gen_heldout  # noqa: F401  (registers the held-out layouts h00-h49)
    import pnp_ibe as I
    J = I.J
    config, seed = spec.split(":"); seed = int(seed); cap = {}
    edit0 = I.FilterIBE._edit

    def judge_keep(self, A):
        self._inner_D = cap["d"]; k = self.imagine_cl(A); sims = self._cl_sims[self.cur_sim.config]
        start = I.scored_failure(self.cur_sim)
        bad = [bool(any(e[q] and not start[q] for q in e)) for e in (I.scored_failure(s) for s in sims)]
        return k, np.stack([s.data.qpos.copy() for s in sims]), bad

    def edit(self, x, cfg_i, a):
        a0 = np.array(a, np.float32, copy=True); tries = []; cl0 = self.imagine_cl     # every candidate the trust region judges, in order

        def rec(A):
            k = cl0(A); tries.append((np.array(A, np.float32, copy=True), k)); return k
        self.imagine_cl = rec
        try:
            out, res = edit0(self, x, cfg_i, a)
        finally:
            del self.imagine_cl
        if "pol" in cap or not res.get("edited") or getattr(self.cur_ex, "phase", "") != "lower":
            return out, res
        cap["tries_off"] = np.stack([t_[0][:, :3] - a0[:, :3] for t_ in tries]); cap["tries_k"] = np.array([t_[1] for t_ in tries])
        cap["d"] = res["tr_dbest"] / 1000; a_np = np.array(a, np.float32, copy=True); o_np = np.array(out, np.float32, copy=True)   # copies: the caller overwrites a in place
        cap["now"] = self.cur_sim.data.qpos.copy(); cap["pol"] = judge_keep(self, a_np); cap["edit"] = judge_keep(self, o_np)
        cap["a"], cap["out"] = a_np, o_np; cap["info"] = {k: v for k, v in res.items() if isinstance(v, (int, float, bool, str))}
        print("policy", cap["pol"][0], "of 8; edit", cap["edit"][0], "of 8", flush=True)
        return out, res
    I.FilterIBE._edit = edit
    row = J.C1.episode(config, seed, J.C1.Monitor())
    if "pol" not in cap:
        print("no edit while lowering in this re-run", spec); return
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"copies_{config}_{seed}.npz", now=cap["now"], pol_q=cap["pol"][1], pol_bad=cap["pol"][2], edit_q=cap["edit"][1],
             edit_bad=cap["edit"][2], a=cap["a"], out=cap["out"], tries_off=cap["tries_off"], tries_k=cap["tries_k"])
    from rss_analyze import v2
    info = dict(cap["info"], spec=spec, tries_k=cap["tries_k"].tolist(), tries_mm=[round(float(np.linalg.norm(o_[1])) * 1000, 1) for o_ in cap["tries_off"]], k_policy=cap["pol"][0], k_edit=cap["edit"][0], edit_xyz_mm=[round(float(z) * 1000, 1) for z in (cap["out"][:, :3] - cap["a"][:, :3]).mean(0)],
                fail_v2=v2(row), success=bool(row["success"]), edited_chunks=row["chunks_intervened"])
    (OUT / f"copies_{config}_{seed}.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
