"""Fig. B for RSS (approved 2026-11-22; user 2026-11-23 "do fig b"): the boundary in a real scene and what the filter does about it.
Re-runs one layout E episode with the headline filter (_C10g, pnp_ibe as evaluated) and, at the filter's first edit while lowering, sweeps a
constant offset added to the policy's next two 0.1 s commands (the filter's own edit space) over a 2-D plane:
  K(offset)  how many of the 8 imagined copies go wrong, judged exactly as the filter's trust region judges an edit (closed-loop imagination,
             FilterIBE.imagine_cl, inner nudges at the radius of the step it took, tr_dbest): the empirical boundary is K = 4
  Q(offset)  the critic's worst-case Q over the same 8 perceived states the filter used; it flags where Q <= 0.9 V (the bar)
  arrow      from the policy's move (0, 0) to the filter's actual edit (mean of its two per-command offsets, projected onto the plane)
Planes (both contain the edit): "xy" (dx, dy at the edit's dz) and "hz" (along the edit's horizontal direction, and up / down).
usage: source scripts/best_filter_env.sh; PNP_ARM=chunk PNP_NOBJ=8 JF_SUFFIX=_C10g MUJOCO_GL=egl python eval/sep_figB.py run E:140018
       python eval/sep_figB.py plot"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path("results/pnp/sep_phase")
R_MM, N = 40.0, 21


def run(spec):
    import pnp_ibe as I
    J, P = I.J, I.P
    t = I.t if hasattr(I, "t") else __import__("torch")
    config, seed = spec.split(":"); seed = int(seed); cap = {}
    perceive0 = J.perceive

    def perceive(*a, **k):
        r = perceive0(*a, **k); cap.setdefault("xs_list", []).append(r); return r
    J.perceive = perceive
    edit0 = I.FilterIBE._edit

    def edit(self, x, cfg_i, a):
        cap["xs_list"] = []
        out, res = edit0(self, x, cfg_i, a)
        if "grid" in cap or not res.get("edited") or getattr(self.cur_ex, "phase", "") != "lower":
            return out, res
        a_np = np.asarray(a, np.float32); e = (np.asarray(out, np.float32)[:, :3] - a_np[:, :3]).mean(0)
        xs = cap["xs_list"][0]; cfg = t.full((J.NOISE_N,), int(cfg_i), device=self.dev)

        def q_of(off):
            A = a_np.copy(); A[:, :3] += off
            with t.no_grad():
                return float(self.V.q(xs, cfg, I.V2.d_policy(xs, t.as_tensor(A, device=self.dev)[None].expand(J.NOISE_N, -1, -1))).min())
        h = e[:2] / max(np.linalg.norm(e[:2]), 1e-9)
        planes = {"xy": (np.array([1, 0, 0.]), np.array([0, 1, 0.]), np.array([0, 0, e[2]])), "hz": (np.array([h[0], h[1], 0.]), np.array([0, 0, 1.]), np.zeros(3))}
        self._inner_D = res["tr_dbest"] / 1000

        def judge(A):
            self._inner_D = res["tr_dbest"] / 1000; return self.imagine_cl(A)
        g = np.linspace(-R_MM, R_MM, N) / 1000; grid = {}
        for name, (u, v, c0) in planes.items():
            K = np.zeros((N, N), int); Q = np.zeros((N, N))
            for i, du in enumerate(g):
                for j, dv in enumerate(g):
                    off = (c0 + du * u + dv * v).astype(np.float32); A = a_np.copy(); A[:, :3] += off
                    K[i, j] = judge(A); Q[i, j] = q_of(off)
            grid[name] = {"K": K, "Q": Q, "u": u, "v": v, "c0": c0, "edit": np.array([e @ u, e @ v])}
            print(name, "done", flush=True)
        cap["grid"] = grid; cap["info"] = {k: v for k, v in res.items() if isinstance(v, (int, float, bool, str))}
        cap["info"].update(k_policy_cl=judge(a_np), k_edit_cl=judge(np.asarray(out, np.float32)), k_edit_mean_cl=judge(np.c_[a_np[:, :3] + e, a_np[:, 3:]].astype(np.float32)), chunk=int(self.cur_key[3]) if len(self.cur_key) > 3 else -1, edit_xyz_mm=[round(float(z) * 1000, 1) for z in e], q_policy=q_of(np.zeros(3, np.float32)))
        return out, res
    I.FilterIBE._edit = edit
    row = J.C1.episode(config, seed, J.C1.Monitor())
    if "grid" not in cap:
        print("no edit while lowering in this re-run", spec, "fail", row["fail"]); return
    from rss_analyze import v2
    np.savez(OUT / f"figB_{config}_{seed}.npz", g=np.linspace(-R_MM, R_MM, N), **{f"{p}_{k}": v for p, d in cap["grid"].items() for k, v in d.items()})
    info = dict(cap["info"], spec=spec, fail_v2=v2(row), success=bool(row["success"]), edited_chunks=row["chunks_intervened"])
    (OUT / f"figB_{config}_{seed}.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


def plot(spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import sep_fig as F
    config, seed = spec.split(":"); Z = np.load(OUT / f"figB_{config}_{seed}.npz"); info = json.loads((OUT / f"figB_{config}_{seed}.json").read_text())
    F.style(plt); g = Z["g"]; thr = info["thr"]
    cm = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cfe0f6", "#7fb0ea", "#2a78d6", "#1b4f8f"])
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.9))
    dz = float(Z["xy_c0"][2]) * 1000
    labels = {"xy": ("x offset (mm)", "y offset (mm)", f"(a) Sideways: x and y (at the edit's height, {dz:+.0f} mm)"), "hz": ("along the edit, horizontal (mm)", "up / down (mm)", "(b) Along the edit and up / down")}
    for k, p in enumerate(("xy", "hz")):
        K, Q, e = Z[f"{p}_K"], Z[f"{p}_Q"], Z[f"{p}_edit"] * 1000
        im = ax[k].pcolormesh(g, g, K.T / 8, cmap=cm, vmin=0, vmax=1, shading="nearest", rasterized=True)
        ax[k].contour(g, g, K.T / 8, levels=[0.5], colors=F.INK, linewidths=1.3)
        ax[k].contourf(g, g, Q.T, levels=[thr, 99], colors="none", hatches=["////"], zorder=3)
        ax[k].contour(g, g, Q.T, levels=[thr], colors="white", linewidths=3.4)
        ax[k].contour(g, g, Q.T, levels=[thr], colors="#eb6834", linewidths=1.8)
        ax[k].plot([0], [0], "o", ms=8, mfc="white", mec=F.INK, mew=1.5, zorder=6, ls="", alpha=0.6 if p == "xy" else 1.0)
        if p == "xy":
            ax[k].annotate(f"policy's move\n({-dz:.0f} mm above this plane)", xy=(0, 0), xytext=(6, 12), fontsize=8.5, color=F.INK, zorder=9)
        ax[k].annotate("", xy=(e[0], e[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=F.INK, lw=2.0, mutation_scale=16), zorder=7)
        ax[k].plot([e[0]], [e[1]], "s", ms=7, mfc="#1baf7a", mec=F.INK, mew=1.2, zorder=8)
        ax[k].set_xlabel(labels[p][0]); ax[k].set_ylabel(labels[p][1]); ax[k].set_title(labels[p][2], loc="left", pad=10); ax[k].set_aspect("equal")
    fig.suptitle(f"Layout E, lowering the red block between its neighbours (seed {seed}): the 8 copies' boundary, the critic's flag line and the edit",
                 fontsize=12, color=F.INK, x=0.04, ha="left", y=0.985)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.86, bottom=0.2, wspace=0.28)
    cax = fig.add_axes([0.92, 0.2, 0.012, 0.66]); cb = fig.colorbar(im, cax=cax); cb.set_label("share of the 8 imagined copies that go wrong", color=F.INK2); cb.outline.set_edgecolor(F.GRID)
    h = [Line2D([], [], color=F.INK, lw=1.3, label="half of the copies go wrong (empirical boundary)"), Line2D([], [], color="#eb6834", lw=1.8, label="critic's flag line (Q = 0.9 V)"),
         Patch(fc="white", ec=F.INK2, hatch="////", label="critic says safe (Q > 0.9 V)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=F.INK, label="policy's move"), Line2D([], [], marker="s", ls="", mfc="#1baf7a", mec=F.INK, label="filter's edit")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.48, 0.01), fontsize=9.5)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"sep_figB.{ext}", dpi=170)
    print("wrote", OUT / "sep_figB.png", info)


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]](sys.argv[2])
