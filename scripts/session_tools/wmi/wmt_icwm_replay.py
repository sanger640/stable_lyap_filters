"""COPY of wmt_replay.py for the in-context world model (WM_ARCH=icwm: WMI3_MODEL = a baked model from eval/wm_icwm_bake.py).
Generalisation baseline runner (pnp_protocol state_filter_v2.wm_gso.generalisation_test): registers the tier's layouts, then runs
either a plain arm (T_WM unset: PNP_ARM=policy or chunk = simulator copies) or the world-model replay (T_WM=1: wmd3_replay, env WM_ARCH /
WMI3_MODEL). T_TIER = T0 (built-in, PNP_LAYOUTS) | T1 (gen_heldout h00-h49) | T2 (pnp_heldobj k00-k19); T_NLAY = first n layouts only (smoke); T_ONLY = one layout.
usage: <best_filter_env> PNP_NOBJ=8 JF_SUFFIX=_C10g PNP_ARM=... T_TIER=... [T_WM=1 WM_ARCH=... WMI3_MODEL=...] python3 -u wmt_replay.py <tag> <seed0> <n> <procs>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
if os.environ["T_TIER"] == "T1":
    os.environ["HELDOUT_RUN"] = "1"
    import gen_heldout as L  # noqa: E402
elif os.environ["T_TIER"] == "T2":
    os.environ["HELDOBJ_RUN"] = "1"
    import pnp_heldobj as L  # noqa: E402
import pnp_task as P  # noqa: E402                    (T0: layouts from PNP_LAYOUTS, built in)

if int(os.environ.get("T_NLAY", "0")):
    P.CONFIGS = P._Layouts(L.NAMES[:int(os.environ["T_NLAY"])])
if os.environ.get("T_ONLY"):                           # one layout (site specialisation test)
    P.CONFIGS = P._Layouts([os.environ["T_ONLY"]])
if os.environ.get("T_WM"):
    import wm_icwm_bake  # noqa: E402,F401  (WM_ARCH=icwm: W3.net -> the baked in-context model, before wmd3_replay installs)
    import wmd3_replay as WR  # noqa: E402
    R = WR.R
else:
    import pnp_rss as R  # noqa: E402

if __name__ == "__main__":
    a = sys.argv[1:]
    print("tier", os.environ["T_TIER"], "layouts", list(P.CONFIGS), "arm", os.environ.get("PNP_ARM"), "WM", os.environ.get("T_WM") and os.environ.get("WMI3_MODEL"), flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
