"""record tote episodes for eval/pnp_replay_vid.py render: argv = <out.pkl> specs...; PNP_ARM=policy -> no filter"""
import os, sys
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ["TOTE_RUN"] = "1"
import pnp_tote  # noqa: F401  (registers t-layouts, patches scene / reset / expert target, imports pnp_rss)
import pnp_rss as R
import pnp_replay_vid as V
if os.environ.get("PNP_ARM") == "policy":
    R.I.J.C1.Monitor = lambda: None
V.rec("pnp_rss", sys.argv[1], sys.argv[2:])
