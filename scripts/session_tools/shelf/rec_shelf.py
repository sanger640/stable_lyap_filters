"""record shelf episodes for eval/pnp_replay_vid.py render: argv = <out.pkl> specs...; PNP_ARM=policy -> no filter"""
import os, sys
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ["SHELF_RUN"] = "1"
import pnp_shelf  # noqa: F401  (registers s-layouts, patches the scene, imports pnp_rss)
import pnp_rss as R
import pnp_replay_vid as V
if os.environ.get("PNP_ARM") == "policy":
    R.I.J.C1.Monitor = lambda: None
V.rec("pnp_rss", sys.argv[1], sys.argv[2:])
