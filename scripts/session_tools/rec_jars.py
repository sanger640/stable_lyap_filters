"""record jar episodes for pnp_replay_vid (registers the jar layouts first; PNP_ARM=policy -> no filter)"""
import os, sys
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ["JARS_RUN"] = "1"
import pnp_jars  # noqa: F401
import pnp_rss as R
import pnp_replay_vid as V
if os.environ.get("PNP_ARM") == "policy":
    R.I.J.C1.Monitor = lambda: None
V.rec("pnp_rss", sys.argv[1], sys.argv[2:])
