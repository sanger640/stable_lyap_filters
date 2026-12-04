"""record episodes for pnp_replay_vid: argv = <set fresh|clut|ho> <out.pkl> specs...; PNP_ARM=policy -> no filter"""
import os, sys
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
if sys.argv[1] == "ho":
    os.environ["HELDOUT_RUN"] = "1"
    import gen_heldout  # noqa: F401
import pnp_rss as R
import pnp_replay_vid as V
if os.environ.get("PNP_ARM") == "policy":
    R.I.J.C1.Monitor = lambda: None
V.rec("pnp_rss", sys.argv[2], sys.argv[3:])
