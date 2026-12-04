import sys
from pathlib import Path
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import pnp_shelf  # noqa: F401  (registers the s-layouts and the shelf scene)
import pnp_replay_vid as V
V.render(Path(sys.argv[1]), sys.argv[2], sys.argv[3], "policy alone", sys.argv[4], "policy + filter (C10g, not retrained)", sys.argv[5:])
