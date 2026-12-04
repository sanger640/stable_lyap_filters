import sys
from pathlib import Path
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import pnp_jars  # noqa: F401  (registers the jar layouts and the scanned-mesh scene)
import pnp_replay_vid as V
V.render(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:])
