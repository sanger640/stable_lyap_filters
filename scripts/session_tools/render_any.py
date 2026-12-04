import sys
from pathlib import Path
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
import gen_heldout  # noqa: F401  (registers h00-h49; harmless for other layouts)
import pnp_replay_vid as V
V.render(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:])
