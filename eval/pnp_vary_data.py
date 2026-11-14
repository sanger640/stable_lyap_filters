"""scene variation, data steps (run as a file: the pools spawn): record <tag> <seed0> <n> <play 0/1> | truth <tag> | encode <tag>"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

if __name__ == "__main__":
    assert P.VARY, "run with PNP_VARY=1"
    a = sys.argv[1:]
    if a[0] == "record":
        W.record(a[1], int(a[2]), int(a[3]), play=a[4] == "1")
    elif a[0] == "truth":
        W.truth(a[1])
    elif a[0] == "encode":
        W.encode(a[1])
