import sys, os
ROOT = os.getcwd(); seen = set()
def hook(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.abspath(os.fsdecode(args[0]))
        if p.startswith(ROOT) and p not in seen:
            seen.add(p)
sys.addaudithook(hook)
sys.path.insert(0, "eval"); sys.argv = ["pnp_rss.py"]
import pnp_rss as R
J = R.I.J
for cfg in ("A", "t0"):
    J.C1.episode(cfg, 140000, J.C1.Monitor())
mods = {os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.abspath(m.__file__).startswith(ROOT)}
open("/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/opened.txt", "w").write("\n".join(sorted(seen | mods)))
