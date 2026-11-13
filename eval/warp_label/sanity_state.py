"""Sanity numbers from the mujoco_warp resting-state labels themselves: how often each discrete transition happens in a do-undo
branch relative to the SAME copy's hold branch, per object role (object 0 = handled, others = neighbours) (numpy only).
  python -B eval/warp_label/sanity_state.py <label dir> <keys> [--tag gate] [--json out.json]
  face changed      face(do-undo) != face(hold)
  fell off support  bit 8 (below the table) set in do-undo and not in hold, and the object touches neither the table nor another
                    object in do-undo (bits 1 and 4 clear)
  dropped           gripper bit set in hold and not in do-undo
  not at rest       speed > 0.01 m/s or angspeed > 0.1 rad/s in do-undo, and neither in hold"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402
import pnp_chunk as C  # noqa: E402


def main():
    D = Path(sys.argv[1]); acc = {}; n = 0
    if "--tag" in sys.argv:
        import warp_label as WL
        keys = WL.tag_keys(sys.argv[sys.argv.index("--tag") + 1])
    else:
        keys = KY.parse(sys.argv[2])
    for key in keys:
        f = D / C.label_file(key).name
        if not f.exists():
            continue
        L = np.load(f); n += 1; fc, s = L["face"], L["support"]; mv = (L["speed"].astype(float) > 0.01) | (L["angspeed"].astype(float) > 0.1)
        h = lambda x: x[:1]; d = lambda x: x[1:]                                                              # noqa: E731
        ev = {"face changed": d(fc) != h(fc),
              "fell off support (below table, no table / object contact)": ((d(s) & 8) > 0) & ((h(s) & 8) == 0) & ((d(s) & 5) == 0),
              "below table in do-undo, not in hold (any contact)": ((d(s) & 8) > 0) & ((h(s) & 8) == 0),
              "table / object contact lost (hold has bit 1 or 4, do-undo neither)": ((h(s) & 5) > 0) & ((d(s) & 5) == 0),
              "dropped (gripper bit in hold, not in do-undo)": ((h(s) & 2) > 0) & ((d(s) & 2) == 0),
              "grabbed (gripper bit in do-undo, not in hold)": ((d(s) & 2) > 0) & ((h(s) & 2) == 0),
              "not at rest in do-undo, at rest in hold": d(mv) & ~h(mv),
              "u > 1 (the distance label)": L["moved"],
              "hold branch itself not at rest": np.broadcast_to(h(mv), d(mv).shape)}
        ev["any of face / fell off / dropped / not at rest"] = ev["face changed"] | ev["fell off support (below table, no table / object contact)"] | ev["dropped (gripper bit in hold, not in do-undo)"] | ev["not at rest in do-undo, at rest in hold"]
        for name, e in ev.items():
            for scope, rows in (("all chunks", slice(None)), ("driver's chunk", slice(0, 1))):
                for role, cols in (("handled", slice(0, 1)), ("neighbour", slice(1, None))):
                    x = e[rows][:, :, cols]; a = acc.setdefault((name, scope, role), [0, 0, 0, 0])
                    a[0] += int(x.sum()); a[1] += x.size; a[2] += int(x.any((1, 2)).sum()); a[3] += x.shape[0]
    print(f"{D.name}: {n} states. Share of (chunk, copy, object) entries with the transition; in brackets the share of (state, chunk) moves with it in at least one copy")
    print(f"{'transition':68s} {'handled, all chunks':>22s} {'neighbours, all chunks':>24s} {'handled, driver':>18s} {'neighbours, driver':>20s}")
    out = {}
    for name in dict.fromkeys(k[0] for k in acc):
        cells = []
        for scope in ("all chunks", "driver's chunk"):
            for role in ("handled", "neighbour"):
                a = acc[(name, scope, role)]; cells.append(f"{100 * a[0] / a[1]:6.2f}% [{100 * a[2] / a[3]:5.1f}%]"); out[f"{name} | {scope} | {role}"] = dict(share=a[0] / a[1], entries=a[1], any_copy_share=a[2] / a[3], moves=a[3])
        print(f"{name:68s} {cells[0]:>22s} {cells[1]:>24s} {cells[2]:>18s} {cells[3]:>20s}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(dict(states=n, rows=out), indent=1))


if __name__ == "__main__":
    main()
