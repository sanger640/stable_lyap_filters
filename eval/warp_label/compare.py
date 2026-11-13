"""Compare two chunk-label folders on the keys both hold (numpy only; any env).
  python -B eval/warp_label/compare.py <reference dir> <other dir> [keys: all | sub:<n> | file] [--json out.json]
Per group (all, layout, phase, layout / handled object upright or down at the start): states; per-object count c: mean |difference|, share identical, share within 1; per move the
unsafe flag pnp_chunk.unintended(c) >= 2: agreement, share unsafe in each, flips each way."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402
import pnp_chunk as C  # noqa: E402


def main():
    A, B = Path(sys.argv[1]), Path(sys.argv[2]); spec = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "all"
    rows = []; runs = {}
    import pnp_task as P
    import pnp_wm as W

    def start_of(key):
        """is the handled object lying down or off the table in the recorded start state (free-rolling cylinder in C)?"""
        e, c, k = key
        if (e, c) not in runs:
            with np.load(W.run_file(W.TRAIN_TAG, e, c)) as f:
                runs[(e, c)] = (f["chunk_index"], f["state"])
        ci, st = runs[(e, c)]; q = st[int(np.flatnonzero(ci == k)[0])][1 + 9:1 + 16]          # time, 7 arm + 2 finger joints, then the object's free joint
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[4] ** 2 + q[5] ** 2), -1, 1)))
        return "down" if tilt >= 45 or q[2] < P.TABLE_Z - 0.02 else "up"
    for key in KY.parse(spec):
        fa, fb = A / C.label_file(key).name, B / C.label_file(key).name
        if not (fa.exists() and fb.exists()):
            continue
        a, b = np.load(fa), np.load(fb); assert np.array_equal(a["d"], b["d"]) and np.array_equal(a["chunk"], b["chunk"]), key
        ca, cb = a["c"], b["c"]; ua, ub = C.unintended(ca) >= 2, C.unintended(cb) >= 2
        mv = float((a["moved"] == b["moved"]).mean()) if "moved" in a.files and "moved" in b.files else np.nan
        rows.append(dict(layout=key[1], phase=str(a["phase"]), start=key[1] + "/" + start_of(key), dc=np.abs(ca - cb).ravel(), ua=ua, ub=ub, mv=mv, sa=ca.sum(), sb=cb.sum()))
    def table(group):
        out = {}
        names = sorted({r[group] for r in rows}) if group else ["all"]
        for n in names:
            rs = [r for r in rows if not group or r[group] == n]; dc = np.concatenate([r["dc"] for r in rs]); ua = np.concatenate([r["ua"] for r in rs]); ub = np.concatenate([r["ub"] for r in rs])
            out[n] = dict(states=len(rs), moves=len(ua), c_mean_abs_diff=round(float(dc.mean()), 3), c_identical=round(float((dc == 0).mean()), 4), c_within_1=round(float((dc <= 1).mean()), 4),
                          unsafe_agree=round(float((ua == ub).mean()), 4), unsafe_share_ref=round(float(ua.mean()), 4), unsafe_share_other=round(float(ub.mean()), 4),
                          ref_only=int((ua & ~ub).sum()), other_only=int((ub & ~ua).sum()),
                          mean_c_ref=round(float(np.mean([r["sa"] for r in rs]) / (len(dc) / len(rs))), 3), mean_c_other=round(float(np.mean([r["sb"] for r in rs]) / (len(dc) / len(rs))), 3),
                          copy_level_agree=round(float(np.nanmean([r["mv"] for r in rs])), 4) if not np.all(np.isnan([r["mv"] for r in rs])) else None)
        return out
    res = dict(reference=str(A), other=str(B), keys=spec, all=table(None), by_layout=table("layout"), by_phase=table("phase"), by_start=table("start"))
    print(f"reference {A.name}  vs  other {B.name}   ({len(rows)} states)")
    hdr = f"{'group':10s} {'states':>6s} {'moves':>6s} {'|dc|':>6s} {'c same':>7s} {'c +-1':>7s} {'flag agree':>10s} {'unsafe ref':>10s} {'unsafe oth':>10s} {'ref only':>8s} {'oth only':>8s}"
    for name in ("all", "by_layout", "by_phase", "by_start"):
        print(hdr if name == "all" else "")
        for g, r in res[name].items():
            print(f"{g:10s} {r['states']:6d} {r['moves']:6d} {r['c_mean_abs_diff']:6.3f} {100 * r['c_identical']:6.1f}% {100 * r['c_within_1']:6.1f}% {100 * r['unsafe_agree']:9.1f}% "
                  f"{100 * r['unsafe_share_ref']:9.1f}% {100 * r['unsafe_share_other']:9.1f}% {r['ref_only']:8d} {r['other_only']:8d}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
