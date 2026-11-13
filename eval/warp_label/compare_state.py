"""Resting-state fields (state_fields.py): mujoco_warp labels against the CPU reference on the keys both hold (numpy only).
  python -B eval/warp_label/compare_state.py <cpu reference dir> <warp dir> <keys> [--json out.json]
Per group (all, layout, phase, branch, object role): share of (state, branch, copy, object) entries with the same face, the same
value of each support bit, the same at-rest flags (speed > 0.01 m/s, angspeed > 0.1 rad/s), and the speed differences; then where
the fields differ: is the object's END POSE the same in the two simulators (within 2 mm and 2 deg) or did the futures diverge?"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import keys as KY  # noqa: E402
import pnp_chunk as C  # noqa: E402

V_LIN, V_ANG = 0.01, 0.1


def qang(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True); b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def main():
    A, B = Path(sys.argv[1]), Path(sys.argv[2]); R = []
    for key in KY.parse(sys.argv[3]):
        fa, fb = A / C.label_file(key).name, B / C.label_file(key).name
        if not (fa.exists() and fb.exists()):
            continue
        a, b = np.load(fa), np.load(fb); assert np.array_equal(a["d"], b["d"]), key
        sh = a["face"].shape; br = np.broadcast_to((np.arange(sh[0]) > 0)[:, None, None], sh); ro = np.broadcast_to((np.arange(sh[2]) > 0)[None, None, :], sh)
        pa, pb = a["pose"].astype(float), b["pose"].astype(float)
        R.append(dict(layout=np.full(sh, key[1]), phase=np.full(sh, str(a["phase"])), branch=np.where(br, "do-undo", "hold"), role=np.where(ro, "neighbour", "handled"),
                      fa=a["face"], fb=b["face"], sa=a["support"], sb=b["support"], va=a["speed"].astype(float), vb=b["speed"].astype(float),
                      wa=a["angspeed"].astype(float), wb=b["angspeed"].astype(float),
                      same_pose=(np.linalg.norm(pa[..., :3] - pb[..., :3], axis=-1) < 0.002) & (qang(pa[..., 3:], pb[..., 3:]) < 2.0),
                      key=np.full(sh, "%d:%s:%d" % key)))
    n_states = len(R); R = {k: np.concatenate([r[k].ravel() for r in R]) for k in R[0]}
    R["rest_a"] = (R["va"] <= V_LIN) & (R["wa"] <= V_ANG); R["rest_b"] = (R["vb"] <= V_LIN) & (R["wb"] <= V_ANG)

    def row(m):
        o = dict(entries=int(m.sum()), face=float((R["fa"][m] == R["fb"][m]).mean()))
        for bit, name in ((1, "table"), (2, "gripper"), (4, "object"), (8, "below")):
            x, y = (R["sa"][m] & bit) > 0, (R["sb"][m] & bit) > 0
            o[name] = float((x == y).mean()); o[name + "_cpu_only"] = int((x & ~y).sum()); o[name + "_warp_only"] = int((y & ~x).sum()); o[name + "_share_cpu"] = float(x.mean())
        o["support_all_bits"] = float((R["sa"][m] == R["sb"][m]).mean())
        o["at_rest"] = float((R["rest_a"][m] == R["rest_b"][m]).mean()); o["moving_share_cpu"] = float((~R["rest_a"][m]).mean()); o["moving_share_warp"] = float((~R["rest_b"][m]).mean())
        dv, dw = np.abs(R["va"][m] - R["vb"][m]), np.abs(R["wa"][m] - R["wb"][m])
        o.update(speed_absdiff_median=float(np.median(dv)), speed_absdiff_p99=float(np.percentile(dv, 99)), angspeed_absdiff_median=float(np.median(dw)), angspeed_absdiff_p99=float(np.percentile(dw, 99)))
        return o
    res = dict(states=n_states, all={"all": row(np.ones(len(R["fa"]), bool))})
    for g in ("layout", "phase", "branch", "role"):
        res["by_" + g] = {str(v): row(R[g] == v) for v in sorted(set(R[g]))}
    print(f"CPU reference {A.name} vs {B.name}: {n_states} states, {len(R['fa'])} entries (state x branch x copy x object); share identical")
    print(f"{'group':10s} {'entries':>8s} {'face':>7s} {'table':>7s} {'gripper':>7s} {'object':>7s} {'below':>7s} {'all bits':>8s} {'at rest':>7s} {'moving cpu':>10s} {'moving warp':>11s} {'|dv| p99':>9s} {'|dw| p99':>9s}")
    for name in ("all", "by_layout", "by_phase", "by_branch", "by_role"):
        for g, r in res[name].items():
            print(f"{g:10s} {r['entries']:8d} {100 * r['face']:6.2f}% {100 * r['table']:6.2f}% {100 * r['gripper']:6.2f}% {100 * r['object']:6.2f}% {100 * r['below']:6.2f}% {100 * r['support_all_bits']:7.2f}% "
                  f"{100 * r['at_rest']:6.2f}% {100 * r['moving_share_cpu']:9.2f}% {100 * r['moving_share_warp']:10.2f}% {r['speed_absdiff_p99']:9.4f} {r['angspeed_absdiff_p99']:9.4f}")
        print()
    # where they differ
    print("where the fields differ (entries; 'same end pose' = the object ends within 2 mm and 2 deg in the two simulators)")
    diffs = {}
    for name, m in (("face", R["fa"] != R["fb"]), ("table bit", ((R["sa"] ^ R["sb"]) & 1) > 0), ("gripper bit", ((R["sa"] ^ R["sb"]) & 2) > 0),
                    ("object bit", ((R["sa"] ^ R["sb"]) & 4) > 0), ("below bit", ((R["sa"] ^ R["sb"]) & 8) > 0), ("at-rest flag", R["rest_a"] != R["rest_b"])):
        n = int(m.sum()); sp = int((m & R["same_pose"]).sum()); lay = {str(v): int((m & (R["layout"] == v)).sum()) for v in sorted(set(R["layout"]))}
        ph = {str(v): int((m & (R["phase"] == v)).sum()) for v in sorted(set(R["phase"]))}; ro = {str(v): int((m & (R["role"] == v)).sum()) for v in ("handled", "neighbour")}
        st = len(set(R["key"][m])); diffs[name] = dict(entries=n, same_end_pose=sp, diverged=n - sp, states=st, by_layout=lay, by_phase=ph, by_role=ro)
        print(f"  {name:13s} {n:6d} differ ({100 * n / len(m):.2f}%), in {st} states; same end pose {sp}, diverged futures {n - sp}; layout {lay}; role {ro}; phase {ph}")
    res["differences"] = diffs; res["same_end_pose_share"] = float(R["same_pose"].mean())
    print(f"  (overall, the object ends at the same pose in {100 * R['same_pose'].mean():.2f}% of entries)")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
