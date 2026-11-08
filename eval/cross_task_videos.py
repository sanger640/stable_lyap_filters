"""Cross-task videos (exploratory, for viewing; no new runs): the same episode under the policy alone, UNISafe (labelled),
ours90 (plain irreversibility, 0.8 s) and irreversible fragility (1.6 s, value_nsif16_alea.pt), on both tasks at 2x noise.
Replayed from each arm's saved decision states with the run's execution noise, drawn by eval/filter_videos.py (row layout).
  jenga: H2H5's fresh episodes 26200-26799 (policy, UNISafe, ours90 from H2H5; irreversible fragility from GFX1's h5fx run).
  knock: KNOCK episodes 45000-45199 (pusher alone stage 2, UNISafe stage 5, ours90 zero-shot stage 3, z_fx stage 4; model_KNK).
Episodes by a fixed rule (seed 20261108, chosen on the replay-audited / logged outcomes before any rendering), one each:
  jenga: (1) policy topples, UNISafe topples, irr. fragility succeeds; (2) policy topples, ours90 and irr. fragility succeed;
         (3) irr. fragility topples (its failure case).
  knock: (1) irr. fragility knocks the red block down cleanly, ours90 and UNISafe refuse; (2) pusher topples a neighbour,
         irr. fragility succeeds; (3) irr. fragility fails (topple or refusal).
Output: results/program_b/filter_videos/{XJ,XK}/row/ep<i>.mp4
usage: python3 eval/cross_task_videos.py jenga|knock [ep ...]"""
import json
import os
import sys

import numpy as np

TASK = sys.argv[1]
os.environ["VID_LAYOUT"] = "row"; os.environ["NO_SLICE"] = "1"; os.environ["EXEC_NOISE_SCALE"] = "2"
if TASK == "knock":
    os.environ["VID_CAM"] = "0.53,0.0,0.46,0.34,135,-22"        # oblique side view, as eval/knock5_videos.py
import filter_videos as FV  # noqa: E402

FV.SETS["XJ"] = {"policy": ("paired_record_h5_2x", "Policy alone", FV.GREY),
                 "unisafe": ("paired_lsfa030_h5_2x", "UNISafe (labelled)", FV.BLUE),
                 "ours90": ("paired_lfc000_h5o90_2x", "Plain irreversibility (ours90)", FV.TEAL),
                 "fx": ("paired_lfc000_h5fx_2x", "Irreversible fragility (ours)", FV.GREEN)}
FV.AUDIT["XJ"] = {"policy": "h5_2x", "unisafe": "h5_2x", "ours90": "h5_2x", "fx": "h5fx_2x"}
FV.SETS["XK"] = {"policy": ("paired_record_knock2", "Scripted pusher alone", FV.GREY),
                 "unisafe": ("paired_lsfa030_knock5_uni", "UNISafe (labelled)", FV.BLUE),
                 "ours90": ("paired_lfc000_knock3_zo90", "Plain irreversibility (ours90)", FV.TEAL),
                 "fx": ("paired_lfc000_knock4_zfx", "Irreversible fragility (ours)", FV.GREEN)}


def knock_row(arm, ep):
    return json.loads((FV.RUNS / FV.SETS["XK"][arm][0] / f"ep{ep}.json").read_text())


def knock_outcome(r):
    if r["neighbour_toppled"]:
        return "neighbour toppled", (245, 140, 120)
    if r["red_down"]:
        return "success: red block down, neighbours standing", (150, 225, 170)
    return "red block not pushed over (time-out)", (225, 205, 140)


if TASK == "knock":
    FV.audited, FV.outcome = (lambda st, arm, ep: knock_row(arm, ep)), knock_outcome
ST = "XJ" if TASK == "jenga" else "XK"


def choose():
    rng = np.random.default_rng(20261108)
    pick = lambda c: int(rng.choice(c))
    if TASK == "jenga":
        R = {a: {e: FV.audited("XJ", a, e) for e in range(26200, 26800)} for a in FV.SETS["XJ"]}
        eps = range(26200, 26800); top = lambda a, e: R[a][e]["logged_neighbour_toppled"]; ok = lambda a, e: R[a][e]["v4_success"]
        return [pick([e for e in eps if top("policy", e) and top("unisafe", e) and ok("fx", e)]),
                pick([e for e in eps if top("policy", e) and ok("ours90", e) and ok("fx", e)]),
                pick([e for e in eps if top("fx", e)])]
    eps = range(45000, 45200); R = {a: {e: knock_row(a, e) for e in eps} for a in FV.SETS["XK"]}
    s = lambda a, e: R[a][e]["success"]
    refuse = lambda a, e: not R[a][e]["red_down"] and not R[a][e]["neighbour_toppled"]
    return [pick([e for e in eps if s("fx", e) and refuse("ours90", e) and refuse("unisafe", e)]),
            pick([e for e in eps if R["policy"][e]["neighbour_toppled"] and s("fx", e)]),
            pick([e for e in eps if not s("fx", e)])]


if __name__ == "__main__":
    eps = [int(x) for x in sys.argv[2:]] or choose()
    (FV.OUT / ST / "raw").mkdir(parents=True, exist_ok=True); print(ST, "episodes", eps, flush=True)
    for e in eps:
        for a in FV.SETS[ST]:
            FV.render((ST, a, e)); print("rendered", a, e, flush=True)
        FV.compose(ST, e); print("composed", e, flush=True)
