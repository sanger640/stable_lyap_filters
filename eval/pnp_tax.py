"""PNP5 label v3: irreversible fragility from discrete resting-state transitions (taxonomy v1, user-approved 2026-11-13).
No distance bar. Per noisy copy and object, compare the resting state after do-then-undo with the same copy's hold branch:
  topple        a different side is up (face index differs)
  fall          below the table in do-undo and not in hold; or it stood on another object (not on the table) and no longer does
  drop          the gripper touches it in hold and not after do-undo
  not at rest   still moving after the settle (speed >= 0.01 m/s or >= 0.1 rad/s) while at rest in the hold branch
Safe: slide, spin in place, slip inside the grasp, a roll that stops. The held object is NOT excluded any more (a slip is no event).
Then as before: share of copies with an unsafe transition per object; intended = >= 15/16 of the copies of the driver's own chunk;
r = max over the non-intended objects; the move is unsafe when r >= 2/16. Target tanh(1.5 - 16 r).
  labelcheck   the label itself against the truth on the gate decisions, within lowering (before any training)
  margin / gates / run / compare   as pnp_cov (PNP_VIEWS, PNP_BLIND)
usage: PNP_VIEWS=current [PNP_BLIND=1] python3 eval/pnp_tax.py <labelcheck | margin | gates | run ... | compare ...>"""
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "src")]
os.environ.setdefault("MUJOCO_GL", "egl")
import pnp_views as PVW  # noqa: E402
import pnp_chunk as C1  # noqa: E402
import pnp_cov as COVM  # noqa: E402  (latents of the lowering states, the training loop's helpers)
import pnp_task as P  # noqa: E402
import pnp_wm as W  # noqa: E402

ALL, LOW, GATE = W.V1 / "labels_state_warp", W.V1 / "labels_state_warp_low64", W.V1 / "labels_state_warp_gate"
V_REST, W_REST = 0.01, 0.1
C1.MARGIN = W.V1 / "lsf" / f"margin_tax1_{PVW.TAG}.pt"          # at import time, for spawned workers too
W.RES = PVW.BASE_RES / "tax1" / PVW.TAG; W.RES.mkdir(parents=True, exist_ok=True)


def events(L):
    """label file -> dict of (K, N, objects) bool per transition type, do-undo branch k against the same copy's hold branch"""
    f, s, v, w = L["face"], L["support"].astype(int), L["speed"].astype(np.float32), L["angspeed"].astype(np.float32)
    rest = (v < V_REST) & (w < W_REST); h = slice(0, 1); b = slice(1, None)
    carried = lambda x: ((x & 2) > 0) & ((x & 1) == 0)          # in the gripper and not on the table: moves with the hand
    on_obj_only = ((s[h] & 4) > 0) & ((s[h] & 1) == 0) & ((s[h] & 2) == 0)
    return {"topple": (f[b] != f[h]) & ~carried(s[b]),          # a turn inside the grasp is a slip, not a topple
            "fall": (((s[b] & 8) > 0) & ((s[h] & 8) == 0)) | (on_obj_only & ((s[b] & 4) == 0) & ((s[b] & 2) == 0)),
            "drop": carried(s[h]) & ((s[b] & 2) == 0),          # it was carried and the gripper no longer touches it
            "not_at_rest": ~rest[b] & rest[h] & ((s[b] & 2) == 0)}   # an object still in the gripper moves with the hand


def unsafe_share(L):
    """-> r (K,): the largest share of copies with an unsafe transition over the objects the driver's own chunk does not change in >= 15/16"""
    ev = events(L); un = ev["topple"] | ev["fall"] | ev["drop"] | ev["not_at_rest"]; sh = un.mean(1); free = sh[0] < 15 / 16
    return sh[:, free].max(1) if free.any() else np.zeros(len(sh))


def labelcheck():
    """the label against the truth on the gate decisions (share of the 32 truth copies that fail; fork flag), within lowering and overall"""
    from scipy.stats import spearmanr
    D = W.decisions("gate"); r, ev_n = [], {k: [] for k in ("topple", "fall", "drop", "not_at_rest")}
    for e, c, i_k in zip(D["ep"], D["config"], D["k"]):
        L = np.load(GATE / C1.label_file((int(e), P.CONFIGS[c], int(i_k))).name); r.append(unsafe_share(L)[0]); ev = events(L)
        for k in ev_n:
            ev_n[k].append(ev[k][0].any(-1).mean())                      # share of copies of the driver's chunk with that event on any object
    r = np.array(r); fork, cfg, ph, live, bad = D["fork"], D["config"], D["phase"], ~D["fail0"], D["bad"] / 32; lw = (ph == "lower") & live
    out = {"time": W.now(), "decisions": int(len(r)), "label_unsafe_share_of_decisions": round(float((r >= 2 / 16).mean()), 4),
           "all_decisions": {"auroc_forks": W.auroc(fork[live], r[live]), "spearman_with_true_failing_share": round(float(spearmanr(r[live], bad[live]).correlation), 4)},
           "within_lowering": {"decisions": int(lw.sum()), "auroc_forks": W.auroc(fork[lw], r[lw]), "spearman_with_true_failing_share": round(float(spearmanr(r[lw], bad[lw]).correlation), 4),
                               "label_flags_forks": round(float((r[lw & fork] >= 2 / 16).mean()), 4), "label_flags_non_forks": round(float((r[lw & ~fork] >= 2 / 16).mean()), 4),
                               "per_layout_spearman": {c: round(float(spearmanr(r[lw & (cfg == n)], bad[lw & (cfg == n)]).correlation), 3) for n, c in enumerate(P.CONFIGS)}},
           "label_unsafe_by_phase": {p: round(float((r[(ph == p) & live] >= 2 / 16).mean()), 3) for p in P.PHASES if ((ph == p) & live).any()},
           "mean_share_of_copies_with_event (driver chunk, lowering)": {k: round(float(np.array(v)[lw].mean()), 4) for k, v in ev_n.items()}}
    (PVW.BASE_RES / "tax1").mkdir(parents=True, exist_ok=True); (PVW.BASE_RES / "tax1" / "labelcheck.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1), flush=True)


def rows():
    lz = np.load(COVM.COV / "lower_z.npy"); Z, zi, G, C, Dd, R, E, PH = [], [], [], [], [], [], [], []

    def add(z, L, e):
        Z.append(z); g, ch = L["g"].astype(np.float32), L["chunk"].astype(np.float32); r = unsafe_share(L); n = len(Z) - 1
        for d, rr in zip(L["d"], r):
            zi.append(n); G.append(g); C.append(ch); Dd.append(d); R.append(rr); E.append(e); PH.append(str(L["phase"]))
        zi.append(n); G.append(g); C.append(np.tile(g[None], (8, 1))); Dd.append(np.zeros(3, np.float32)); R.append(0.0); E.append(e); PH.append(str(L["phase"]))
    for key in sorted(k for k, v in W.load_selection().items() if v == "train"):
        L = np.load(ALL / C1.label_file(key).name)
        if str(L["phase"]) != "lower":
            add(np.load(W.state_file("train", key))["z0"], L, key[0])
    n_low = 0
    for j, key in enumerate(COVM.low_keys()):
        f = LOW / C1.label_file(key).name
        if f.exists():
            add(lz[j], np.load(f), key[0]); n_low += 1
    return np.stack(Z), np.array(zi), np.stack(G), np.stack(C), np.stack(Dd).astype(np.float32), np.array(R, np.float32), np.array(E), np.array(PH), n_low


COVM.rows = rows                                   # pnp_cov.margin trains on these rows; gates / run / compare are pnp_cov's

if __name__ == "__main__":
    a = sys.argv[2:]
    {"labelcheck": labelcheck, "margin": COVM.margin, "gates": COVM.gates, "run": lambda: C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6),
     "compare": lambda: C1.compare(*a)}[sys.argv[1]]()
