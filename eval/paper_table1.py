"""RSS Stage 1 Table 1 (H1): policy alone vs + C10g, failures (definition v2) and successes per 1000 episodes.
Fresh seeds 180000+ from results/pnp/final_fresh.json (pnp_protocol final_fresh_seeds); new scenes (development seeds 140000+) from
pnp_protocol heldout_layouts / jars_bottles. Clutter scenes = A-E and t0-t4 pooled (user 2026-11-27; eval/paper_pooled.py).
usage: python eval/paper_pooled.py; python eval/paper_table1.py -> paper/rss2027/table1.tex"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
F = json.loads((ROOT / "results/pnp/paper_pooled.json").read_text())
PR = json.loads((ROOT / "results/pnp/pnp_protocol.json").read_text())["state_filter_v2"]


def scene(key, rolls):
    r = PR[key]["result"]; p = [int(v) for v in r["fail_v2 / success"]["policy"].split(" / ")]; c = [int(v) for v in r["fail_v2 / success"]["C10g"].split(" / ")]
    fx, ca = (int(v.split()[0]) for v in r["paired"]["C10g vs policy"].split(" / "))
    return p, c, fx, ca, rolls


ROWS = [("Scripted", "clutter", F["h1/scripted"]), ("BC (unseen)", "clutter", F["h1/bc"])]


def k(x, n):
    """per 1000 episodes, rounded half up"""
    return int(1000 * x / n + 0.5)


def main():
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Failures and successes per 1000 episodes, policy alone and with the filter. Clutter rows: fresh seeds; other rows: development seeds.}",
         r"\label{tab:h1}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Failures} & \multicolumn{2}{c}{Successes} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Policy, scenes & alone & +filter & alone & +filter \\", r"\midrule"]
    for pol, sc, d in ROWS:
        n = d["n"]
        L.append(f"{pol}, {sc} & {k(d['ref_fail'], n)} & \\textbf{{{k(d['fail'], n)}}} & {k(d['ref_success'], n)} & {k(d['success'], n)} \\\\")
    for sc, key in (("held-out layouts", "heldout_layouts"), ("scanned containers", "jars_bottles")):
        p_, c, fx, ca, _ = scene(key, None)
        L.append(f"Scripted, {sc} & {p_[0]} & \\textbf{{{c[0]}}} & {p_[1]} & {c[1]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out = ROOT / "paper/rss2027/table1.tex"; out.write_text("\n".join(L) + "\n"); print(out.read_text())


if __name__ == "__main__":
    main()
