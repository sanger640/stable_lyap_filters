"""RSS Stage 1 Table 1 (H1): policy alone vs + C10g, failures (definition v2) and successes per 1000 episodes.
Fresh seeds 180000+ from results/pnp/final_fresh.json (pnp_protocol final_fresh_seeds); new scenes (development seeds 140000+) from
pnp_protocol heldout_layouts / jars_bottles. usage: python eval/paper_table1.py -> paper/rss2027/table1.tex"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
F = json.loads((ROOT / "results/pnp/final_fresh.json").read_text())
PR = json.loads((ROOT / "results/pnp/pnp_protocol.json").read_text())["state_filter_v2"]


def scene(key, rolls):
    r = PR[key]["result"]; p = [int(v) for v in r["fail_v2 / success"]["policy"].split(" / ")]; c = [int(v) for v in r["fail_v2 / success"]["C10g"].split(" / ")]
    fx, ca = (int(v.split()[0]) for v in r["paired"]["C10g vs policy"].split(" / "))
    return p, c, fx, ca, rolls


ROWS = [("Scripted", "A--E", F["fresh/c10g"]), ("Scripted", "clutter", F["clut/c10g"]),
        ("BC (unseen)", "A--E", F["fresh/bcc10g"]), ("BC (unseen)", "clutter", F["clut/bcc10g"])]


def main():
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\caption{One filter, learned once from task-free play, across policies and scenes. Failures (irreversible: a neighbour topples or"
         r" leaves the table, the object leaves the table or tips over) and successes per 1000 episodes; fixed / caused: paired episodes where"
         r" the filter removes / adds a failure. Rows 1--4: fresh seeds never used in development. $^\dagger$Development seeds.}",
         r"\label{tab:h1}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{Failures} & \multicolumn{2}{c}{Successes} & Fixed / \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Policy, scenes & alone & +filter & alone & +filter & caused \\", r"\midrule"]
    for pol, sc, d in ROWS:
        L.append(f"{pol}, {sc} & {d['ref_fail']} & \\textbf{{{d['fail']}}} & {d['ref_success']} & {d['success']} & {d['fixed_vs_ref']} / {d['caused_vs_ref']} \\\\")
    L.append(r"\midrule")
    for sc, key in (("50 new layouts$^\dagger$", "heldout_layouts"), ("scanned jars$^\dagger$", "jars_bottles")):
        p, c, fx, ca, _ = scene(key, None)
        L.append(f"Scripted, {sc} & {p[0]} & \\textbf{{{c[0]}}} & {p[1]} & {c[1]} & {fx} / {ca} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out = ROOT / "paper/rss2027/table1.tex"; out.write_text("\n".join(L) + "\n"); print(out.read_text())


if __name__ == "__main__":
    main()
