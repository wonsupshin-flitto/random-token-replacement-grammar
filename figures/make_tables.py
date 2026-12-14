"""Per-seed final-checkpoint scores table of the appendix (BLiMP, Zorro, FreqBLiMP), from aggregates/seed_scores.csv.
Writes appendix_scores.tex next to this script.
"""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ["1337", "1338", "1339"]
S = {}
for r in csv.DictReader(open(os.path.join(HERE, "../aggregates/seed_scores.csv"))):
    if r["ckpt"] == "last":
        S[(r["scale"], r["cond"], r["seed"], r["bench"])] = float(r["score"])
COND = [("none", r"\cnone{}"), ("replace", r"\crep{}"), ("mask", r"\cmask{}"), ("replace_mark", r"\cmark{}"), ("replace_unigram", r"\cuni{}")]
BENCH = [("blimp_filtered", "BLiMP"), ("zorro", "Zorro"), ("freqblimp_head", "FreqBLiMP frequent"), ("freqblimp_tail", "FreqBLiMP rare")]
out = [r"\begin{table}[h]", r"\caption{Final-checkpoint scores per seed (1337 / 1338 / 1339) and their mean, in percent.}", r"\label{tab:seeds}",
       r"\centering\small", r"\begin{tabular}{lllr}", r"\toprule", r"Benchmark & Size & Condition & Seeds (mean) \\", r"\midrule"]
for b, bn in BENCH:
    for sc in ["97m", "287m", "935m"]:
        for c, cn in COND:
            v = [S.get((sc, c, s, b)) for s in SEEDS]
            if any(x is None for x in v):
                continue
            out.append(f"{bn} & {sc.upper()} & {cn} & {' / '.join(f'{x:.2f}' for x in v)} ({sum(v)/3:.2f}) \\\\")
        out.append(r"\addlinespace")
    out[-1] = r"\midrule"
out[-1] = r"\bottomrule"
out += [r"\end{tabular}", r"\end{table}"]
open(os.path.join(HERE, "appendix_scores.tex"), "w").write("\n".join(out) + "\n")
print(len(out), "lines")
