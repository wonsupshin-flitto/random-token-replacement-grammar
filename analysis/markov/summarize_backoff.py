"""Aggregate the bayes_backoff.py outputs over temperature, condition and seed (feeds tab:markov, column rho).

Input: --raw-dir with {T}_{C}_s{S}.json from bayes_backoff.py (T in t02,t05,t20; C in none,replace,replace_mark,mask; S in 1337,1338,1339).
Output: one JSON with the within-state correlation rho per seed and mean per condition, the per-seed differences of rho between
replace and none and between replace and replace_mark, and the descriptive per-run fields.
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
TS, CS, SS = ["t02", "t05", "t20"], ["none", "replace", "replace_mark", "mask"], [1337, 1338, 1339]

R = {}
for T in TS:
    for C in CS:
        for S in SS:
            f = f"{a.raw_dir}/{T}_{C}_s{S}.json"
            if not os.path.exists(f): continue
            R[(T, C, S)] = json.load(open(f))

rho = lambda T, C, S: R[(T, C, S)]["rho_within"] if (T, C, S) in R else None
per_T = {}
for T in TS:
    seeds = [S for S in SS if rho(T, "replace", S) is not None]
    m = {C: float(np.mean([rho(T, C, S) for S in SS if rho(T, C, S) is not None])) for C in CS}
    per_T[T] = dict(seeds=seeds, mean_rho=m,
                    rho_replace_minus_none={S: rho(T, "replace", S) - rho(T, "none", S) for S in seeds},
                    rho_replace_minus_replace_mark={S: rho(T, "replace", S) - rho(T, "replace_mark", S) for S in seeds},
                    per_seed={C: [rho(T, C, S) for S in SS] for C in CS})
out = dict(per_T=per_T,
           descriptive={f"{T}_{C}_s{S}": {k: R[(T, C, S)][k] for k in ["mean_D", "mean_Dstar", "rho_global", "rho_within_surprisal", "decile_mean_D"]} for (T, C, S) in R})
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
print("n", len(R))
for T in TS:
    print(T, " ".join(f"{C} {per_T[T]['mean_rho'][C]:+.3f}" for C in CS))
    for C in CS: print("   ", C, " ".join("-" if v is None else f"{v:+.3f}" for v in per_T[T]["per_seed"][C]))
