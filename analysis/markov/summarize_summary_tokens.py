"""Aggregate the summary-token Markov runs over k, condition and seed (feeds tab:copy).

Input: --ctx-dir with dup_ctx_split.py outputs k{K}_{C}_s{S}__{min,final,final_train}.json (K in 1,32,1024; C in none,replace,mask; S in 1337,1338,1339).
r_mask(k) = (CTX_none - CTX_mask) / CTX_none, same seed and same k, last checkpoint, validation windows.
Output: one JSON and a printed table of r_mask, r_replace, the per-condition means and the token-averaged gain over none.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ctx-dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
KS, CS, SEEDS = [1, 32, 1024], ["none", "replace", "mask"], [1337, 1338, 1339]
mean = lambda v: float(np.mean(v))


def J(K, C, S, st):
    return json.load(open(f"{a.ctx_dir}/k{K}_{C}_s{S}__{st}.json"))


sts = ["min", "final", "final_train"]
identity_err_max = max(abs(J(K, C, S, st)["identity_err"]) for K in KS for C in CS for S in SEEDS for st in sts)
r = {C: {K: [(J(K, "none", S, "final")["CTX"] - J(K, C, S, "final")["CTX"]) / J(K, "none", S, "final")["CTX"] for S in SEEDS] for K in KS} for C in ["mask", "replace"]}
m = {K: mean(r["mask"][K]) for K in KS}
keys = ["L_exp", "L_token_avg", "TR", "CTX", "lam"]
tab = {K: {st: {C: {k: mean([J(K, C, S, st)[k] for S in SEEDS]) for k in keys} for C in CS} for st in sts} for K in KS}
gain = {K: {C: [J(K, "none", S, "final")["L_token_avg"] - J(K, C, S, "final")["L_token_avg"] for S in SEEDS] for C in ["replace", "mask"]} for K in KS}
dose = {K: J(K, "none", 1337, "final")["dose"] for K in KS}
out = dict(identity_err_max=identity_err_max, r_mask=r["mask"], r_mask_mean=m, r_replace=r["replace"], final_gain_token_avg=gain, dose=dose, table=tab)
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
for K in KS:
    print(f"k{K} dose {dose[K]:.3f} | r_mask", [round(x, 3) for x in r["mask"][K]], f"mean {m[K]:+.3f} | r_replace", [round(x, 3) for x in r["replace"][K]], f"mean {mean(r['replace'][K]):+.3f}")
for K in KS:
    for st in sts:
        print(f"k{K} {st:11s}", " | ".join(f"{C} Lexp {v['L_exp']:.3f} Ltok {v['L_token_avg']:.3f} TR {v['TR']:.3f} CTX {v['CTX']:.3f} lam {v['lam']:+.3f}" for C, v in tab[K][st].items()))
    print(f"k{K} final gain(L_token_avg, none-cond)", {C: [round(x, 3) for x in v] for C, v in gain[K].items()})
