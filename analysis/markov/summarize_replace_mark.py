"""Aggregate the Markov replace_mark runs (feeds the replace_mark rows of tab:markovmain and the training-window context term).

Inputs: --ctx-dir (ctx_split.py JSONs {T}_{C}_s{S}__{min,final}.json for replace_mark), --ref-ctx-dir (same for none, replace, mask),
--train-dir (ctx_split.py --split train JSONs for replace_mark), --ref-train-dir (same for none, replace, mask).
Output: one JSON and a printed summary with the context-term ratios (Q1: share of the none-minus-replace CTX drop that replace_mark removes),
the replace_mark vs replace CTX at the minimum checkpoint on t02 (Q2), the pull-coefficient ratios (Q3), and per-condition means of L_sample, TR, CTX, lam.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ctx-dir", required=True); ap.add_argument("--ref-ctx-dir", required=True)
ap.add_argument("--train-dir", required=True); ap.add_argument("--ref-train-dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
TS, SEEDS = ["t02", "t05", "t20"], [1337, 1338, 1339]
mean = lambda v: float(np.mean(v))


def ctx(T, C, S, st):
    return json.load(open(f"{a.ctx_dir}/{T}_{C}_s{S}__{st}.json" if C == "replace_mark" else f"{a.ref_ctx_dir}/{T}_{C}_s{S}__{st}.json"))


identity_err_max = max(abs(ctx(T, "replace_mark", S, st)["identity_err"]) for T in TS for S in SEEDS for st in ["min", "final"])
# Q1: share of the none-minus-replace CTX drop that replace_mark removes
q1 = {}
for T in ["t05", "t20"]:
    r = [(ctx(T, "none", S, "final")["CTX"] - ctx(T, "replace_mark", S, "final")["CTX"]) / (ctx(T, "none", S, "final")["CTX"] - ctx(T, "replace", S, "final")["CTX"]) for S in SEEDS]
    q1[T] = r
# Q2: CTX at the minimum checkpoint on t02
m2 = [ctx("t02", "replace_mark", S, "min")["CTX"] for S in SEEDS]; r2 = [ctx("t02", "replace", S, "min")["CTX"] for S in SEEDS]
# Q3: pull coefficient at the last checkpoint, replace_mark relative to replace
q3 = {T: [(ctx(T, "replace_mark", S, "final")["lam"] - ctx(T, "none", S, "final")["lam"]) / (ctx(T, "replace", S, "final")["lam"] - ctx(T, "none", S, "final")["lam"]) for S in SEEDS] for T in ["t02", "t05"]}
tab = {T: {st: {C: {k: mean([ctx(T, C, S, st)[k] for S in SEEDS]) for k in ["L_sample", "TR", "CTX", "lam"]} for C in ["none", "replace", "mask", "replace_mark"]} for st in ["min", "final"]} for T in TS}
tr = {}
for T in TS:
    tr[T] = {C: mean([json.load(open(f"{a.train_dir}/{T}_replace_mark_s{S}__final.json" if C == "replace_mark" else f"{a.ref_train_dir}/{T}_{C}_s{S}__final.json"))["CTX"] for S in SEEDS]) for C in ["none", "replace", "mask", "replace_mark"]}
out = dict(identity_err_max=identity_err_max, Q1=dict(r=q1), Q2=dict(mark=m2, replace=r2), Q3=dict(ratio=q3), table=tab, train_ctx=tr)
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
print("identity_err_max", identity_err_max, "| Q1", {T: [round(x, 2) for x in v] for T, v in q1.items()}, "| Q2", [round(x, 3) for x in m2], "| Q3", {T: [round(x, 2) for x in v] for T, v in q3.items()})
for T in TS:
    for st in ["min", "final"]:
        print(T, st, " | ".join(f"{C} L {v['L_sample']:.3f} TR {v['TR']:.3f} CTX {v['CTX']:.3f} lam {v['lam']:+.3f}" for C, v in tab[T][st].items()))
    print(T, "train CTX", {C: round(v, 2) for C, v in tr[T].items()})
