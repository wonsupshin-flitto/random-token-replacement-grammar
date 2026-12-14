"""287M runs with cosine learning-rate decay versus the constant schedule: BLiMP per seed, final/lowest validation loss, and frequency interaction I with bootstrap interval,
for none, replace, mask and marked replacement. Feeds the 287M cosine rows of tab:robust.
Reads predictions.json and metrics.jsonl of each run (--base, --runs); writes one json to --save.
"""
import argparse, glob, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and babylm_eval/")
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in the order given")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--save", required=True)
a = ap.parse_args()
B = a.base
SEEDS = (1337, 1338, 1339)

ids = np.fromfile(f"{B}/data_bin_babylm10m_16k/train.bin", dtype=np.uint16)
lp = np.log((np.bincount(ids, minlength=16000) + 1.0) / (len(ids) + 16000))
sp = spm.SentencePieceProcessor(model_file=f"{B}/data_bin_babylm10m_16k/tok_babylm_16k.model")
L = []
for f in sorted(glob.glob(f"{B}/babylm_eval/strict/evaluation_data/full_eval/blimp_filtered/*.jsonl")):
    for l in open(f):
        r = json.loads(l); L.append((r["UID"], r["sentence_good"].strip(), r["sentence_bad"].strip()))
du = np.array([lp[sp.encode(g)].sum() - lp[sp.encode(b)].sum() for _, g, b in L])
adv, fav = du < -1e-6, du > 1e-6
uid = np.array([x[0] for x in L]); U = [np.where(uid == u)[0] for u in np.unique(uid)]
P = "babylm/results/hf_iterlast/main/zero_shot/causal/blimp/blimp_filtered/predictions.json"
rng = np.random.default_rng(0)


def find(run):
    for root in a.runs:
        for c in [run, run + "_k5"]:
            if os.path.isdir(f"{root}/{c}"):
                return f"{root}/{c}"
    raise FileNotFoundError(run)


def corr(run):
    d = json.load(open(f"{find(run)}/{P}")); pos = {}; o = []
    for u, g, b in L:
        i = pos.get(u, 0); pos[u] = i + 1; o.append(d[u]["predictions"][i]["pred"].strip() == g)
    return np.array(o, float)


def loss(run):
    v = [json.loads(l) for l in open(f"{find(run)}/metrics.jsonl")]
    v = [x for x in v if "val_loss" in x]
    return dict(final_iter=v[-1]["iter"], final=v[-1]["val_loss"], min=min(x["val_loss"] for x in v))


def sc(c):
    return 100 * float(np.mean([c[i].mean() for i in U]))


def I(x, y):
    D = x - y
    return 100 * float(D[adv].mean() - D[fav].mean())


def I_ci(xs, ys):
    D = np.mean(xs, 0) - np.mean(ys, 0); bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in U])
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [100 * float(lo), 100 * float(hi)]


CONDS = ["none", "replace", "mask", "replace_mark"]
out = dict(n_pairs=len(L), schedules={})
for sch, pre in (("cosine", "cos_"), ("constant", "")):
    R = {c: [f"b_babylm10m_16k_{pre}{c}_s{s}" for s in SEEDS] for c in CONDS}
    X = {c: [corr(r) for r in R[c]] for c in CONDS}
    S = {c: [sc(x) for x in X[c]] for c in CONDS}
    LS = {c: [loss(r) for r in R[c]] for c in CONDS}
    assert all(l["final_iter"] == 20700 for c in CONDS for l in LS[c])

    def d(c1, c2):
        v = [p - q for p, q in zip(S[c1], S[c2])]
        return dict(d_pp=v, d_mean=float(np.mean(v)), n_pos=sum(x > 0 for x in v), n_neg=sum(x < 0 for x in v))

    Iv = {}
    for c in CONDS[1:]:
        v = [I(p, q) for p, q in zip(X[c], X["none"])]
        Iv[c] = dict(seeds=v, mean=float(np.mean(v)), ci95=I_ci(X[c], X["none"]))
    rn, mr, mn = d("replace", "none"), d("replace_mark", "replace"), d("mask", "none")
    out["schedules"][sch] = dict(
        runs=R, blimp=S, blimp_mean={c: float(np.mean(S[c])) for c in CONDS},
        loss={c: dict(final=[l["final"] for l in LS[c]], final_mean=float(np.mean([l["final"] for l in LS[c]])),
                      min=[l["min"] for l in LS[c]], min_mean=float(np.mean([l["min"] for l in LS[c]]))) for c in CONDS},
        I=Iv, replace_minus_none=rn, mark_minus_replace=mr, mask_minus_none=mn)

json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
for sch, o in out["schedules"].items():
    print(f"== {sch}")
    print("  BLiMP", {c: [round(v, 2) for v in o["blimp"][c]] for c in CONDS})
    print("  mean", {c: round(v, 2) for c, v in o["blimp_mean"].items()})
    print("  r-n", [round(x, 2) for x in o["replace_minus_none"]["d_pp"]], "rm-r", [round(x, 2) for x in o["mark_minus_replace"]["d_pp"]],
          "m-n", [round(x, 2) for x in o["mask_minus_none"]["d_pp"]])
    print("  I vs none", {c: ([round(x, 1) for x in v["seeds"]], round(v["mean"], 1), [round(x, 1) for x in v["ci95"]]) for c, v in o["I"].items()})
    print("  loss final", {c: round(v["final_mean"], 4) for c, v in o["loss"].items()}, "min", {c: round(v["min_mean"], 4) for c, v in o["loss"].items()})
