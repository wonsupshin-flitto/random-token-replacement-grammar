"""BabyLM Strict (100M words) at one model size (--size 97m, 287m or 935m): none, replace, mask and marked replacement, three seeds. BLiMP per seed, final/lowest validation loss, and frequency interaction I
with bootstrap interval (unigram from --unigram-bin). Feeds the BabyLM Strict rows of tab:robust.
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
ap.add_argument("--size", default="97m", choices=["97m", "287m", "935m"], help="287M run names carry no size tag")
ap.add_argument("--unigram-bin", default="data_bin_babylm10m_16k", help="folder (inside --base) of the training bin that supplies the unigram counts for I, e.g. data_bin_babylm100m_16k for the 100M-word corpus")
a = ap.parse_args()
B = a.base
SEEDS = (1337, 1338, 1339)

ids = np.fromfile(f"{B}/{a.unigram_bin}/train.bin", dtype=np.uint16)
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
TAG = "" if a.size == "287m" else f"{a.size}_"
R = {c: [f"b_babylm100m_16k_{TAG}{c}_s{s}" for s in SEEDS] for c in CONDS}
X = {c: [corr(r) for r in R[c]] for c in CONDS}
S = {c: [sc(x) for x in X[c]] for c in CONDS}
LS = {c: [loss(r) for r in R[c]] for c in CONDS}
assert all(l["final_iter"] == 20700 for c in CONDS for l in LS[c])


def d(c1, c2):
    v = [p - q for p, q in zip(S[c1], S[c2])]
    return dict(d_pp=v, d_mean=float(np.mean(v)), n_pos=sum(x > 0 for x in v), n_neg=sum(x < 0 for x in v))


def Ivs(c1, c2="none"):
    v = [I(p, q) for p, q in zip(X[c1], X[c2])]
    return dict(seeds=v, mean=float(np.mean(v)), ci95=I_ci(X[c1], X[c2]))


out = dict(size=a.size, unigram_bin=a.unigram_bin, n_pairs=len(L), runs=R, blimp=S,
           loss={c: dict(final=[l["final"] for l in LS[c]], final_mean=float(np.mean([l["final"] for l in LS[c]])),
                         min=[l["min"] for l in LS[c]], min_mean=float(np.mean([l["min"] for l in LS[c]]))) for c in CONDS},
           I={c: Ivs(c) for c in CONDS if c != "none"})
ca, cb = d("replace", "none"), d("replace_mark", "replace")
out["A"] = dict(a_replace_minus_none=ca, b_mark_minus_replace=cb,
                mask_minus_none=d("mask", "none"), mark_minus_none=d("replace_mark", "none"))
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print("BLiMP", {c: [round(v, 2) for v in S[c]] for c in CONDS})
print("loss final", {c: round(out["loss"][c]["final_mean"], 4) for c in CONDS}, "min", {c: round(out["loss"][c]["min_mean"], 4) for c in CONDS})
print("I vs none", {c: (round(v["mean"], 1), [round(x, 1) for x in v["ci95"]]) for c, v in out["I"].items()})
print("A", "a", [round(x, 2) for x in ca["d_pp"]], "b", [round(x, 2) for x in cb["d_pp"]])
