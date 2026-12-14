"""97M conditions with a placebo marker (replace_placebo) and replaced-token detection loss (replace_rtd) against none, replace, mask and marked replacement:
BLiMP per seed, final/lowest validation loss, loss reduction, and frequency interaction I with bootstrap interval. Feeds the placebo and replaced-token-detection rows of the text.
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


CONDS = ["none", "replace", "mask", "replace_mark", "replace_placebo", "replace_rtd"]
R = {c: [f"b_babylm10m_16k_97m_{c}_s{s}" for s in SEEDS] for c in CONDS}
X = {c: [corr(r) for r in R[c]] for c in CONDS}
S = {c: [sc(x) for x in X[c]] for c in CONDS}
LS = {c: [loss(r) for r in R[c]] for c in CONDS}
assert all(l["final_iter"] == 20700 for c in CONDS for l in LS[c])


def d(c1, c2):
    v = [p - q for p, q in zip(S[c1], S[c2])]
    return dict(d_pp=v, d_mean=float(np.mean(v)), n_pos=sum(x > 0 for x in v))


def Ivs(c1, c2="none"):
    v = [I(p, q) for p, q in zip(X[c1], X[c2])]
    return dict(seeds=v, mean=float(np.mean(v)), ci95=I_ci(X[c1], X[c2]))


out = dict(n_pairs=len(L), runs=R, blimp=S,
           loss={c: dict(final=[l["final"] for l in LS[c]], final_mean=float(np.mean([l["final"] for l in LS[c]])),
                         min=[l["min"] for l in LS[c]], min_mean=float(np.mean([l["min"] for l in LS[c]]))) for c in CONDS},
           I={c: Ivs(c) for c in CONDS if c != "none"})

dl, K = d("replace_placebo", "replace"), d("replace_mark", "replace")
out["C"] = dict(placebo_minus_replace=dl, mark_minus_replace=K,
                placebo_minus_none=d("replace_placebo", "none"))

rr, rn = d("replace_rtd", "replace"), d("replace_rtd", "none")
lo = out["loss"]
gain = {k: dict(rtd=lo["none"][f"{k}_mean"] - lo["replace_rtd"][f"{k}_mean"], mask=lo["none"][f"{k}_mean"] - lo["mask"][f"{k}_mean"],
                replace=lo["none"][f"{k}_mean"] - lo["replace"][f"{k}_mean"]) for k in ("final", "min")}
for k in gain:
    gain[k]["ratio_rtd_mask"] = gain[k]["rtd"] / gain[k]["mask"]
out["D"] = dict(rtd_minus_replace=rr, rtd_minus_none=rn, rtd_minus_mask=d("replace_rtd", "mask"), loss_gain=gain)

json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print("BLiMP", {c: [round(v, 2) for v in S[c]] for c in CONDS})
print("loss final", {c: round(lo[c]["final_mean"], 4) for c in CONDS}, "min", {c: round(lo[c]["min_mean"], 4) for c in CONDS})
print("I vs none", {c: (round(v["mean"], 1), [round(x, 1) for x in v["ci95"]]) for c, v in out["I"].items()})
print("C", "delta", [round(x, 2) for x in dl["d_pp"]], "K", [round(x, 2) for x in K["d_pp"]])
print("D", "gain", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in gain.items()})
