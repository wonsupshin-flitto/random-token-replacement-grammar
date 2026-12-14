"""Seed-pair effects against none: per size and condition, BLiMP difference (points) and frequency interaction I (pp) for each of the three same-seed pairs,
with mean, standard deviation and a t interval (2 degrees of freedom, t=4.303). Feeds tab:seedpairs.
Reads predictions.json of each run (--base, --runs); writes one json to --save.
"""
import argparse, glob, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and babylm_eval/")
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in the order given")
ap.add_argument("--save", required=True)
a = ap.parse_args()
B = a.base
SEEDS = (1337, 1338, 1339)
T2 = 4.303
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


def corr(run):
    for root in a.runs:
        for c in [run, run + "_k5"]:
            p = f"{root}/{c}/{P}"
            if os.path.exists(p):
                d = json.load(open(p)); pos = {}; o = []
                for u, g, b in L:
                    i = pos.get(u, 0); pos[u] = i + 1; o.append(d[u]["predictions"][i]["pred"].strip() == g)
                return np.array(o, float)
    raise FileNotFoundError(run)


def sc(c):
    return 100 * float(np.mean([c[i].mean() for i in U]))


def I(x, y):
    D = x - y
    return 100 * float(D[adv].mean() - D[fav].mean())


def summ(v):
    m, s = float(np.mean(v)), float(np.std(v, ddof=1))
    h = T2 * s / np.sqrt(len(v))
    return dict(seeds=[float(x) for x in v], mean=m, sd=s, t95=[m - h, m + h], n_neg=int(sum(x < 0 for x in v)))


out = {}
for sz, pre, cs in [("97m", "97m_", ["replace", "mask", "replace_mark", "replace_unigram", "replace_unigram_mark"]),
                    ("287m", "", ["replace", "mask", "replace_mark", "replace_unigram", "replace_unigram_mark"]),
                    ("935m", "935m_", ["replace", "mask", "replace_mark", "replace_unigram"])]:
    xn = [corr(f"b_babylm10m_16k_{pre}none_s{s}") for s in SEEDS]
    for c in cs:
        xc = [corr(f"b_babylm10m_16k_{pre}{c}_s{s}") for s in SEEDS]
        out[f"{sz}_{c}"] = dict(dblimp=summ([sc(p) - sc(q) for p, q in zip(xc, xn)]),
                                I=summ([I(p, q) for p, q in zip(xc, xn)]))
    xr = [corr(f"b_babylm10m_16k_{pre}replace_s{s}") for s in SEEDS]
    xm = [corr(f"b_babylm10m_16k_{pre}mask_s{s}") for s in SEEDS]
    out[f"{sz}_replace_vs_mask"] = dict(dblimp=summ([sc(p) - sc(q) for p, q in zip(xr, xm)]), I=summ([I(p, q) for p, q in zip(xr, xm)]))
json.dump(out, open(a.save, "w"), indent=1)
for k, v in out.items():
    print(f"{k:28s} dBLiMP {v['dblimp']['mean']:+.2f} sd {v['dblimp']['sd']:.2f} t95 [{v['dblimp']['t95'][0]:+.2f},{v['dblimp']['t95'][1]:+.2f}] neg {v['dblimp']['n_neg']}/3"
          f" | I {v['I']['mean']:+.1f} sd {v['I']['sd']:.1f} t95 [{v['I']['t95'][0]:+.1f},{v['I']['t95'][1]:+.1f}] neg {v['I']['n_neg']}/3")
