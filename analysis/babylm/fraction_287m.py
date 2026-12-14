"""Random-token share points (0.01, 0.025, 0.05, 0.111, 0.25, 0.5, 0.75) at 287M, plus the first four points at 97M: per seed, relative position f of |I| between mask and replace,
BLiMP change against mask, and |I| against none (last checkpoint). Feeds the 287M fraction panel of Figure 3 and the text of the fraction sweep.
Reads predictions.json of each run (--base, --runs); writes one json to --save.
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


def run(pre, c, s):
    return corr(f"b_babylm10m_16k_{pre}{c}_s{s}")


def sc(c):
    return 100 * float(np.mean([c[i].mean() for i in U]))


def I(x, y):
    D = x - y
    return 100 * float(D[adv].mean() - D[fav].mean())


def I_ci(xs, ys):
    """I of the seed-averaged correctness difference, with a 95% interval from resampling items within each phenomenon"""
    D = np.mean(xs, 0) - np.mean(ys, 0); bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in U])
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [100 * float(lo), 100 * float(hi)]



# 287M small random-token shares, and the same points at 97M
def frac(pre, conds):
    n = [run(pre, "none", s) for s in SEEDS]; m = [run(pre, "mask", s) for s in SEEDS]; r = [run(pre, "replace", s) for s in SEEDS]
    Im = [abs(I(m[k], n[k])) for k in range(3)]; Ir = [abs(I(r[k], n[k])) for k in range(3)]
    res = dict(I_mask_vs_none=[I(m[k], n[k]) for k in range(3)], I_replace_vs_none=[I(r[k], n[k]) for k in range(3)],
               blimp_mask=[sc(v) for v in m])
    for c, sv in conds:
        x = [run(pre, c, s) for s in SEEDS]
        f = [(abs(I(x[k], n[k])) - Im[k]) / (Ir[k] - Im[k]) for k in range(3)]
        d = [sc(x[k]) - sc(m[k]) for k in range(3)]
        fm, dm = float(np.mean(f)), float(np.mean(d))
        res[c] = dict(s=sv, f=f, f_mean=fm, d_vs_mask=d, d_mean=dm, I_vs_none=[I(x[k], n[k]) for k in range(3)],
                      blimp=[sc(v) for v in x])
    return res

out = dict()
out["287m"] = frac("", [("mix9900", 0.01), ("mix9750", 0.025), ("mix9500", 0.05), ("mix8889", 0.111),
                         ("mix075", 0.25), ("mix050", 0.5), ("mix025", 0.75)])
out["97m_descriptive"] = frac("97m_", [("mix9900", 0.01), ("mix9750", 0.025), ("mix9500", 0.05), ("mix8889", 0.111)])
json.dump(out, open(a.save, "w"), indent=1)
for k in ("287m", "97m_descriptive"):
    print(k)
    for c in [c for c in ("mix9900", "mix9750", "mix9500", "mix8889", "mix075", "mix050", "mix025") if c in out[k]]:
        v = out[k][c]; print(" ", c, v["s"], "f", [round(x, 2) for x in v["f"]], round(v["f_mean"], 2), "d", [round(x, 2) for x in v["d_vs_mask"]], round(v["d_mean"], 2))
