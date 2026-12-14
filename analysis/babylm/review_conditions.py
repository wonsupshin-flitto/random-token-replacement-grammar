"""Extra conditions at the last checkpoint: marked unigram replacement (97M, 287M), unigram replacement at 935M, corruption rates 0.05 and 0.30 at 97M,
cosine learning-rate decay at 97M, and the 287M random-token share points. Per condition pair: BLiMP difference per seed, frequency interaction I with a bootstrap interval.
Feeds tab:robust and the corresponding text. Reads predictions.json of each run (--base, --runs); writes one json to --save.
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


def cond(pre, c):
    xs = [run(pre, c, s) for s in SEEDS]
    return xs, [sc(x) for x in xs]


def delta(pre, c1, c2):
    """Per-seed BLiMP difference and I(c1, c2)"""
    x1, s1 = cond(pre, c1); x2, s2 = cond(pre, c2)
    d = [p - q for p, q in zip(s1, s2)]
    i = [I(p, q) for p, q in zip(x1, x2)]
    return dict(d_pp=d, d_mean=float(np.mean(d)), n_pos=sum(v > 0 for v in d), n_neg=sum(v < 0 for v in d),
                I_pp=i, I_mean=float(np.mean(i)), I_ci95=I_ci(x1, x2))


out = dict(n_pairs=len(L), n_adverse=int(adv.sum()), n_favorable=int(fav.sum()))
out["blimp"] = {}
for pre, cs in [("97m_", ["none", "replace", "mask", "replace_mark", "replace_unigram", "replace_unigram_mark",
                          "p05_replace", "p05_mask", "p05_replace_mark", "p30_replace", "p30_mask", "p30_replace_mark",
                          "cos_none", "cos_replace", "cos_mask", "cos_replace_mark"]),
                ("", ["none", "replace", "mask", "replace_mark", "replace_unigram", "replace_unigram_mark", "mix9500", "mix8889"]),
                ("935m_", ["none", "replace", "mask", "replace_unigram"])]:
    for c in cs:
        out["blimp"][f"{pre or '287m_'}{c}"] = cond(pre, c)[1]

# E1
e1 = {}
for sz, pre in [("97m", "97m_"), ("287m", "")]:
    dm = delta(pre, "replace_unigram_mark", "replace_unigram")
    iu = delta(pre, "replace_unigram", "none"); ium = delta(pre, "replace_unigram_mark", "none")
    e1[sz] = dict(mark_minus_unigram=dm, unigram_vs_none=iu, unigram_mark_vs_none=ium)
out["E1"] = e1

# E2
out["E2"] = dict(unigram_vs_none=delta("935m_", "replace_unigram", "none"), replace_vs_none=delta("935m_", "replace", "none"),
                 unigram_vs_replace=delta("935m_", "replace_unigram", "replace"))


# E3, E4
e3 = {}
# the E3 baseline is the constant-schedule 97M none
for p in ("p05", "p30"):
    pre = f"97m_{p}_"
    xs_r = [run(pre, "replace", s) for s in SEEDS]; xs_m = [run(pre, "mask", s) for s in SEEDS]
    xs_k = [run(pre, "replace_mark", s) for s in SEEDS]; xs_n = [run("97m_", "none", s) for s in SEEDS]
    def dd(x1, x2):
        d = [sc(p_) - sc(q) for p_, q in zip(x1, x2)]; i = [I(p_, q) for p_, q in zip(x1, x2)]
        return dict(d_pp=d, d_mean=float(np.mean(d)), n_pos=sum(v > 0 for v in d), n_neg=sum(v < 0 for v in d),
                    I_pp=i, I_mean=float(np.mean(i)), I_ci95=I_ci(x1, x2))
    rn_, mr_, mn_ = dd(xs_r, xs_n), dd(xs_k, xs_r), dd(xs_m, xs_n)
    e3[p] = dict(replace_vs_none=rn_, mark_vs_replace=mr_, mask_vs_none=mn_, mark_vs_none=dd(xs_k, xs_n))
out["E3"] = e3

xs = {c: [run("97m_cos_", c, s) for s in SEEDS] for c in ["none", "replace", "mask", "replace_mark"]}
def dd2(c1, c2):
    x1, x2 = xs[c1], xs[c2]
    d = [sc(p_) - sc(q) for p_, q in zip(x1, x2)]; i = [I(p_, q) for p_, q in zip(x1, x2)]
    return dict(d_pp=d, d_mean=float(np.mean(d)), n_pos=sum(v > 0 for v in d), n_neg=sum(v < 0 for v in d),
                I_pp=i, I_mean=float(np.mean(i)), I_ci95=I_ci(x1, x2))
rn_, mr_, mn_ = dd2("replace", "none"), dd2("replace_mark", "replace"), dd2("mask", "none")
e4 = dict(replace_vs_none=rn_, mark_vs_replace=mr_, mask_vs_none=mn_, mark_vs_none=dd2("replace_mark", "none"))
cn = [run("97m_cos_", "none", s) for s in SEEDS]; n0 = [run("97m_", "none", s) for s in SEEDS]
e4["cos_none_vs_const_none_d_pp"] = [sc(p_) - sc(q) for p_, q in zip(cn, n0)]
out["E4"] = e4

# E5 (287M)
n = [run("", "none", s) for s in SEEDS]; m = [run("", "mask", s) for s in SEEDS]; r = [run("", "replace", s) for s in SEEDS]
e5 = {}
for c, sv in [("mix9500", 0.05), ("mix8889", 0.111)]:
    x = [run("", c, s) for s in SEEDS]
    f = [(abs(I(x[k], n[k])) - abs(I(m[k], n[k]))) / (abs(I(r[k], n[k])) - abs(I(m[k], n[k]))) for k in range(3)]
    e5[c] = dict(s=sv, f=f, f_mean=float(np.mean(f)), I_vs_none=[I(x[k], n[k]) for k in range(3)],
                 blimp=[sc(v) for v in x])
e5["I_mask_vs_none"] = [I(m[k], n[k]) for k in range(3)]; e5["I_replace_vs_none"] = [I(r[k], n[k]) for k in range(3)]
out["E5"] = e5

os.makedirs(os.path.dirname(a.save), exist_ok=True)
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print("E1", {z: (e1[z]["mark_minus_unigram"]["d_pp"], e1[z]["unigram_vs_none"]["I_mean"], e1[z]["unigram_mark_vs_none"]["I_mean"]) for z in ("97m", "287m")})
print("E2", {k: (v["d_pp"], v["I_mean"], v["I_ci95"]) for k, v in out["E2"].items()})
for p in ("p05", "p30"):
    print("E3", p, {k: (e3[p][k]["d_pp"], e3[p][k]["I_mean"]) for k in ("replace_vs_none", "mark_vs_replace", "mask_vs_none", "mark_vs_none")})
print("E4", {k: (e4[k]["d_pp"], e4[k]["I_mean"]) for k in ("replace_vs_none", "mark_vs_replace", "mask_vs_none", "mark_vs_none")}, e4["cos_none_vs_const_none_d_pp"])
print("E5", {c: (e5[c]["f"], e5[c]["f_mean"], e5[c]["blimp"]) for c in ("mix9500", "mix8889")}, e5["I_mask_vs_none"], e5["I_replace_vs_none"])
