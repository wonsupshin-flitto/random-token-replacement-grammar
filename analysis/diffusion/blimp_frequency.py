"""Frequency-aligned BLiMP interaction of public diffusion LMs (AR, MDLM, SEDD, Duo): accuracy and the interaction I with bootstrap intervals.

Inputs: gzipped score files from score_dlm_blimp.py, the BLiMP filtered jsonl directory, the training bin and tokenizer used for the frequency grouping
(unigram counts of the training bin with +1 smoothing, same definition as in the main text). Output: JSON and a printed summary.
"""
import argparse, gzip, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True, help="directory of the scored json.gz files")
ap.add_argument("--tag", default="full")
ap.add_argument("--ar-tag", default="full"); ap.add_argument("--seeds", type=int, nargs=2, default=[0, 1])
ap.add_argument("--blimp", required=True); ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--save", required=True)
a = ap.parse_args()

KINDS = ["ar", "mdlm", "sedd", "duo"]


def load(k, s):
    with gzip.open(f"{a.out_dir}/{a.ar_tag if k == 'ar' else a.tag}_{k}_s{s}.json.gz", "rt") as f:
        return json.load(f)


S0, S1 = a.seeds
R = {("ar", 0): load("ar", 0)}
for k in KINDS[1:]:
    for s in (0, 1):
        R[(k, s)] = load(k, (S0, S1)[s])
pairs = R[("ar", 0)]["pairs"]
key = [(p["uid"], p["k"]) for p in pairs]
for v in R.values():
    assert [(p["uid"], p["k"]) for p in v["pairs"]] == key, "pair order mismatch"

# frequency groups
import glob
sent = {}
for f in sorted(glob.glob(f"{a.blimp}/*.jsonl")):
    pos = {}
    for l in open(f):
        r = json.loads(l); u = r["UID"]; i = pos.get(u, 0); pos[u] = i + 1
        sent[(u, i)] = (r["sentence_good"].strip(), r["sentence_bad"].strip())
ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=16000).astype(np.float64) + 1.0
logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)
du = np.array([logpi[sp.encode(sent[k][0])].sum() - logpi[sp.encode(sent[k][1])].sum() for k in key])
tie = np.abs(du) < 1e-6
adv, fav = (du < 0) & ~tie, (du > 0) & ~tie
uid = np.array([k[0] for k in key])
rng = np.random.default_rng(0)


def arr(v, f):
    return np.array([p[f] for p in v["pairs"]], dtype=np.float64)


def choose(ng, nb):
    """The sentence with the lower NLL counts as correct. Ties are broken at random."""
    c = (ng < nb).astype(float)
    t = ng == nb
    c[t] = rng.integers(0, 2, t.sum())
    return c


def nll(k, per_token=False):
    if k == "ar":
        g, b = arr(R[(k, 0)], "nll_good"), arr(R[(k, 0)], "nll_bad")
    else:
        g = (arr(R[(k, 0)], "nll_good") + arr(R[(k, 1)], "nll_good")) / 2
        b = (arr(R[(k, 0)], "nll_bad") + arr(R[(k, 1)], "nll_bad")) / 2
    if per_token:
        g, b = g / arr(R[(k, 0)], "len_good"), b / arr(R[(k, 0)], "len_bad")
    return g, b


C = {k: choose(*nll(k)) for k in KINDS}
Cpt = {k: choose(*nll(k, True)) for k in KINDS}
U = np.unique(uid); idx_by_u = [np.where(uid == u)[0] for u in U]


def score(c):
    return 100 * float(np.mean([c[i].mean() for i in idx_by_u]))


def inter(c1, c2):
    D = c1 - c2
    point = 100 * float(D[adv].mean() - D[fav].mean())
    bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in idx_by_u])  # resample within phenomenon
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(I_pp=point, ci95_pp=[100 * float(lo), 100 * float(hi)],
                d_adv_pp=100 * float(D[adv].mean()), d_fav_pp=100 * float(D[fav].mean()))


out = dict(n_pairs=len(key), n_adverse=int(adv.sum()), n_favorable=int(fav.sum()), n_tie=int(tie.sum()))
out["seed_agreement"] = {k: float(np.mean(choose(arr(R[(k, 0)], "nll_good"), arr(R[(k, 0)], "nll_bad"))
                                            == choose(arr(R[(k, 1)], "nll_good"), arr(R[(k, 1)], "nll_bad")))) for k in KINDS[1:]}
out["blimp"] = {k: score(C[k]) for k in KINDS}
out["blimp_per_token"] = {k: score(Cpt[k]) for k in KINDS}
out["meta"] = {f"{k}_s{s}": {x: v["meta"][x] for x in ["global_step", "ema_num_updates", "saved_config", "nll_per_token_good", "seconds", "n_t"]} for (k, s), v in R.items()}
I = {}
for c1, c2 in [("duo", "mdlm"), ("duo", "ar"), ("mdlm", "ar"), ("sedd", "ar"), ("duo", "sedd")]:
    I[f"{c1}-{c2}"] = inter(C[c1], C[c2])
    I[f"{c1}-{c2}_per_token"] = inter(Cpt[c1], Cpt[c2])
out["interaction"] = I
os.makedirs(os.path.dirname(a.save), exist_ok=True)
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ["seed_agreement", "blimp", "blimp_per_token"]}, ensure_ascii=False))
for k, v in I.items():
    print(k, "I %.2f [%.2f, %.2f] adv %.2f fav %.2f" % (v["I_pp"], *v["ci95_pp"], v["d_adv_pp"], v["d_fav_pp"]))
