"""Frequency interaction controlled for phenomenon and sentence length: raw difference, within-phenomenon difference, and regression coefficients with phenomenon fixed effects
(plus length covariates), with item bootstrap intervals, for each size and condition pair. Feeds tab:covariate.
Reads predictions.json of the last checkpoint of each run (--runs); writes covariate.json into --out.
"""
import argparse, glob, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in the order given"); ap.add_argument("--blimp", required=True, help="folder with the blimp_filtered jsonl files")
ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--vocab", type=int, default=16000); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--min-group", type=int, default=20); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SEEDS = [1337, 1338, 1339]
SCALES = {"97m": ["none", "replace", "mask", "replace_mark", "replace_unigram"],
          "287m": ["none", "replace", "mask", "replace_mark", "replace_unigram"],
          "935m": ["none", "replace", "mask", "replace_mark"]}
P = "babylm/results/hf_iterlast/main/zero_shot/causal/blimp/blimp_filtered/predictions.json"

ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=a.vocab).astype(np.float64) + 1.0
logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)

L, seen = [], {}
for f in sorted(glob.glob(f"{a.blimp}/*.jsonl")):
    for l in open(f):
        r = json.loads(l); uid = r["UID"]
        assert seen.setdefault(uid, f) == f
        L.append((uid, r["sentence_good"].strip(), r["sentence_bad"].strip()))
uid = np.array([x[0] for x in L])
eg = [sp.encode(g) for _, g, _ in L]; eb = [sp.encode(b) for _, _, b in L]
du = np.array([logpi[g].sum() - logpi[b].sum() for g, b in zip(eg, eb)])
LEN = np.array([len(g) - len(b) for g, b in zip(eg, eb)], dtype=float)
LG = np.array([len(g) for g in eg], dtype=float)
keep = np.abs(du) >= 1e-6
FB = (du < 0).astype(float)


def run_dir(run):
    for r in a.runs:
        for c in [f"{r}/{run}", f"{r}/{run}_k5"]:
            if os.path.isdir(c): return c
    raise FileNotFoundError(run)


def correct(scale, cond, seed):
    run = f"b_babylm10m_16k_{'' if scale == '287m' else scale + '_'}{cond}_s{seed}"
    d = json.load(open(f"{run_dir(run)}/{P}")); pos, out = {}, []
    for u, g, b in L:
        i = pos.get(u, 0); pos[u] = i + 1
        p = d[u]["predictions"][i]["pred"].strip(); assert p in (g, b)
        out.append(p == g)
    return np.array(out, dtype=float)


C = {(sc, c, s): correct(sc, c, s) for sc, cs in SCALES.items() for c in cs for s in SEEDS}
U = np.unique(uid[keep]); uidx = {u: k for k, u in enumerate(U)}


def demean(x, g):
    """g holds integer phenomenon ids 0..K-1"""
    s = np.bincount(g, weights=x, minlength=len(U)); n = np.bincount(g, minlength=len(U))
    return x - (s / np.maximum(n, 1))[g]


def fit(D, X, g):
    """Least squares after phenomenon fixed effects (subtract the within-phenomenon mean). Returns the coefficient of the first column"""
    y = demean(D, g); Xd = np.column_stack([demean(X[:, j], g) for j in range(X.shape[1])])
    return np.linalg.lstsq(Xd, y, rcond=None)[0]


def analyse(sc, A, B):
    D = np.mean([C[(sc, A, s)] - C[(sc, B, s)] for s in SEEDS], axis=0)[keep]
    fb, g, ln, lg = FB[keep], np.array([uidx[u] for u in uid[keep]]), LEN[keep], LG[keep]
    raw = lambda d, f: d[f == 1].mean() - d[f == 0].mean()
    def within(d, f):
        num = den = 0.0
        for k in np.unique(g):
            m = g == k
            if (f[m] == 1).sum() < a.min_group or (f[m] == 0).sum() < a.min_group: continue
            n = m.sum(); num += n * raw(d[m], f[m]); den += n
        return num / den, den
    X1 = np.column_stack([fb, ln]); X2 = np.column_stack([fb, np.abs(ln), lg])
    est = dict(raw=raw(D, fb), within=within(D, fb)[0], beta=fit(D, X1, g)[0], beta_alt=fit(D, X2, g)[0],
               beta_uid_only=fit(D, fb[:, None], g)[0])
    R = np.random.default_rng(0); idx_by = [np.where(g == k)[0] for k in np.unique(g)]
    bs = {k: [] for k in est}
    for _ in range(a.boot):
        ix = np.concatenate([i[R.integers(0, len(i), len(i))] for i in idx_by])
        d, f, gg, l1, l2 = D[ix], fb[ix], g[ix], ln[ix], lg[ix]
        bs["raw"].append(raw(d, f))
        num = den = 0.0
        for k in np.unique(gg):
            m = gg == k
            if (f[m] == 1).sum() < a.min_group or (f[m] == 0).sum() < a.min_group: continue
            n = m.sum(); num += n * raw(d[m], f[m]); den += n
        bs["within"].append(num / den)
        bs["beta"].append(fit(d, np.column_stack([f, l1]), gg)[0])
        bs["beta_alt"].append(fit(d, np.column_stack([f, np.abs(l1), l2]), gg)[0])
        bs["beta_uid_only"].append(fit(d, f[:, None], gg)[0])
    return {k: dict(est=100 * v, ci95=[100 * float(np.percentile(bs[k], 2.5)), 100 * float(np.percentile(bs[k], 97.5))]) for k, v in est.items()} | \
        dict(n_items=int(keep.sum()), n_uid_within=int(sum(1 for k in np.unique(g) if (fb[g == k] == 1).sum() >= a.min_group and (fb[g == k] == 0).sum() >= a.min_group)))


CONTRASTS = [("replace", "none"), ("mask", "none"), ("replace_mark", "none"), ("replace_mark", "replace"), ("replace_unigram", "none")]
out = {"corr_FB_len": float(np.corrcoef(FB[keep], LEN[keep])[0, 1]),
       "share_FB": float(FB[keep].mean()), "res": {}}
for sc, cs in SCALES.items():
    for A, B in CONTRASTS:
        if A in cs and B in cs:
            out["res"][f"{sc}:{A}-{B}"] = analyse(sc, A, B)
json.dump(out, open(f"{a.out}/covariate.json", "w"), indent=1, ensure_ascii=False)
print("corr(FB, length difference)", round(out["corr_FB_len"], 3), "| FB share", round(out["share_FB"], 3))
for k, r in out["res"].items():
    print(f"{k:28s}", " ".join(f"{m} {r[m]['est']:+.2f} [{r[m]['ci95'][0]:+.2f},{r[m]['ci95'][1]:+.2f}]" for m in ["raw", "within", "beta_uid_only", "beta", "beta_alt"]), "uid", r["n_uid_within"])
