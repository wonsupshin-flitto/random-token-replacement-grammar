"""Per-pair BLiMP analysis of one condition against NONE: accuracy change on frequency-adverse and
frequency-favorable pairs, the frequency interaction I with a pair bootstrap, and the change by quintile of the
unigram difference. Called by fraction_97m.py and unigram_replacement_97m.py.

Usage:
  python item_analysis.py --data EVAL_DATA_DIR --train-bin train.bin --tok tok.model \
      --pred none_best=PATH none_last=PATH replace_best=PATH replace_last=PATH --out OUT.json
"""
import argparse, glob, gzip, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--train-bin", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--vocab", type=int, default=16000)
ap.add_argument("--pred", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--cond", default="replace")  # condition compared with NONE (prefix of the --pred keys)
a = ap.parse_args()

# unigram pi: token counts of the training bin plus one
ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=a.vocab).astype(np.float64) + 1.0
logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)
uni = lambda s: float(logpi[sp.encode(s)].sum())

pairs = []  # (uid, idx, good, bad, d_u)
for f in sorted(glob.glob(f"{a.data}/*.jsonl")):
    for i, l in enumerate(open(f)):
        r = json.loads(l); uid = r["UID"]
        pairs.append((uid, i, r["sentence_good"], r["sentence_bad"], uni(r["sentence_good"]) - uni(r["sentence_bad"])))

def load_correct(path):
    d = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))  # {UID: {"predictions": [{"id", "pred"}, ...]}}, in data-file order
    out, bad = {}, 0
    for uid, i, g, b, _ in pairs:
        p = d[uid]["predictions"][i]["pred"].strip()
        if p == g.strip(): out[(uid, i)] = True
        elif p == b.strip(): out[(uid, i)] = False
        else: bad += 1
    assert bad == 0, f"{path}: {bad} predictions match neither sentence of the pair"
    return out

C = {k: load_correct(v) for k, v in (x.split("=", 1) for x in a.pred)}
keys = [(p[0], p[1]) for p in pairs]
du = np.array([p[4] for p in pairs])
tie = np.abs(du) < 1e-6  # pairs with the same words in a different order (unigram difference 0)
favor_bad = (du < 0) & ~tie
favor_good = (du > 0) & ~tie
res = {"n_pairs": len(pairs), "frac_unigram_favors_bad": float(favor_bad.mean()), "frac_tie": float(tie.mean()),
       "unigram_only_accuracy": float((du > 0).mean())}

def acc(name, mask):
    return float(np.mean([C[name][k] for k, m in zip(keys, mask) if m]))

for pt in ["best", "last"]:
    n, r = f"none_{pt}", f"{a.cond}_{pt}"
    if n not in C or r not in C: continue
    diff = np.array([C[r][k] - C[n][k] for k in keys], dtype=float)  # +1 only the condition is right, -1 only NONE is right
    row = {}
    for lab, m in [("all", np.ones_like(favor_bad)), ("unigram_favors_good", favor_good), ("unigram_tie", tie), ("unigram_favors_bad", favor_bad)]:
        row[lab] = dict(n=int(m.sum()), acc_none=acc(n, m), **{f"acc_{a.cond}": acc(r, m)}, delta_pp=100 * float(diff[m].mean()))
    # interaction: change on frequency-adverse minus change on frequency-favorable pairs, pair bootstrap
    gb, gg = diff[favor_bad], diff[favor_good]
    obs = gb.mean() - gg.mean()
    R = np.random.default_rng(0)
    bs = [gb[R.integers(0, len(gb), len(gb))].mean() - gg[R.integers(0, len(gg), len(gg))].mean() for _ in range(a.boot)]
    row["interaction_pp"] = 100 * float(obs)
    row["interaction_ci95_pp"] = [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
    # change by quintile of the unigram difference d_u
    nt = ~tie
    q = np.quantile(du[nt], [0, .2, .4, .6, .8, 1])
    row["by_du_quintile_excl_tie"] = [dict(lo=float(q[j]), hi=float(q[j + 1]),
                                  delta_pp=100 * float(diff[nt & (du >= q[j]) & (du <= q[j + 1])].mean()))
                             for j in range(5)]
    res[pt] = row
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
