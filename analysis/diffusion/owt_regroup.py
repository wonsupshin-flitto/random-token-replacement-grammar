"""Regroup BLiMP pairs by OpenWebText unigram frequency and recompute the interaction I (descriptive).

Scores, I and bootstrap use the same definitions as blimp_frequency.py. Inputs: score files of score_dlm_blimp.py, the unigram counts of owt_unigram.py,
the BLiMP filtered jsonl directory, the training bin and tokenizer for the BabyLM grouping; output: JSON and a printed summary.
"""
import argparse, glob, gzip, json, os
import numpy as np
import sentencepiece as spm
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True); ap.add_argument("--owt", required=True)
ap.add_argument("--blimp", required=True); ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--save", required=True)
a = ap.parse_args()

TAGS = {"ar": ("full", [0]), "mdlm": ("full2048", [2, 3]), "sedd": ("full2048", [2, 3]), "duo": ("full2048", [2, 3])}


def load(tag, k, s):
    with gzip.open(f"{a.out_dir}/{tag}_{k}_s{s}.json.gz", "rt") as f:
        return json.load(f)["pairs"]


R = {k: [load(tag, k, s) for s in ss] for k, (tag, ss) in TAGS.items()}
key = [(p["uid"], p["k"]) for p in R["ar"][0]]
for v in R.values():
    for p in v:
        assert [(x["uid"], x["k"]) for x in p] == key, "pair order mismatch"

sent = {}
for f in sorted(glob.glob(f"{a.blimp}/*.jsonl")):
    pos = {}
    for l in open(f):
        r = json.loads(l); u = r["UID"]; i = pos.get(u, 0); pos[u] = i + 1
        sent[(u, i)] = (r["sentence_good"].strip(), r["sentence_bad"].strip())

# OWT unigrams (GPT-2, same tokenization as in scoring)
c = np.load(a.owt)
sh = {k: c[k].astype(np.float64) for k in c.files}
both = np.all([v >= 100 for v in sh.values()], 0)
stab = float(np.corrcoef(*[np.log(v[both]) for v in sh.values()])[0, 1])
cnt = sum(sh.values()) + 1.0
lp_owt = np.log(cnt / cnt.sum())
gt = AutoTokenizer.from_pretrained("gpt2")
enc = lambda s: gt(s, add_special_tokens=False)["input_ids"]
du_owt = np.array([lp_owt[enc(sent[k][0])].sum() - lp_owt[enc(sent[k][1])].sum() for k in key])

# BabyLM grouping (same as blimp_frequency.py)
ids = np.fromfile(a.train_bin, dtype=np.uint16)
lp_b = np.log((np.bincount(ids, minlength=16000).astype(np.float64) + 1.0) / (len(ids) + 16000))
sp = spm.SentencePieceProcessor(model_file=a.tok)
du_b = np.array([lp_b[sp.encode(sent[k][0])].sum() - lp_b[sp.encode(sent[k][1])].sum() for k in key])

uid = np.array([k[0] for k in key]); U = [np.where(uid == u)[0] for u in np.unique(uid)]
rng = np.random.default_rng(0)


def choose(ng, nb):
    c = (ng < nb).astype(float); t = ng == nb; c[t] = rng.integers(0, 2, t.sum()); return c


C = {}
for k, v in R.items():
    g = np.mean([[x["nll_good"] for x in p] for p in v], 0); b = np.mean([[x["nll_bad"] for x in p] for p in v], 0)
    C[k] = choose(g, b)


def inter(c1, c2, du, sub=None):
    tie = np.abs(du) < 1e-6
    adv, fav = (du < 0) & ~tie, (du > 0) & ~tie
    if sub is not None:
        adv, fav = adv & sub, fav & sub
    D = c1 - c2
    point = 100 * float(D[adv].mean() - D[fav].mean()); bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in U])
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(I_pp=point, ci95_pp=[100 * float(lo), 100 * float(hi)], n_adv=int(adv.sum()), n_fav=int(fav.sum()),
                d_adv_pp=100 * float(D[adv].mean()), d_fav_pp=100 * float(D[fav].mean()))


nb = lambda du: dict(adverse=int((du < -1e-6).sum()), favorable=int((du > 1e-6).sum()), tie=int((np.abs(du) < 1e-6).sum()))
untied = (np.abs(du_owt) >= 1e-6) & (np.abs(du_b) >= 1e-6)
same = untied & (np.sign(du_owt) == np.sign(du_b)); diff = untied & (np.sign(du_owt) != np.sign(du_b))
out = dict(owt_shards=c.files, owt_tokens=int(sum(v.sum() for v in sh.values())),
           owt_shard_logcount_corr=stab, owt_shard_corr_n_tokens=int(both.sum()),
           groups_owt=nb(du_owt), groups_babylm=nb(du_b),
           sign_agree_frac=float(same.sum() / untied.sum()), n_sign_disagree=int(diff.sum()))
out["interaction_owt"] = {}; out["interaction_disagree_owt"] = {}
for c1, c2 in [("duo", "mdlm"), ("duo", "ar"), ("mdlm", "ar"), ("sedd", "ar"), ("duo", "sedd")]:
    out["interaction_owt"][f"{c1}-{c2}"] = inter(C[c1], C[c2], du_owt)
    out["interaction_disagree_owt"][f"{c1}-{c2}"] = inter(C[c1], C[c2], du_owt, diff)
os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: out[k] for k in ["owt_tokens", "owt_shard_logcount_corr", "owt_shard_corr_n_tokens", "groups_owt", "groups_babylm",
                                      "sign_agree_frac", "n_sign_disagree"]}, ensure_ascii=False))
for name in ["interaction_owt", "interaction_disagree_owt"]:
    for k, v in out[name].items():
        print(name, k, "I %.2f [%.2f, %.2f] adv %.2f fav %.2f (n %d/%d)" % (v["I_pp"], *v["ci95_pp"], v["d_adv_pp"], v["d_fav_pp"], v["n_adv"], v["n_fav"]))
