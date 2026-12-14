"""Noise check of the frequency-aligned BLiMP interaction I (a supplementary check).
(1) I between the choice made by a single seed and the choice made by the two-seed average, at the same number of time samples
(2) agreement between the choice made by the mean over 512 time samples and by the mean over 2,048, and I between the two
The frequency grouping and the definition of I are the same as in blimp_frequency.py. Inputs: score files of score_dlm_blimp.py; output: JSON.
"""
import argparse, glob, gzip, json
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--blimp", required=True); ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--save", required=True)
a = ap.parse_args()

RUNS = {512: ("full", (0, 1)), 2048: ("full2048", (2, 3))}


def load(tag, k, s):
    with gzip.open(f"{a.out_dir}/{tag}_{k}_s{s}.json.gz", "rt") as f:
        return json.load(f)["pairs"]


ref = load("full", "ar", 0)
key = [(p["uid"], p["k"]) for p in ref]
sent = {}
for f in sorted(glob.glob(f"{a.blimp}/*.jsonl")):
    pos = {}
    for l in open(f):
        r = json.loads(l); u = r["UID"]; i = pos.get(u, 0); pos[u] = i + 1
        sent[(u, i)] = (r["sentence_good"].strip(), r["sentence_bad"].strip())
ids = np.fromfile(a.train_bin, dtype=np.uint16)
logpi = np.log((np.bincount(ids, minlength=16000).astype(np.float64) + 1.0) / (len(ids) + 16000))
sp = spm.SentencePieceProcessor(model_file=a.tok)
du = np.array([logpi[sp.encode(sent[k][0])].sum() - logpi[sp.encode(sent[k][1])].sum() for k in key])
tie = np.abs(du) < 1e-6
adv, fav = (du < 0) & ~tie, (du > 0) & ~tie
rng = np.random.default_rng(0)


def choose(ng, nb):
    c = (ng < nb).astype(float); t = ng == nb; c[t] = rng.integers(0, 2, t.sum()); return c


def I(c1, c2):
    D = c1 - c2
    return 100 * float(D[adv].mean() - D[fav].mean())


out = {}
for k in ("mdlm", "sedd", "duo"):
    g, b = {}, {}
    for n, (tag, ss) in RUNS.items():
        P = [load(tag, k, s) for s in ss]
        for p in P:
            assert [(x["uid"], x["k"]) for x in p] == key, "pair order mismatch"
        g[n] = [np.array([x["nll_good"] for x in p]) for p in P]
        b[n] = [np.array([x["nll_bad"] for x in p]) for p in P]
    avg = {n: choose((g[n][0] + g[n][1]) / 2, (b[n][0] + b[n][1]) / 2) for n in RUNS}
    one = {n: choose(g[n][0], b[n][0]) for n in RUNS}
    out[k] = dict(
        I_single_minus_avg={str(n): I(one[n], avg[n]) for n in RUNS},
        agree_512avg_2048avg=float(np.mean(avg[512] == avg[2048])),
        I_512avg_minus_2048avg=I(avg[512], avg[2048]),
    )
json.dump(out, open(a.save, "w"), indent=1)
print(json.dumps(out, indent=1))
