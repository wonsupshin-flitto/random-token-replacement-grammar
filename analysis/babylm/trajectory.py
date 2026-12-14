"""Frequency interaction over training. Feeds fig:trajectory (Figure 2) through aggregates/trajectory.json.
For each size, condition and seed: BLiMP fast score and frequency interaction against NONE of the same seed at every saved
checkpoint (1,800-step grid, BLiMP fast set) and at the final checkpoint (full filtered predictions restricted to the fast pairs).
Also records validation loss at each point and the step of the minimum validation loss. Writes one json to --save.
"""
import argparse, glob, json, os
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and babylm_eval/")
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in order")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--save", required=True)
a = ap.parse_args()
B = a.base
SEEDS = [1337, 1338, 1339]
ED = f"{B}/babylm_eval/strict/evaluation_data"
STEPS = list(range(1800, 20700, 1800))  # 1800 .. 19800


def load_pairs(d):
    L = []
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        for l in open(f):
            r = json.loads(l); L.append((r["UID"], r["sentence_good"].strip(), r["sentence_bad"].strip()))
    return L


LF, LA = load_pairs(f"{ED}/fast_eval/blimp_fast"), load_pairs(f"{ED}/full_eval/blimp_filtered")
ids = np.fromfile(f"{B}/data_bin_babylm10m_16k/train.bin", dtype=np.uint16)
lp = np.log((np.bincount(ids, minlength=16000) + 1.0) / (len(ids) + 16000))
sp = spm.SentencePieceProcessor(model_file=f"{B}/data_bin_babylm10m_16k/tok_babylm_16k.model")
du = np.array([lp[sp.encode(g)].sum() - lp[sp.encode(b)].sum() for _, g, b in LF])
adv, fav = du < -1e-6, du > 1e-6
uid = np.array([x[0] for x in LF]); U = [np.where(uid == u)[0] for u in np.unique(uid)]
rng = np.random.default_rng(0)


def find(run):
    for root in a.runs:
        for c in [run, run + "_k5"]:
            if os.path.isdir(f"{root}/{c}/babylm/results"):
                return f"{root}/{c}"
    raise FileNotFoundError(run)


def correct(rd, hd, task, L):
    p = f"{rd}/babylm/results/{hd}/main/zero_shot/causal/blimp/{task}/predictions.json"
    d = json.load(open(p)); pos = {}; ok = {}
    for u, g, b in L:
        i = pos.get(u, 0); pos[u] = i + 1
        ok[(u, g, b)] = d[u]["predictions"][i]["pred"].strip() == g
    return np.array([ok[k] for k in LF], float)


def val_losses(rd):
    v = {}
    for l in open(f"{rd}/metrics.jsonl"):
        x = json.loads(l)
        if "val_loss" in x: v[x["iter"]] = x["val_loss"]
    return v


sc = lambda c: 100 * float(np.mean([c[i].mean() for i in U]))
I = lambda x, y: 100 * float((x - y)[adv].mean() - (x - y)[fav].mean())


def I_ci(xs, ys):
    D = np.mean(xs, 0) - np.mean(ys, 0); bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in U])
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return [100 * float(lo), 100 * float(hi)]


SCALES = [("97m", "97m_"), ("287m", ""), ("935m", "935m_")]
CONDS = ["none", "replace", "mask", "replace_mark"]
out = dict(n_pairs=len(LF), n_adverse=int(adv.sum()), n_favorable=int(fav.sum()), steps=STEPS + [20700], sizes={})
for sz, pre in SCALES:
    rd = {(c, s): find(f"b_babylm10m_16k_{pre}{c}_s{s}") for c in CONDS for s in SEEDS}
    X = {}
    for (c, s), d in rd.items():
        X[(c, s)] = [correct(d, f"hf_iter{k}", "blimp_fast", LF) for k in STEPS] + [correct(d, "hf_iterlast", "blimp_filtered", LA)]
    V = {k: val_losses(d) for k, d in rd.items()}
    R = dict(val_loss={}, min_step={}, blimp={}, I_vs_none={}, I_vs_none_ci={}, d_vs_none={})
    for c in CONDS:
        R["val_loss"][c] = [[V[(c, s)].get(k) for k in STEPS + [20700]] for s in SEEDS]
        R["min_step"][c] = [min(V[(c, s)], key=V[(c, s)].get) for s in SEEDS]
        R["blimp"][c] = [[sc(x) for x in X[(c, s)]] for s in SEEDS]
        if c == "none": continue
        R["I_vs_none"][c] = [[I(X[(c, s)][j], X[("none", s)][j]) for j in range(len(STEPS) + 1)] for s in SEEDS]
        R["d_vs_none"][c] = [[sc(X[(c, s)][j]) - sc(X[("none", s)][j]) for j in range(len(STEPS) + 1)] for s in SEEDS]
        R["I_vs_none_ci"][c] = [I_ci([X[(c, s)][j] for s in SEEDS], [X[("none", s)][j] for s in SEEDS]) for j in range(len(STEPS) + 1)]
    out["sizes"][sz] = R
    for c in CONDS[1:]:
        m = np.mean(R["I_vs_none"][c], 0)
        print(sz, c, "I(t)", " ".join(f"{v:+.1f}" for v in m))
    print(sz, "min_step", {c: R["min_step"][c] for c in CONDS})
json.dump(out, open(a.save, "w"), indent=1)
