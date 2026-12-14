"""Second grammar benchmarks (Zorro, FreqBLiMP head and tail) for 97M/287M/935M: scores per run and checkpoint, seed-pair differences, and frequency interaction I
with item bootstrap intervals. Feeds tab:bench.
Reads predictions.json of each checkpoint (--results), the converted benchmark files (--bench) and metrics.jsonl (--metrics); writes benchmarks.json, scores.csv and correct_<bench>.json.gz into --out.
"""
import argparse, csv, glob, gzip, json, os, re
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--metrics", required=True)
ap.add_argument("--train-bin", required=True)
ap.add_argument("--tok", required=True)
ap.add_argument("--vocab", type=int, default=16000)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

BENCHES = ["zorro", "freqblimp_head", "freqblimp_tail"]
SEEDS = [1337, 1338, 1339]
SCALES = {"97m": ["none", "replace", "mask", "replace_mark", "replace_unigram"], "287m": ["none", "replace", "mask"], "935m": ["none", "replace", "mask"]}
P = "main/zero_shot/causal/blimp/{b}/predictions.json"


def run_name(scale, cond, seed):
    tag = "" if scale == "287m" else f"{scale}_"
    return f"b_babylm10m_16k_{tag}{cond}_s{seed}"


# unigram pi
ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=a.vocab).astype(np.float64) + 1.0
logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)
uni = lambda s: float(logpi[sp.encode(s)].sum())

# pairs: the pipeline writes predictions per UID in data-file order; without a UID the file name is used (Zorro)
items = {}
for b in BENCHES:
    L, seen = [], {}
    for f in sorted(glob.glob(f"{a.bench}/{b}/*.jsonl")):
        stem = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); uid = r.get("UID", stem)
            assert seen.setdefault(uid, f) == f, f"UID {uid} spans two files"
            L.append((uid, r["sentence_good"].strip(), r["sentence_bad"].strip()))
    uid_arr = np.array([x[0] for x in L])
    du = np.array([uni(g) - uni(bd) for _, g, bd in L])
    items[b] = dict(L=L, uid=uid_arr, du=du)


def correctness(path, b):
    d = json.load(open(path))
    pos, out = {}, []
    for uid, g, bd in items[b]["L"]:
        i = pos.get(uid, 0); pos[uid] = i + 1
        p = d[uid]["predictions"][i]["pred"].strip()
        assert p in (g, bd), f"{path}: {uid}#{i} prediction is not a sentence of the pair"
        out.append(p == g)
    assert all(len(d[u]["predictions"]) == n for u, n in pos.items()), path
    return np.array(out, dtype=np.int8)


def score(c, b):  # mean of per-phenomenon (UID) accuracy, the BabyLM way
    u = items[b]["uid"]
    return 100 * float(np.mean([c[u == k].mean() for k in np.unique(u)]))


def report_avg(path):
    t = open(os.path.join(os.path.dirname(path), "best_temperature_report.txt")).read()
    return float(re.search(r"### AVERAGE ACCURACY\s+([\d.]+)", t).group(1))


def val_loss(run, pt):
    V = [json.loads(l) for l in open(f"{a.metrics}/{run}/metrics.jsonl") if '"val_loss"' in l]
    return V[-1]["val_loss"] if pt == "last" else min(r["val_loss"] for r in V)


C, S, rows = {}, {}, []
for scale, conds in SCALES.items():
    for cond in conds:
        for seed in SEEDS:
            run = run_name(scale, cond, seed)
            for pt in ["last", "best"]:
                vl = val_loss(run, pt)
                for b in BENCHES:
                    path = f"{a.results}/{run}__{pt}/{P.format(b=b)}"
                    c = correctness(path, b); s = score(c, b)
                    assert abs(s - report_avg(path)) < 0.01, f"{path}: recomputed {s:.3f} != pipeline report {report_avg(path)}"
                    C[(scale, cond, seed, pt, b)] = c; S[(scale, cond, seed, pt, b)] = s
                    rows.append(dict(scale=scale, cond=cond, seed=seed, ckpt=pt, bench=b, score=round(s, 3), val_loss=round(vl, 5)))

with open(f"{a.out}/scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for b in BENCHES:
    with gzip.open(f"{a.out}/correct_{b}.json.gz", "wt") as f:
        json.dump({f"{run_name(k[0], k[1], k[2])}__{k[3]}": "".join(map(str, v)) for k, v in C.items() if k[4] == b}, f)


def diffs(scale, c1, c2, pt, b):  # score difference c1 - c2 of same-seed pairs
    return [S[(scale, c1, s, pt, b)] - S[(scale, c2, s, pt, b)] for s in SEEDS]


def interaction(pairs, b):
    """Mean pair delta (averaged over the seed pairs) on frequency-adverse pairs minus that on frequency-favorable pairs, with an item bootstrap"""
    D = np.mean([C[p1].astype(float) - C[p2] for p1, p2 in pairs], axis=0)
    du = items[b]["du"]; tie = np.abs(du) < 1e-6
    gb, gg = D[(du < 0) & ~tie], D[(du > 0) & ~tie]
    R = np.random.default_rng(0)
    bs = [gb[R.integers(0, len(gb), len(gb))].mean() - gg[R.integers(0, len(gg), len(gg))].mean() for _ in range(a.boot)]
    return dict(interaction_pp=100 * float(gb.mean() - gg.mean()),
                ci95_pp=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
                delta_favor_bad_pp=100 * float(gb.mean()), delta_favor_good_pp=100 * float(gg.mean()),
                n_favor_bad=int(len(gb)), n_favor_good=int(len(gg)), n_tie=int(tie.sum()))


def pairs_of(scales, c1, c2, pt, b):
    return [((sc, c1, s, pt, b), (sc, c2, s, pt, b)) for sc in scales for s in SEEDS]


V = {}
# validity of the none baseline on Zorro: scales with a mean below 55 are left out of the pooled quantities below
valid = {sc: float(np.mean([S[(sc, "none", s, "last", "zorro")] for s in SEEDS])) for sc in SCALES}
V["validity_none_zorro_last"] = {sc: dict(mean=m, valid=m >= 55) for sc, m in valid.items()}
VS = [sc for sc in SCALES if valid[sc] >= 55]

# Z1: replace - mask on Zorro, last checkpoint, all valid scales
dz = [d for sc in VS for d in diffs(sc, "replace", "mask", "last", "zorro")]
neg, n, mz = sum(d < 0 for d in dz), len(dz), float(np.mean(dz))
V["Z1"] = dict(pairs={sc: diffs(sc, "replace", "mask", "last", "zorro") for sc in VS}, n_neg=neg, n=n, mean=mz)

# Z2 (97M)
rn = diffs("97m", "replace", "none", "last", "zorro"); mr = diffs("97m", "replace_mark", "replace", "last", "zorro")
V["Z2"] = dict(replace_minus_none=rn, mark_minus_replace=mr)

# Z3
z3i = interaction(pairs_of(VS, "replace", "mask", "last", "zorro"), "zorro")
V["Z3"] = dict(**z3i)

# secondary quantities
sec = {}
for b in BENCHES:
    for pt in ["last", "best"]:
        t = {}
        for sc, conds in SCALES.items():
            t[sc] = {c: dict(mean=float(np.mean([S[(sc, c, s, pt, b)] for s in SEEDS])), seeds=[S[(sc, c, s, pt, b)] for s in SEEDS],
                             val_loss_mean=float(np.mean([val_loss(run_name(sc, c, s), pt) for s in SEEDS]))) for c in conds}
            for c1, c2 in [("replace", "mask"), ("replace", "none"), ("mask", "none")] + ([("replace_mark", "replace"), ("replace_unigram", "replace"), ("replace_mark", "none")] if sc == "97m" else []):
                t[sc][f"{c1}-{c2}"] = dict(diffs=diffs(sc, c1, c2, pt, b), mean=float(np.mean(diffs(sc, c1, c2, pt, b))))
            t[sc]["interaction_replace-mask"] = interaction(pairs_of([sc], "replace", "mask", pt, b), b)
            t[sc]["interaction_replace-none"] = interaction(pairs_of([sc], "replace", "none", pt, b), b)
        sec[f"{b}_{pt}"] = t
V["secondary"] = sec
V["unigram_favors_bad_frac"] = {b: float((items[b]["du"] < -1e-6).mean()) for b in BENCHES}
json.dump(V, open(f"{a.out}/benchmarks.json", "w"), indent=1, ensure_ascii=False)

print("validity", {k: round(v, 2) for k, v in valid.items()})
print("Z1", "negative", f"{neg}/{n}", "mean", round(mz, 2), {sc: [round(x, 2) for x in v] for sc, v in V["Z1"]["pairs"].items()})
print("Z2", "replace-none", [round(x, 2) for x in rn], "mark-replace", [round(x, 2) for x in mr])
print("Z3", round(z3i["interaction_pp"], 2), [round(x, 2) for x in z3i["ci95_pp"]])
for k, t in sec.items():
    print(k, {sc: {c: round(v["mean"], 2) for c, v in t[sc].items() if "-" in c and "interaction" not in c} for sc in t})
