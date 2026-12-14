"""Main results over model sizes (287M, 935M) and conditions: BLiMP / Zorro / FreqBLiMP scores, frequency interaction I, and validation loss.
Feeds tab:main and the Figure 1 inputs. Reads predictions.json of each run (and baseline grammar-benchmark predictions) plus metrics.jsonl;
writes scores.csv and main_table.json into --out.
"""
import argparse, csv, glob, json, os, re
import numpy as np
import sentencepiece as spm

ap = argparse.ArgumentParser()
ap.add_argument("--runs", action="extend", nargs="+", required=True, help="run-directory roots, searched in the order given")
ap.add_argument("--grammar-eval", required=True, help="folder with results/<run>__<last|best>/main/zero_shot/causal/blimp/<bench>/predictions.json for baseline Zorro/FreqBLiMP")
ap.add_argument("--blimp", required=True, help="folder with the blimp_filtered jsonl files")
ap.add_argument("--bench", required=True, help="parent folder of the zorro, freqblimp_head and freqblimp_tail jsonl folders")
ap.add_argument("--train-bin", required=True); ap.add_argument("--tok", required=True)
ap.add_argument("--vocab", type=int, default=16000); ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

BENCHES = ["blimp_filtered", "zorro", "freqblimp_head", "freqblimp_tail"]
SEEDS = [1337, 1338, 1339]
SCALES = {"287m": ["none", "replace", "mask", "replace_mark", "replace_unigram"], "935m": ["none", "replace", "mask", "replace_mark"]}
NEW = {("287m", "replace_mark"), ("287m", "replace_unigram"), ("935m", "replace_mark")}
P = "main/zero_shot/causal/blimp/{b}/predictions.json"


def run_name(scale, cond, seed):
    return f"b_babylm10m_16k_{'' if scale == '287m' else scale + '_'}{cond}_s{seed}"


def run_dir(run):
    for r in a.runs:
        for cand in [f"{r}/{run}", f"{r}/{run}_k5"]:
            if os.path.isdir(cand): return cand
    raise FileNotFoundError(run)


def pred_path(scale, cond, seed, pt, b):
    run = run_name(scale, cond, seed)
    p = f"{run_dir(run)}/babylm/results/hf_iter{pt}/{P.format(b=b)}"
    if os.path.exists(p): return p
    if b != "blimp_filtered" and (scale, cond) not in NEW:
        p = f"{a.grammar_eval}/results/{run}__{pt}/{P.format(b=b)}"
        if os.path.exists(p): return p
    raise FileNotFoundError(p)


ids = np.fromfile(a.train_bin, dtype=np.uint16)
cnt = np.bincount(ids, minlength=a.vocab).astype(np.float64) + 1.0
logpi = np.log(cnt / cnt.sum())
sp = spm.SentencePieceProcessor(model_file=a.tok)
uni = lambda s: float(logpi[sp.encode(s)].sum())

items = {}
for b in BENCHES:
    d = a.blimp if b == "blimp_filtered" else f"{a.bench}/{b}"
    L, seen = [], {}
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        stem = os.path.basename(f)[:-6]
        for l in open(f):
            r = json.loads(l); uid = r.get("UID", stem)
            assert seen.setdefault(uid, f) == f, f"UID {uid} spans two files"
            L.append((uid, r["sentence_good"].strip(), r["sentence_bad"].strip()))
    items[b] = dict(L=L, uid=np.array([x[0] for x in L]), du=np.array([uni(g) - uni(bd) for _, g, bd in L]))


def correctness(path, b):
    d = json.load(open(path)); pos, out = {}, []
    for uid, g, bd in items[b]["L"]:
        i = pos.get(uid, 0); pos[uid] = i + 1
        p = d[uid]["predictions"][i]["pred"].strip()
        assert p in (g, bd), f"{path}: {uid}#{i} prediction is not a sentence of the pair"
        out.append(p == g)
    assert all(len(d[u]["predictions"]) == n for u, n in pos.items()), path
    return np.array(out, dtype=np.int8)


def score(c, b):
    u = items[b]["uid"]
    return 100 * float(np.mean([c[u == k].mean() for k in np.unique(u)]))


def report_avg(path):
    t = open(os.path.join(os.path.dirname(path), "best_temperature_report.txt")).read()
    return float(re.search(r"### AVERAGE ACCURACY\s+([\d.]+)", t).group(1))


def val_loss(scale, cond, seed, pt):
    V = [json.loads(l) for l in open(f"{run_dir(run_name(scale, cond, seed))}/metrics.jsonl") if '"val_loss"' in l]
    return V[-1]["val_loss"] if pt == "last" else min(r["val_loss"] for r in V)


C, S, rows = {}, {}, []
for scale, conds in SCALES.items():
    for cond in conds:
        for seed in SEEDS:
            for pt in ["last", "best"]:
                vl = val_loss(scale, cond, seed, pt)
                for b in BENCHES:
                    path = pred_path(scale, cond, seed, pt, b)
                    c = correctness(path, b); s = score(c, b)
                    assert abs(s - report_avg(path)) < 0.015, f"{path}: recomputed {s:.3f} != reported {report_avg(path)}"  # the report is rounded to two decimals (64.185 -> 64.18)
                    k = (scale, cond, seed, pt, b); C[k] = c; S[k] = s
                    rows.append(dict(scale=scale, cond=cond, seed=seed, ckpt=pt, bench=b, score=round(s, 3), val_loss=round(vl, 5)))
with open(f"{a.out}/scores.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def diffs(scale, c1, c2, pt, b):
    return [S[(scale, c1, s, pt, b)] - S[(scale, c2, s, pt, b)] for s in SEEDS]


def interaction(scales, c1, c2, pt, b):
    """Per-pair delta = c1 - c2 (mean over same-seed pairs): mean on frequency-adverse pairs minus mean on frequency-favorable pairs, with an item bootstrap"""
    D = np.mean([C[(sc, c1, s, pt, b)].astype(float) - C[(sc, c2, s, pt, b)] for sc in scales for s in SEEDS], axis=0)
    du = items[b]["du"]; tie = np.abs(du) < 1e-6
    gb, gg = D[(du < 0) & ~tie], D[(du > 0) & ~tie]
    R = np.random.default_rng(0)
    bs = [gb[R.integers(0, len(gb), len(gb))].mean() - gg[R.integers(0, len(gg), len(gg))].mean() for _ in range(a.boot)]
    return dict(interaction_pp=100 * float(gb.mean() - gg.mean()),
                ci95_pp=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
                n_favor_bad=int(len(gb)), n_favor_good=int(len(gg)), n_tie=int(tie.sum()))


V = {}
v1 = {}
for sc in ["287m", "935m"]:
    d = diffs(sc, "replace_mark", "replace", "last", "blimp_filtered"); m = float(np.mean(d))
    v1[sc] = dict(diffs=d, mean=m)
V["V1"] = v1
v2 = interaction(["287m", "935m"], "replace_mark", "replace", "last", "blimp_filtered")
V["V2"] = dict(**v2)

sec = {}
for b in BENCHES:
    for pt in ["last", "best"]:
        t = {}
        for sc, conds in SCALES.items():
            t[sc] = {c: dict(mean=float(np.mean([S[(sc, c, s, pt, b)] for s in SEEDS])), seeds=[S[(sc, c, s, pt, b)] for s in SEEDS],
                             val_loss_mean=float(np.mean([val_loss(sc, c, s, pt) for s in SEEDS]))) for c in conds}
            pairs = [("replace_mark", "replace"), ("replace_mark", "none"), ("replace", "none"), ("mask", "none"), ("replace_mark", "mask")]
            if sc == "287m": pairs += [("replace_unigram", "replace"), ("replace_unigram", "none")]
            for c1, c2 in pairs:
                dd = diffs(sc, c1, c2, pt, b); t[sc][f"{c1}-{c2}"] = dict(diffs=dd, mean=float(np.mean(dd)))
            for c1, c2 in [("replace_mark", "replace"), ("replace", "none"), ("replace_mark", "none"), ("mask", "none")] + ([("replace_unigram", "none")] if sc == "287m" else []):
                t[sc][f"interaction_{c1}-{c2}"] = interaction([sc], c1, c2, pt, b)
        t["pooled_interaction_replace_mark-replace"] = interaction(["287m", "935m"], "replace_mark", "replace", pt, b)
        sec[f"{b}_{pt}"] = t
V["secondary"] = sec
json.dump(V, open(f"{a.out}/main_table.json", "w"), indent=1, ensure_ascii=False)

print("V1", {sc: ([round(x, 2) for x in v["diffs"]], round(v["mean"], 2)) for sc, v in v1.items()})
print("V2", round(v2["interaction_pp"], 2), [round(x, 2) for x in v2["ci95_pp"]])
for k, t in sec.items():
    print(k, {sc: {c: round(v["mean"], 2) for c, v in t[sc].items() if "-" in c and "interaction" not in c} for sc in ["287m", "935m"]})
    print("   inter", {sc: {c[12:]: round(v["interaction_pp"], 2) for c, v in t[sc].items() if c.startswith("interaction")} for sc in ["287m", "935m"]},
          "pooled mark-rep", round(t["pooled_interaction_replace_mark-replace"]["interaction_pp"], 2))
