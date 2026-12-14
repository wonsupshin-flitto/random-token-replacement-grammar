"""Alternative sentence scoring: BLiMP accuracy and frequency interaction I under raw log-probability, SLOR (log-probability minus unigram log-probability, no length division),
and the critical span only (log-probability of the tokens that differ between the two sentences), for 97M/287M/935M and none/replace/mask/replace_mark.
Feeds tab:scoring. Input: per-sentence token log-probabilities in <base>/c1_dump/<run>.json.gz (dump_blimp_tokens.py) plus official predictions.json; output: one json (--save).
"""
import argparse, glob, gzip, json, os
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
SIZES = [("97m", "97m_"), ("287m", ""), ("935m", "935m_")]
CONDS = ["none", "replace", "mask", "replace_mark"]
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
gate = {"max_mismatch_frac": 0.0, "runs": 0, "text_mismatch": 0}


def official(run):
    for root in a.runs:
        for c in [run, run + "_k5"]:
            p = f"{root}/{c}/{P}"
            if os.path.exists(p):
                d = json.load(open(p)); pos = {}; o = []
                for u, g, b in L:
                    i = pos.get(u, 0); pos[u] = i + 1; o.append(d[u]["predictions"][i]["pred"].strip() == g)
                return np.array(o, bool)
    raise FileNotFoundError(run)


def crit_sum(t0, l0, t1):
    i = 0
    while i < min(len(t0), len(t1)) and t0[i] == t1[i]:
        i += 1
    j = 0
    while j < min(len(t0), len(t1)) - i and t0[-1 - j] == t1[-1 - j]:
        j += 1
    return float(np.sum(l0[i:len(l0) - j]))


def load(run):
    fn = f"{B}/c1_dump/{run}.json.gz"
    if not os.path.exists(fn):
        fn = f"{B}/c1_dump/{run}_k5.json.gz"
    items = json.load(gzip.open(fn, "rt"))
    by = {}
    for it in items:
        by.setdefault(it["uid"], []).append(it)
    pos = {}; S = {k: [] for k in ("raw", "slor", "crit")}
    for u, g, b in L:
        i = pos.get(u, 0); pos[u] = i + 1
        it = by[u][i]; comp = [c.strip() for c in it["completions"]]
        gi = it["label"]
        if comp[gi] != g or comp[1 - gi] != b:
            gate["text_mismatch"] += 1
        sg, sb = it["sents"][gi], it["sents"][1 - gi]
        tg, lg_, tb, lb = sg["tok"], np.array(sg["lp"]), sb["tok"], np.array(sb["lp"])
        S["raw"].append(lg_.sum() > lb.sum())
        S["slor"].append(lg_.sum() - lp[tg].sum() > lb.sum() - lp[tb].sum())
        S["crit"].append(crit_sum(tg, lg_, tb) > crit_sum(tb, lb, tg))
    S = {k: np.array(v, float) for k, v in S.items()}
    off = official(run)
    mm = float(np.mean(S["raw"].astype(bool) != off))
    gate["max_mismatch_frac"] = max(gate["max_mismatch_frac"], mm); gate["runs"] += 1
    return S


def sc(c):
    return 100 * float(np.mean([c[i].mean() for i in U]))


def I(x, y):
    D = x - y
    return 100 * float(D[adv].mean() - D[fav].mean())


def I_ci(xs, ys):
    D = np.mean(xs, 0) - np.mean(ys, 0); bs = []
    for _ in range(a.boot):
        s = np.concatenate([i[rng.integers(0, len(i), len(i))] for i in U])
        bs.append(D[s][adv[s]].mean() - D[s][fav[s]].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [100 * float(lo), 100 * float(hi)]


data = {}
for sz, pre in SIZES:
    for c in CONDS:
        data[(sz, c)] = [load(f"b_babylm10m_16k_{pre}{c}_s{s}") for s in SEEDS]

out = dict(n_pairs=len(L), n_adverse=int(adv.sum()), n_favorable=int(fav.sum()), scores={})
for scoring in ("raw", "slor", "crit"):
    res = {}
    for sz, _ in SIZES:
        x = {c: [d[scoring] for d in data[(sz, c)]] for c in CONDS}
        blimp = {c: [sc(v) for v in x[c]] for c in CONDS}
        rm = [p - q for p, q in zip(blimp["replace"], blimp["mask"])]
        res[sz] = dict(blimp=blimp, replace_minus_mask=rm, rm_mean=float(np.mean(rm)), rm_n_neg=sum(v < 0 for v in rm),
                       replace_minus_none=[p - q for p, q in zip(blimp["replace"], blimp["none"])],
                       mark_minus_replace=[p - q for p, q in zip(blimp["replace_mark"], blimp["replace"])],
                       I_replace_none=dict(seeds=[I(p, q) for p, q in zip(x["replace"], x["none"])], ci95=I_ci(x["replace"], x["none"])),
                       I_mask_none=dict(seeds=[I(p, q) for p, q in zip(x["mask"], x["none"])], ci95=I_ci(x["mask"], x["none"])),
                       I_mark_none=dict(seeds=[I(p, q) for p, q in zip(x["replace_mark"], x["none"])], ci95=I_ci(x["replace_mark"], x["none"])),
                       )
        for k in ("I_replace_none", "I_mask_none", "I_mark_none"):
            res[sz][k]["mean"] = float(np.mean(res[sz][k]["seeds"]))
    out["scores"][scoring] = res
out["gate"] = dict(gate, passed=gate["max_mismatch_frac"] <= 0.001 and gate["text_mismatch"] == 0)
json.dump(out, open(a.save, "w"), indent=1)
print(json.dumps(dict(gate=out["gate"]), indent=1))
for s in ("raw", "slor", "crit"):
    for z, _ in SIZES:
        r = out["scores"][s][z]
        print(s, z, "R-M", [round(v, 2) for v in r["replace_minus_mask"]], "R-N", round(float(np.mean(r["replace_minus_none"])), 2),
              "I(R,N)", round(r["I_replace_none"]["mean"], 1), [round(v, 1) for v in r["I_replace_none"]["ci95"]],
              "I(M,N)", round(r["I_mask_none"]["mean"], 1), "I(K,N)", round(r["I_mark_none"]["mean"], 1))
