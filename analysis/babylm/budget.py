"""Training-budget comparison: lowest-validation-loss checkpoint, the last checkpoint inside the official data budget (9,000 steps), and the end of the budget (20,700 steps).
Feeds tab:budget and the 9,000-step row of tab:robust. All three points use the 13,400-pair BLiMP fast set (filtered predictions restricted to the same pairs).
Reads predictions.json and best_temperature_report.txt of each run (--base, --runs); writes one json to --save.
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
ED = f"{B}/babylm_eval/strict/evaluation_data"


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
PT = {"best": ("hf_iterbest", "blimp_filtered", LA), "b9000": ("hf_iter9000", "blimp_fast", LF), "last": ("hf_iterlast", "blimp_filtered", LA)}
gate = {"uid_acc_mismatch": 0, "runs_checked": 0, "n_pairs": set()}


def corr(run, pt):
    hd, task, L = PT[pt]
    rel = f"babylm/results/{hd}/main/zero_shot/causal/blimp/{task}"
    for root in a.runs:
        for c in [run, run + "_k5"]:
            p = f"{root}/{c}/{rel}/predictions.json"
            if not os.path.exists(p):
                continue
            d = json.load(open(p)); pos = {}; key2ok = {}
            for u, g, b in L:
                i = pos.get(u, 0); pos[u] = i + 1
                key2ok[(u, g, b)] = d[u]["predictions"][i]["pred"].strip() == g
            o = np.array([key2ok[k] for k in LF], float)
            gate["n_pairs"].add(len(o))
            if pt == "b9000":                           # check: per-phenomenon accuracy equals the report's UID accuracy
                rep = {}
                for l in open(f"{root}/{c}/{rel}/best_temperature_report.txt"):
                    if ":" in l and not l.startswith(("TEMPERATURE", "#")):
                        k_, v_ = l.rsplit(":", 1)
                        try: rep[k_.strip()] = float(v_)
                        except ValueError: pass
                for u_, idx in zip(np.unique(uid), U):
                    if u_ in rep and abs(round(100 * o[idx].mean(), 2) - rep[u_]) > 0.011:
                        gate["uid_acc_mismatch"] += 1
                gate["runs_checked"] += 1
            return o
    raise FileNotFoundError(f"{run} {pt}")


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


def comp(x1, x2):
    d = [sc(p) - sc(q) for p, q in zip(x1, x2)]; i = [I(p, q) for p, q in zip(x1, x2)]
    return dict(d_pp=d, d_mean=float(np.mean(d)), n_pos=sum(v > 0 for v in d), n_neg=sum(v < 0 for v in d),
                I_pp=i, I_mean=float(np.mean(i)), I_ci95=I_ci(x1, x2))


SCALES = [("97m", "97m_", ["replace_unigram", "replace_unigram_mark"]), ("287m", "", ["replace_unigram", "replace_unigram_mark"]),
          ("935m", "935m_", ["replace_unigram"])]
out = dict(n_pairs=len(LF), n_adverse=int(adv.sum()), n_favorable=int(fav.sum()), points={})
for pt in PT:
    res = {}
    for sz, pre, extra in SCALES:
        X = {c: [corr(f"b_babylm10m_16k_{pre}{c}_s{s}", pt) for s in SEEDS] for c in ["none", "replace", "mask", "replace_mark"] + extra}
        r = dict(blimp={c: [sc(x) for x in X[c]] for c in X},
                 replace_vs_none=comp(X["replace"], X["none"]), mark_vs_replace=comp(X["replace_mark"], X["replace"]),
                 mask_vs_none=comp(X["mask"], X["none"]), mark_vs_none=comp(X["replace_mark"], X["none"]))
        for c in extra:
            r[f"{c}_vs_none"] = comp(X[c], X["none"])
        res[sz] = r
    out["points"][pt] = res
    print(pt, {sz: (round(np.mean(r["blimp"]["none"]), 2), [round(v, 2) for v in r["replace_vs_none"]["d_pp"]],
                    round(r["replace_vs_none"]["I_mean"], 2), r["replace_vs_none"]["I_ci95"], [round(v, 2) for v in r["mark_vs_replace"]["d_pp"]]) for sz, r in res.items()}, flush=True)
gate["n_pairs"] = sorted(gate["n_pairs"]); out["gate"] = gate
os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
print("gate", gate)
