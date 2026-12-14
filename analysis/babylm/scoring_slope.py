"""Slope of the sentence log-probability difference d = logp(good) - logp(bad) on the unigram log-probability difference du, fitted within each phenomenon (both centered),
per run, plus accuracy on frequency-adverse and frequency-favorable pairs under raw and SLOR scoring. Feeds the slope columns of tab:decomp.
Input: <base>/c1_dump/<run>.json.gz (dump_blimp_tokens.py); output: one json (--save).
"""
import argparse, gzip, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and c1_dump/"); ap.add_argument("--save", required=True)
a = ap.parse_args(); B = a.base
ids = np.fromfile(f"{B}/data_bin_babylm10m_16k/train.bin", dtype=np.uint16)
lp = np.log((np.bincount(ids, minlength=16000) + 1.0) / (len(ids) + 16000))
out = {}
for sz, pre in [("97m", "97m_"), ("287m", ""), ("935m", "935m_")]:
    for c in ["none", "replace", "mask", "replace_mark"]:
        for s in (1337, 1338, 1339):
            run = f"b_babylm10m_16k_{pre}{c}_s{s}"
            try: items = json.load(gzip.open(f"{B}/c1_dump/{run}.json.gz", "rt"))
            except FileNotFoundError: items = json.load(gzip.open(f"{B}/c1_dump/{run}_k5.json.gz", "rt"))
            u, d, du = [], [], []
            for it in items:
                g, b = it["sents"][it["label"]], it["sents"][1 - it["label"]]
                u.append(it["uid"]); d.append(sum(g["lp"]) - sum(b["lp"])); du.append(lp[g["tok"]].sum() - lp[b["tok"]].sum())
            u, d, du = np.array(u), np.array(d), np.array(du)
            dc, duc = d.copy(), du.copy()
            for k in np.unique(u):
                m = u == k; dc[m] -= d[m].mean(); duc[m] -= du[m].mean()
            beta = float((dc * duc).sum() / (duc * duc).sum())
            adv, fav = du < -1e-6, du > 1e-6
            acc = lambda x, m: 100 * float((x[m] > 0).mean())
            out[f"{sz}_{c}_s{s}"] = dict(beta=beta, raw_adv=acc(d, adv), raw_fav=acc(d, fav), slor_adv=acc(d - du, adv), slor_fav=acc(d - du, fav))
json.dump(out, open(a.save, "w"), indent=1)
for sz in ("97m", "287m", "935m"):
    for c in ["none", "replace", "mask", "replace_mark"]:
        v = [out[f"{sz}_{c}_s{s}"] for s in (1337, 1338, 1339)]
        f = lambda k: np.mean([x[k] for x in v])
        print(f"{sz:5s} {c:13s} beta {f('beta'):.3f}  raw adv/fav {f('raw_adv'):.1f}/{f('raw_fav'):.1f}  slor adv/fav {f('slor_adv'):.1f}/{f('slor_fav'):.1f}")
    for c in ["replace", "mask", "replace_mark"]:
        db = [out[f"{sz}_{c}_s{s}"]["beta"] - out[f"{sz}_none_s{s}"]["beta"] for s in (1337, 1338, 1339)]
        print(f"   beta({c}) - beta(none) per seed", [round(x, 3) for x in db])
