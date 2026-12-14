"""Bootstrap interval for the difference of the frequency coefficient b_logpi between conditions (feeds tab:weight).

Uses the same fit as mixture_fit.py (5x5 bins, per-bin w, weighted regression): for each seed it resamples the identifiable positions with
replacement 2,000 times and refits. The two conditions of a pair use the same resampled positions (paired comparison).
Inputs: context_mixture.py outputs in --dir; output: JSON with estimates and 95% intervals.
"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--save", required=True)
ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
WG = np.linspace(0, 1, 101); lg = lambda w: np.log(w / (1 - w)); NB = 5
def load(n, s):
    d = np.load(f"{a.dir}/{n}_s{s}.npz"); return {k: d[k] for k in ("surp", "lpa", "cov", "klPR", "mixR")}
def bpi(s, u, curve):
    es = np.quantile(s, np.linspace(0, 1, NB + 1)[1:-1]); eu = np.quantile(u, np.linspace(0, 1, NB + 1)[1:-1])
    bs, bu = np.searchsorted(es, s), np.searchsorted(eu, u); R = []
    for i in range(NB):
        for j in range(NB):
            m = (bs == i) & (bu == j)
            if m.sum() < 20: continue
            R.append((s[m].mean(), u[m].mean(), np.clip(WG[curve[m].sum(0).argmin()], .01, .99), m.sum()))
    R = np.array(R); X = np.c_[np.ones(len(R)), R[:, 0], R[:, 1]]; sw = np.sqrt(R[:, 3])
    return np.linalg.lstsq(X * sw[:, None], lg(R[:, 2]) * sw, rcond=None)[0][2]
PAIRS = [("replace_unigram", "replace"), ("replace_unigram_mark", "replace_mark")]
out = {}; rng = np.random.default_rng(0)
for s in (1337, 1338, 1339):
    D = {n: load(n, s) for n in {x for p in PAIRS for x in p}}
    ref = D["replace"]; keep = (ref["cov"] >= 0.8) & (ref["klPR"] >= 0.5); idx = np.where(keep)[0]
    su, uu = ref["surp"], ref["lpa"]
    est = {f"{A}-{B}": bpi(su[idx], uu[idx], D[A]["mixR"][idx]) - bpi(su[idx], uu[idx], D[B]["mixR"][idx]) for A, B in PAIRS}
    bs = {k: [] for k in est}; dd = []
    for _ in range(a.boot):
        r = rng.choice(idx, len(idx))
        v = {f"{A}-{B}": bpi(su[r], uu[r], D[A]["mixR"][r]) - bpi(su[r], uu[r], D[B]["mixR"][r]) for A, B in PAIRS}
        for k in v: bs[k].append(v[k])
        dd.append(v["replace_unigram-replace"] - v["replace_unigram_mark-replace_mark"])
    out[s] = {k: dict(est=float(est[k]), ci95=[float(x) for x in np.percentile(bs[k], [2.5, 97.5])]) for k in est}
    e = est["replace_unigram-replace"] - est["replace_unigram_mark-replace_mark"]
    out[s]["unmarked_minus_marked"] = dict(est=float(e), ci95=[float(x) for x in np.percentile(dd, [2.5, 97.5])])
json.dump(out, open(a.save, "w"), indent=1)
for s, r in out.items():
    print(s, {k: (round(v["est"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in r.items()})
