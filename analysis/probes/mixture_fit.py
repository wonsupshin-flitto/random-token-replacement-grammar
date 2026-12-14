"""Fit the context-mixture weight per bin and regress it on surprisal and unigram frequency (feeds tab:weight).

Input: context_mixture.py outputs {name}_s{seed}.npz. Positions are grouped into 5x5 quantile bins of (surprisal -log r(a)) x (log pi(a));
in each bin the w that minimizes the summed mixR curve is chosen, and logit w ~ 1 + surprisal + log pi is fitted by weighted least squares (weights = bin position counts).
Output: JSON with the fitted coefficients, family minimum KL values, and the per-seed differences of b_logpi for the name pairs A:B.
"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--save", required=True)
ap.add_argument("--names", nargs="+", required=True); ap.add_argument("--pairs", nargs="*", default=[])
ap.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338, 1339])
ap.add_argument("--cov", type=float, default=0.8); ap.add_argument("--kappa", type=float, default=0.5)
ap.add_argument("--nbin", type=int, default=5); ap.add_argument("--min-n", type=int, default=20)
a = ap.parse_args()
WG = np.linspace(0, 1, 101)
lg = lambda w: np.log(w / (1 - w))


def fit(name, seed):
    d = np.load(f"{a.dir}/{name}_s{seed}.npz")
    keep = (d["cov"] >= a.cov) & (d["klPR"] >= a.kappa)
    s, u = d["surp"][keep], d["lpa"][keep]
    es = np.quantile(s, np.linspace(0, 1, a.nbin + 1)[1:-1]); eu = np.quantile(u, np.linspace(0, 1, a.nbin + 1)[1:-1])
    bs, bu = np.searchsorted(es, s), np.searchsorted(eu, u)
    rows = []
    for i in range(a.nbin):
        for j in range(a.nbin):
            m = (bs == i) & (bu == j)
            if m.sum() < a.min_n: continue
            w = WG[d["mixR"][keep][m].sum(0).argmin()]
            rows.append((s[m].mean(), u[m].mean(), np.clip(w, 0.01, 0.99), m.sum()))
    R = np.array(rows); X = np.c_[np.ones(len(R)), R[:, 0], R[:, 1]]; y = lg(R[:, 2]); sw = np.sqrt(R[:, 3])
    coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    fam = {k: float(d[k][keep].min(1).mean()) for k in ("mixR", "temp", "mixU", "mixV")}
    return dict(n_keep=int(keep.sum()), n_bins=len(R), b0=float(coef[0]), b_surp=float(coef[1]), b_logpi=float(coef[2]),
                w_median_bin=float(np.median(R[:, 2])), w_pos_median=float(np.median(WG[d["mixR"][keep].argmin(1)])),
                family_minkl=fam, klQP_mean=float(d["klQP"][keep].mean()))

out = dict(cov=a.cov, kappa=a.kappa, nbin=a.nbin, fits={})
for n in a.names:
    out["fits"][n] = {str(s): fit(n, s) for s in a.seeds}
for p in a.pairs:  # "A:B" gives b_logpi(A) - b_logpi(B), same seed
    A, B = p.split(":")
    diff = [out["fits"][A][str(s)]["b_logpi"] - out["fits"][B][str(s)]["b_logpi"] for s in a.seeds]
    rec = dict(diff=diff)
    out.setdefault("pairs", {})[p] = rec
json.dump(out, open(a.save, "w"), indent=1)
for n in a.names:
    f = out["fits"][n]
    print(f"{n:24s}", " | ".join(f"s{s}: b_surp {f[str(s)]['b_surp']:+.2f} b_logpi {f[str(s)]['b_logpi']:+.2f} w~ {f[str(s)]['w_median_bin']:.2f} n {f[str(s)]['n_keep']}" for s in a.seeds))
for p, r in out.get("pairs", {}).items():
    print(p, [round(x, 2) for x in r["diff"]])
