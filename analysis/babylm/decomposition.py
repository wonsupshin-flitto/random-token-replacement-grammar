"""Decomposition of the frequency interaction I(replace, none): per phenomenon d = a_u + beta * du + e. I_beta swaps in the replace slope beta (none intercepts and residuals),
I_rest swaps in the replace intercepts and residuals (none slope). Feeds tab:decomp.
Input: <base>/c1_dump/<run>.json.gz (dump_blimp_tokens.py); output: one json (--save).
"""
import argparse, gzip, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True, help="data root holding data_bin_babylm10m_16k/ and c1_dump/"); ap.add_argument("--save", required=True)
a = ap.parse_args(); B = a.base
ids = np.fromfile(f"{B}/data_bin_babylm10m_16k/train.bin", dtype=np.uint16)
lp = np.log((np.bincount(ids, minlength=16000) + 1.0) / (len(ids) + 16000))


def load(run):
    try: items = json.load(gzip.open(f"{B}/c1_dump/{run}.json.gz", "rt"))
    except FileNotFoundError: items = json.load(gzip.open(f"{B}/c1_dump/{run}_k5.json.gz", "rt"))
    u, d, du = [], [], []
    for it in items:
        g, b = it["sents"][it["label"]], it["sents"][1 - it["label"]]
        u.append(it["uid"]); d.append(sum(g["lp"]) - sum(b["lp"])); du.append(lp[g["tok"]].sum() - lp[b["tok"]].sum())
    u, d, du = np.array(u), np.array(d), np.array(du)
    keys = np.unique(u); grp = [u == k for k in keys]
    dc, duc = d.copy(), du.copy()
    for m in grp: dc[m] -= d[m].mean(); duc[m] -= du[m].mean()
    beta = (dc * duc).sum() / (duc * duc).sum()
    a_u = np.zeros_like(d)
    for m in grp: a_u[m] = d[m].mean() - beta * du[m].mean()
    e = d - a_u - beta * du
    return dict(u=u, grp=grp, d=d, du=du, beta=beta, a=a_u, e=e)


def I_of(x_corr, y_corr, du, grp):
    adv, fav = du < -1e-6, du > 1e-6
    D = x_corr.astype(float) - y_corr.astype(float)
    return 100 * (D[adv].mean() - D[fav].mean())


out = {}
for sz, pre in [("97m", "97m_"), ("287m", ""), ("935m", "935m_")]:
    rows = []
    for s in (1337, 1338, 1339):
        N = load(f"b_babylm10m_16k_{pre}none_s{s}"); R = load(f"b_babylm10m_16k_{pre}replace_s{s}")
        du = N["du"]; grp = N["grp"]
        nN = N["d"] > 0
        I_obs = I_of(R["d"] > 0, nN, du, grp)
        I_beta = I_of(N["a"] + R["beta"] * du + N["e"] > 0, nN, du, grp)
        I_rest = I_of(R["a"] + N["beta"] * du + R["e"] > 0, nN, du, grp)
        rows.append(dict(seed=s, I_obs=I_obs, I_beta=I_beta, I_rest=I_rest, beta_none=N["beta"], beta_rep=R["beta"],
                         mean_d_none=float(N["d"].mean()), mean_d_rep=float(R["d"].mean()),
                         sd_e_none=float(N["e"].std()), sd_e_rep=float(R["e"].std())))
    out[sz] = rows
    f = lambda k: np.mean([r[k] for r in rows])
    print(f"{sz:5s} I_obs {f('I_obs'):+.1f}  I_beta(slope only) {f('I_beta'):+.1f}  I_rest(slope fixed) {f('I_rest'):+.1f} | "
          f"mean d none {f('mean_d_none'):.2f} rep {f('mean_d_rep'):.2f} | sd e none {f('sd_e_none'):.2f} rep {f('sd_e_rep'):.2f}")
    print("      per seed I_beta", [round(r["I_beta"], 1) for r in rows], "I_rest", [round(r["I_rest"], 1) for r in rows])
json.dump(out, open(a.save, "w"), indent=1)
