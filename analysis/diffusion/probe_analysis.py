"""Analyze the restoration probe (restoration_probe.py): compare the frequency direction of wrong predictions across MDLM, SEDD and Duo.
Main measure: among corrupted positions, d = log pi_owt(top-1) - log pi_owt(true token) averaged over positions where the top-1 prediction is wrong,
and D = d(Duo) - d(MDLM), with bootstrap intervals over units. Inputs: probe_{kind}_{data}.npz in --dir and the unigram counts of owt_unigram.py; output: JSON.
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True, help="directory of probe_{kind}_{data}.npz"); ap.add_argument("--owt", required=True)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--save", required=True)
a = ap.parse_args()

c = np.load(a.owt); cnt = sum(c[k] for k in c.files).astype(np.float64) + 1.0
lp = np.log(cnt / cnt.sum()); lp = np.append(lp, np.log(1.0 / cnt.sum()))
KINDS = ["mdlm", "sedd", "duo"]; TS = ["0.15", "0.05", "0.5"]; HB = [0, 1, 2, 4, 6, np.inf]
rng = np.random.default_rng(0)


def per_unit(P, t, n, ver="main"):
    """Per unit: sum of d over wrong predictions, number of wrong predictions, number of positions, number of correct predictions, sum of F"""
    u = P[f"t{t}_unit"]; x0 = P[f"t{t}_x0"]; top = P[f"t{t}_top1_{ver}"]
    wrong = top != x0
    d = lp[top] - lp[x0]; F = P[f"t{t}_elogpi_{ver}"] - lp[x0]
    f = lambda w: np.bincount(u, weights=w, minlength=n)
    return dict(sd=f(d * wrong), nw=f(wrong.astype(float)), n=f(np.ones_like(d)), nc=f((~wrong).astype(float)), sF=f(F))


def summ(A):
    return dict(acc=float(A["nc"].sum() / A["n"].sum()), d=float(A["sd"].sum() / A["nw"].sum()), F=float(A["sF"].sum() / A["n"].sum()),
                n_pos=int(A["n"].sum()))


def boot_diff(A1, A2, n):
    pt = A1["sd"].sum() / A1["nw"].sum() - A2["sd"].sum() / A2["nw"].sum(); bs = []
    for _ in range(a.boot):
        s = rng.integers(0, n, n)
        bs.append(A1["sd"][s].sum() / A1["nw"][s].sum() - A2["sd"][s].sum() / A2["nw"][s].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(D=float(pt), ci95=[float(lo), float(hi)])


out = dict()
for data in ["wiki", "blimp"]:
    P = {k: np.load(f"{a.dir}/probe_{k}_{data}.npz") for k in KINDS}
    n = int(P["mdlm"]["n_units"]); res = {}
    for t in TS:
        A = {k: per_unit(P[k], t, n) for k in KINDS}
        r = {k: summ(A[k]) for k in KINDS}
        r["duo_raw"] = summ(per_unit(P["duo"], t, n, "raw"))
        r["D_duo_mdlm"] = boot_diff(A["duo"], A["mdlm"], n); r["D_duo_sedd"] = boot_diff(A["duo"], A["sedd"], n)
        r["D_sedd_mdlm"] = boot_diff(A["sedd"], A["mdlm"], n)
        hb = {}
        for k in KINDS:                                 # d by predictive-entropy bin (wrong positions)
            x0 = P[k][f"t{t}_x0"]; top = P[k][f"t{t}_top1_main"]; H = P[k][f"t{t}_H_main"]; w = top != x0
            d = lp[top] - lp[x0]
            hb[k] = [dict(H=[HB[i], HB[i + 1]], n=int((w & (H >= HB[i]) & (H < HB[i + 1])).sum()),
                          d=float(d[w & (H >= HB[i]) & (H < HB[i + 1])].mean()) if (w & (H >= HB[i]) & (H < HB[i + 1])).any() else None)
                     for i in range(len(HB) - 1)]
        r["entropy_bins"] = hb
        res[t] = r
        print(data, "t", t, {k: (round(r[k]["acc"], 3), round(r[k]["d"], 3), round(r[k]["F"], 3)) for k in KINDS + ["duo_raw"]},
              "D(duo-mdlm) %.3f [%.3f, %.3f]" % (r["D_duo_mdlm"]["D"], *r["D_duo_mdlm"]["ci95"]), flush=True)
    out[data] = res
os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
json.dump(out, open(a.save, "w"), indent=1, ensure_ascii=False)
