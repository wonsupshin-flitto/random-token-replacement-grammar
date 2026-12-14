"""Bayes-optimal predictor Q* for corrupted inputs (HMM forward filter): its entropy/transition/context split, used as the Q* floor in the Markov tables.

Uses the same filter as hmm_nll in hmm_bias.py (p=0.15, uniform replacement over 1025 ids, prior pi reset at each window) to build
per-position predictions Q*_t, and splits them like ctx_split.py: H + TR + CTX (geometric mean), TR_a, CTX_a, lam (arithmetic mean).
The previous-token special case of Eq. 3 of the paper (Section 5, context term 0) is measured the same way.

Usage: python hmm_floor.py --data-root DIR --out OUT.json    (DIR holds data_bin_mk2m_{t02,t05,t20}/val.bin)
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hmm_bias import load_P, windows, V, VQ, TEMPS  # noqa: E402

P_NOISE = 0.15


def split(S, A, cnt, le_sum, n, P, pi):
    """Same decomposition as ctx_split.py. S, A: per-state sums of log Q and Q (V x V); cnt: number of positions per state."""
    seen = cnt > 0
    logP = np.log(P)
    G = S[seen] / cnt[seen][:, None]
    logZ = np.logaddexp.reduce(G, axis=1)
    Ps, lPs = P[seen], logP[seen]
    w = cnt[seen] / cnt.sum()
    H = float((w * -(Ps * lPs).sum(1)).sum())
    TR = float((w * (Ps * (lPs - (G - logZ[:, None]))).sum(1)).sum())
    CTX = float((w * -logZ).sum())
    Am = A[seen] / cnt[seen][:, None]
    TR_a = float((w * (Ps * (lPs - np.log(Am))).sum(1)).sum())
    dP = pi[None, :] - Ps
    lam = float((w * (((Am - Ps) * dP).sum(1) / (dP * dP).sum(1))).sum())
    L_exp = le_sum / n
    return dict(L_exp=L_exp, H=H, TR=TR, CTX=CTX, identity_err=L_exp - (H + TR + CTX), TR_a=TR_a, CTX_a=L_exp - H - TR_a, lam=lam)


def run(P, pi, X, Y):
    K, L = X.shape
    q = np.full(V, 1.0 / VQ)
    rows = np.arange(K)
    out = {}
    # full filter
    S = np.zeros((V, V)); A = np.zeros((V, V)); cnt = np.zeros(V); le = 0.0; ls = 0.0
    prior = np.tile(pi, (K, 1))
    for t in range(L):
        y = X[:, t]
        post = prior * (P_NOISE * q[y])[:, None]
        post[rows, y] += prior[rows, y] * (1 - P_NOISE)
        post /= post.sum(axis=1, keepdims=True)
        prior = post @ P
        lq = np.log(prior)
        np.add.at(S, y, lq); np.add.at(A, y, prior); np.add.at(cnt, y, 1.0)
        le += float(-(P[y] * lq).sum()); ls += float(-lq[rows, Y[:, t]].sum())
    n = K * L
    out["filter"] = split(S, A, cnt, le, n, P, pi) | dict(L_sample=ls / n)
    # previous-token special case of Eq. 3: Q_s = alpha_s P_s + (1 - alpha_s) pi, context term 0
    alpha = (1 - P_NOISE) * pi / ((1 - P_NOISE) * pi + P_NOISE * q)
    Q1 = alpha[:, None] * P + (1 - alpha[:, None]) * pi[None, :]
    c = np.bincount(X.ravel(), minlength=V).astype(float)
    le1 = float((c * -(P * np.log(Q1)).sum(1)).sum())
    out["order1"] = split(np.log(Q1) * c[:, None], Q1 * c[:, None], c, le1, n, P, pi)
    out["H_true_sample"] = float(-np.log(P[X, Y]).mean())
    out["n_windows"] = int(K)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"p": P_NOISE, "q": "uniform 1/1025", "temps": {}}
    for t, T in TEMPS.items():
        P, pi = load_P(T)
        v = np.fromfile(os.path.join(a.data_root, f"data_bin_mk2m_{t}", "val.bin"), dtype=np.uint16).astype(np.int64)
        X, Y = windows(v)
        res["temps"][t] = run(P, pi, X, Y)
        print(t, json.dumps(res["temps"][t]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
