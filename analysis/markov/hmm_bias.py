"""Hidden Markov model (HMM) bias prediction: excess loss of the Bayes-optimal predictor that assumes corrupted inputs.

Helper module imported by hmm_floor.py (load_P, windows, V, VQ, TEMPS); it also runs as a script.
On the validation bin of a Markov source it computes
  bias_pred = mean[-log Q(x_{t+1} | clean x_<=t)] - mean[-log P(x_t, x_{t+1})]
Windows: non-overlapping 2048-token windows, the filter resets to the prior pi at each window start (same loss definition as the validation loss in train.py).

Usage:
  python hmm_bias.py verify  --data DIR        # only checks that P is reproduced (entropy rate, val bigram NLL)
  python hmm_bias.py stage1  --data DIR --out OUT.json
  python hmm_bias.py stage2  --data DIR --out OUT.json
DIR holds {t02,t05,t20}/val.bin and meta.json.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))  # markov_source.py lives in ../../src/
from markov_source import build_transition, stationary  # same function as the generator

V = 1024
VQ = 1025          # model vocabulary (id 1024 = mask, absent from the data)
BLOCK = 2048
TEMPS = {"t02": 0.2, "t05": 0.5, "t20": 2.0}


def load_P(T, seed=0):
    rng = np.random.default_rng(seed)
    P = build_transition(V, T, rng)
    pi = stationary(P)
    return P, pi


def entropy_rate_nats(P, pi):
    with np.errstate(divide="ignore", invalid="ignore"):
        rowH = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
    return float((pi * rowH).sum())


def windows(val):
    """Non-overlapping windows: input x[i:i+2048], target x[i+1:i+2049], i=2048k."""
    K = (len(val) - 1) // BLOCK
    X = np.stack([val[k * BLOCK:k * BLOCK + BLOCK] for k in range(K)])
    Y = np.stack([val[k * BLOCK + 1:k * BLOCK + BLOCK + 1] for k in range(K)])
    return X, Y


def hmm_nll(P, pi, X, Y, p, qvec):
    """Per-position -log Q(y_target) of the HMM filter that assumes corruption.

    X: (K, L) clean inputs. Emission e(y|j) = (1-p)1[y=j] + p q(y); q is a length-V vector (q value of data token ids 0..V-1).
    The prior pi is reset at each window (hmm_nll_stream is the variant without reset).
    Returns a (K, L) array.
    """
    K, L = X.shape
    out = np.empty((K, L))
    rows = np.arange(K)
    prior = np.tile(pi, (K, 1))
    for t in range(L):
        y = X[:, t]
        # posterior ∝ prior(j) * [p q(y) + (1-p) 1[j=y]]
        post = prior * (p * qvec[y])[:, None]
        post[rows, y] += prior[rows, y] * (1 - p)
        post /= post.sum(axis=1, keepdims=True)
        prior = post @ P                       # next-token prediction Q
        out[:, t] = -np.log(prior[rows, Y[:, t]])
    return out


def hmm_nll_stream(P, pi, stream, p, qvec):
    """Variant without reset: filter the whole stream in one pass. Returns the per-position nll (len-1)."""
    n = len(stream) - 1
    out = np.empty(n)
    prior = pi.copy()
    for t in range(n):
        y = stream[t]
        post = prior * (p * qvec[y])
        post[y] += prior[y] * (1 - p)
        post /= post.sum()
        prior = post @ P
        out[t] = -np.log(prior[stream[t + 1]])
    return out


def order1_nll(P, pi, X, Y, p, qvec):
    """Previous-token special case of Eq. 3 of the paper: Q = alpha_c P_c + (1-alpha_c) pi."""
    alpha = (1 - p) * pi / ((1 - p) * pi + p * qvec)
    a = alpha[X]
    Qy = a * P[X, Y] + (1 - a) * pi[Y]
    return -np.log(Qy)


def true_nll(P, X, Y):
    return -np.log(P[X, Y])


def load_val(d, t):
    v = np.fromfile(os.path.join(d, t, "val.bin"), dtype=np.uint16).astype(np.int64)
    return v


def summarize(diff):
    """diff: (K, L) per-position excess loss. Returns the mean and the standard error across windows."""
    per_win = diff.mean(axis=1)
    return float(diff.mean()), float(per_win.std(ddof=1) / np.sqrt(len(per_win)))


def cmd_verify(args):
    res = {}
    for t, T in TEMPS.items():
        P, pi = load_P(T)
        meta = json.load(open(os.path.join(args.data, t, "meta.json")))
        H = entropy_rate_nats(P, pi)
        Hbits = H / np.log(2)
        v = load_val(args.data, t)
        nll = float(-np.log(P[v[:-1], v[1:]]).mean())
        res[t] = dict(H_nats=H, H_bits=Hbits, meta_bits=meta["entropy_rate_bits"],
                      meta_T=meta["temperature"], meta_seed=meta["seed"],
                      val_tokens=int(len(v)), val_max=int(v.max()), val_bigram_nll=nll,
                      nll_minus_H=nll - H, pi_min=float(pi.min()), pi_max=float(pi.max()))
        print(t, json.dumps(res[t]))
    return res


def run_condition(P, pi, X, Y, p, qvec):
    full = hmm_nll(P, pi, X, Y, p, qvec)
    o1 = order1_nll(P, pi, X, Y, p, qvec)
    tr = true_nll(P, X, Y)
    bf, bf_se = summarize(full - tr)
    bo, bo_se = summarize(o1 - tr)
    return dict(bias_full=bf, bias_full_se=bf_se, bias_order1=bo, bias_order1_se=bo_se,
                L_true=float(tr.mean()), L_full=float(full.mean()))


def cmd_stage1(args):
    out = {"p": 0.15, "q": "uniform over 1025", "block": BLOCK, "temps": {}}
    q = np.full(V, 1.0 / VQ)
    for t, T in TEMPS.items():
        P, pi = load_P(T)
        v = load_val(args.data, t)
        X, Y = windows(v)
        r = run_condition(P, pi, X, Y, 0.15, q)
        # sensitivity: no reset
        s = hmm_nll_stream(P, pi, v, 0.15, q)
        trs = -np.log(P[v[:-1], v[1:]])
        r["bias_full_noreset"] = float((s - trs).mean())
        r["n_windows"] = int(X.shape[0])
        out["temps"][t] = r
        print(t, json.dumps(r))
    json.dump(out, open(args.out, "w"), indent=2)


def cmd_stage2(args):
    PS = [0.05, 0.15, 0.30, 0.50]
    out = {"block": BLOCK, "rows": []}
    for t, T in TEMPS.items():
        P, pi = load_P(T)
        v = load_val(args.data, t)
        X, Y = windows(v)
        tr = true_nll(P, X, Y)
        for noise in ["uniform1025", "unigram", "mask"]:
            for p in PS:
                if noise == "mask":
                    # clean inputs never contain id 1024, so q(y)=0, the posterior is a point mass, Q = P_c and the bias is 0
                    row = dict(bias_full=0.0, bias_full_se=0.0, bias_order1=0.0, bias_order1_se=0.0)
                else:
                    qvec = np.full(V, 1.0 / VQ) if noise == "uniform1025" else pi.copy()
                    row = run_condition(P, pi, X, Y, p, qvec)
                row.update(temp=t, noise=noise, p=p)
                out["rows"].append(row)
                print(json.dumps(row))
    json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "stage1", "stage2"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"verify": cmd_verify, "stage1": cmd_stage1, "stage2": cmd_stage2}[a.cmd](a)
