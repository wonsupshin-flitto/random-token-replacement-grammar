"""Bayes-optimal predictor Q* for the summary-token Markov source (markov_dup_source.py): its loss at summary-token positions (the Q* column of tab:copy).

Q* assumes the input went through the training corruption (each position is replaced with probability p by a uniform draw from the
Vm = V + k + 1 ids) and predicts the true next token from the observed prefix of the window. The validation input is clean, but Q* does not know it.
Hidden state s_t, true tokens a_t = s_t and b_t = V + h(s_t), emission e(o | true) = (1-p) 1[o = true] + p / Vm.
Forward filter alpha_t(s) = P(s_t = s | o(a_1), o(b_1), ..., o(a_t)); summary-token prediction Q*(b_t = V + g) = sum over {h(s)=g} of alpha_t(s).
Windows are the same as in dup_ctx_split.py (length max_seq_len, start at an even position, first-state prior = stationary pi).

Usage: python dup_qstar.py --data-dir data_bin_mkd_t05_k32 --block 2048 --p 0.15 --out x.json
       python dup_qstar.py --selftest
"""
import argparse, itertools, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))  # markov_source.py lives in ../../src/


def summary_loss(win, P, pi, h, V, p, Vm):
    """Return the loss array (n x B/2) at summary-token positions for windows win (n x B; even positions = observed state tokens)."""
    n, B = win.shape
    st, sm = win[:, 0::2], win[:, 1::2]                       # observed state tokens, observed summary tokens
    hs = V + h                                                  # true summary-token id of each state
    base = p / Vm
    loss = np.empty((n, B // 2))
    alpha = np.broadcast_to(pi, (n, len(pi))).copy()            # prior of s_1
    for j in range(B // 2):
        if j > 0:
            alpha = alpha @ P                                   # s_j from s_{j-1}
        ea = base + (1 - p) * (st[:, j, None] == np.arange(V)[None, :])
        alpha = alpha * ea; alpha /= alpha.sum(1, keepdims=True)
        g_true = sm[:, j]                                       # clean input, so the observation is the true summary token
        q = (alpha * (hs[None, :] == g_true[:, None])).sum(1)
        loss[:, j] = -np.log(q)
        eb = base + (1 - p) * (hs[None, :] == sm[:, j, None])   # update s_j with the observed summary token
        alpha = alpha * eb; alpha /= alpha.sum(1, keepdims=True)
    return loss


def brute(seq, P, pi, h, V, p, Vm):
    """Compute the same loss by enumerating all hidden paths on a small source (for the self test)."""
    T = len(seq) // 2
    out = []
    for j in range(T):
        num = den = 0.0
        for path in itertools.product(range(V), repeat=j + 1):
            pr = pi[path[0]] * np.prod([P[path[i - 1], path[i]] for i in range(1, j + 1)])
            for i in range(j + 1):
                pr *= p / Vm + (1 - p) * (seq[2 * i] == path[i])
                if i < j:
                    pr *= p / Vm + (1 - p) * (seq[2 * i + 1] == V + h[path[i]])
            den += pr
            if V + h[path[j]] == seq[2 * j + 1]:
                num += pr
        out.append(-np.log(num / den))
    return np.array(out)


def selftest():
    rng = np.random.default_rng(0)
    V, k, p = 4, 2, 0.3
    Vm = V + k + 1
    P = rng.dirichlet(np.ones(V), size=V); pi = np.ones(V) / V
    h = np.array([0, 1, 0, 1])
    s = [rng.integers(V)]
    for _ in range(4):
        s.append(rng.choice(V, p=P[s[-1]]))
    seq = np.empty(10, dtype=np.int64); seq[0::2] = s; seq[1::2] = V + h[np.array(s)]
    z = summary_loss(seq[None, :], P, pi, h, V, 0.0, Vm)[0]       # with no corruption assumed, a clean input gives loss 0
    assert np.allclose(z, 0.0), z
    seq[2] = 6                                                  # insert one mask id (an id absent from the data) into the observations
    f = summary_loss(seq[None, :], P, pi, h, V, p, Vm)[0]
    b = brute(seq, P, pi, h, V, p, Vm)
    assert np.allclose(f, b, atol=1e-12), (f, b)
    print("selftest OK, filter vs brute max diff", float(np.abs(f - b).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir"); ap.add_argument("--block", type=int, default=2048); ap.add_argument("--p", type=float, default=0.15)
    ap.add_argument("--out"); ap.add_argument("--chunk", type=int, default=64); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    from markov_source import build_transition, stationary
    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    assert meta["source"] == "markov_dup"
    V, k, bm = meta["states"], meta["k"], meta["base_meta"]
    Vm = meta["model_vocab"]
    P = build_transition(V, bm["temperature"], np.random.default_rng(bm["seed"])); pi = stationary(P)
    h = np.load(os.path.join(a.data_dir, "hint.npy"))
    data = np.fromfile(os.path.join(a.data_dir, "val.bin"), dtype=np.uint16).astype(np.int64)
    B = a.block; nwin = (len(data) - 1) // B
    W = data[:nwin * B].reshape(nwin, B)
    assert (W[:, 0::2] < V).all() and (W[:, 1::2] == V + h[W[:, 0::2]]).all()
    L = np.concatenate([summary_loss(W[i:i + a.chunk], P, pi, h, V, a.p, Vm) for i in range(0, nwin, a.chunk)])
    out = dict(data_dir=a.data_dir, k=k, p=a.p, model_vocab=Vm, block=B, n_windows=int(nwin), n_pos=int(L.size),
               L_summary_qstar=float(L.mean()), L_summary_qstar_first_pos=float(L[:, 0].mean()),
               L_summary_qstar_after_pos16=float(L[:, 16:].mean()))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
