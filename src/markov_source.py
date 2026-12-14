"""Synthetic Markov source with redundancy controlled by one knob.

An order-1 Markov chain with transition matrix P[i] = softmax(logits_i / T) generates a fixed unique corpus.
  - T -> 0: peaked rows (nearly deterministic), low entropy, high redundancy.
  - T -> inf: uniform rows, entropy log V, low redundancy.
The seed fixes P. Train and validation are separate samples of the same chain.

Output: out-dir/train.bin, val.bin (uint16), meta.json.
For train.py, use --vocab-size V+1 so that id V is an unused row that can serve as the mask token
(for V=1024, --vocab-size 1025 and --mir-mask-id 1024).

Usage:
  python markov_source.py --vocab-size 1024 --temperature 0.5 \
      --n-tokens 2000000 --val-tokens 200000 --seed 0 --out-dir data_bin_mk_t05
"""
import argparse, json, os
import numpy as np


def build_transition(vocab, temperature, rng):
    """Each row is softmax(N(0,1) logits / T). Low T gives peaked rows and high redundancy."""
    logits = rng.standard_normal((vocab, vocab)).astype(np.float64)
    z = logits / max(1e-6, temperature)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return p


def stationary(P, iters=2000, tol=1e-12):
    """Approximate the stationary distribution pi by power iteration."""
    V = P.shape[0]
    pi = np.full(V, 1.0 / V)
    for _ in range(iters):
        nxt = pi @ P
        nxt /= nxt.sum()
        if np.abs(nxt - pi).sum() < tol:
            pi = nxt
            break
        pi = nxt
    return pi


def entropy_rate_bits(P, pi):
    """Entropy rate of the order-1 Markov chain, H = sum_i pi_i H(P[i]), in bits/token."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rowH = -np.where(P > 0, P * np.log2(P), 0.0).sum(axis=1)
    return float((pi * rowH).sum())


def sample_chain(P, n, rng, start=None):
    """Sample a length-n sequence from P (batched CDF sampling)."""
    V = P.shape[0]
    cdf = np.cumsum(P, axis=1)
    out = np.empty(n, dtype=np.uint16)
    s = int(rng.integers(V)) if start is None else start
    # draw uniforms per chunk and step through them (memory stays bounded for large n)
    CH = 1_000_000
    idx = 0
    while idx < n:
        m = min(CH, n - idx)
        u = rng.random(m)
        for j in range(m):
            r = cdf[s]
            nxt = int(np.searchsorted(r, u[j]))
            if nxt >= V:
                nxt = V - 1
            out[idx + j] = nxt
            s = nxt
        idx += m
    return out, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=1024)
    ap.add_argument("--temperature", type=float, required=True, help="redundancy knob (lower = more redundant)")
    ap.add_argument("--n-tokens", type=int, required=True, help="number of unique training tokens")
    ap.add_argument("--val-tokens", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    P = build_transition(args.vocab_size, args.temperature, rng)
    pi = stationary(P)
    Hrate = entropy_rate_bits(P, pi)          # bits/token
    H_uniform = np.log2(args.vocab_size)
    redundancy = 1.0 - Hrate / H_uniform      # 0 (no redundancy) to 1 (fully redundant)

    train, last = sample_chain(P, args.n_tokens, rng)
    val, _ = sample_chain(P, args.val_tokens, rng, start=last)
    train.tofile(os.path.join(args.out_dir, "train.bin"))
    val.tofile(os.path.join(args.out_dir, "val.bin"))

    meta = {
        "source": "markov_order1", "vocab_size": args.vocab_size,
        "temperature": args.temperature, "seed": args.seed,
        "train_tokens": int(args.n_tokens), "val_tokens": int(args.val_tokens),
        "entropy_rate_bits": round(Hrate, 4), "entropy_uniform_bits": round(H_uniform, 4),
        "redundancy_index": round(redundancy, 4),
    }
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
