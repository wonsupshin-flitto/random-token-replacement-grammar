"""Markov source with controlled information redundancy. The state path of the base order-1 chain is kept
and one summary token is appended after every state.

Token sequence: a_1 b_1 a_2 b_2 ...,  a_t = s_t (state token, id 0..V-1),  b_t = V + h(s_t) (summary token, id V..V+k-1).
h is a fixed partition of the V states into k equal groups (hint_seed). With k = 1 the summary token carries no
information; with k = V it copies the state.
- The summary token is a deterministic function of the state, so it adds no entropy. The state path does not depend on k,
  so the sample-specific information that can be memorized is the same for every k.
- When input a_t is corrupted, the next input b_t = h(s_t) and the earlier a_{t-1} recover s_t, which allows predicting a_{t+1}.
  A larger k recovers more (information redundancy).
- True next-token distribution: after input a_t it is delta(V + h(s_t)); after input b_t it is P[s_t].
dose: ideal excess loss in nats for predicting a_{t+1} when only input a_t is corrupted,
E[log P(s_{t+1}|s_t) - log p(s_{t+1}|s_{t-1}, h(s_t))], averaged along the validation path.

Usage: python markov_dup_source.py --base-dir data_bin_mk_t05 --k 32 --out-dir data_bin_mkd_t05_k32
"""
import argparse, hashlib, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from markov_source import build_transition, stationary


def hint_map(V, k, seed):
    perm = np.random.default_rng(seed).permutation(V)
    h = np.empty(V, dtype=np.int64); h[perm] = np.arange(V) % k  # every group has size V/k
    return h


def interleave(s, h, V):
    x = np.empty(2 * len(s), dtype=np.uint16)
    x[0::2] = s; x[1::2] = V + h[s]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True); ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--hint-seed", type=int, default=7)
    a = ap.parse_args()
    meta0 = json.load(open(os.path.join(a.base_dir, "meta.json")))
    V, k = meta0["vocab_size"], a.k
    assert V % k == 0
    P = build_transition(V, meta0["temperature"], np.random.default_rng(meta0["seed"]))
    tr = np.fromfile(os.path.join(a.base_dir, "train.bin"), dtype=np.uint16).astype(np.int64)
    va = np.fromfile(os.path.join(a.base_dir, "val.bin"), dtype=np.uint16).astype(np.int64)
    h = hint_map(V, k, a.hint_seed)
    os.makedirs(a.out_dir, exist_ok=True)
    interleave(tr, h, V).tofile(os.path.join(a.out_dir, "train.bin"))
    interleave(va, h, V).tofile(os.path.join(a.out_dir, "val.bin"))
    np.save(os.path.join(a.out_dir, "hint.npy"), h)

    pi = stationary(P)
    Hrate_state = float((pi * -(P * np.log(P)).sum(1)).sum())          # entropy per state in nats; per token it is half of this
    sp, sc, sn = va[:-2], va[1:-1], va[2:]                               # s_{t-1}, s_t, s_{t+1}
    lp_true = np.log(P[sc, sn])
    lp_mask = np.empty(len(sc))
    CH = 20000
    for i in range(0, len(sc), CH):
        a_, g_ = sp[i:i + CH], h[sc[i:i + CH]]
        post = P[a_] * (h[None, :] == g_[:, None]); post /= post.sum(1, keepdims=True)   # p(s_t | s_{t-1}, h(s_t))
        lp_mask[i:i + CH] = np.log((post @ P)[np.arange(len(a_)), sn[i:i + CH]])
    dose = float((lp_true - lp_mask).mean())
    md5 = lambda f: hashlib.md5(open(os.path.join(a.out_dir, f), "rb").read()).hexdigest()
    meta = dict(source="markov_dup", base_dir=os.path.abspath(a.base_dir), base_meta=meta0, k=k, hint_seed=a.hint_seed, states=V,
                vocab_size=V + k, model_vocab=V + k + 1, mask_id=V + k, train_tokens=2 * len(tr), val_tokens=2 * len(va),
                entropy_per_state_nats=Hrate_state, entropy_per_token_nats=Hrate_state / 2, dose_mask_excess_nats=dose,
                md5={f: md5(f) for f in ["train.bin", "val.bin"]})
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)
    print(json.dumps({k_: meta[k_] for k_ in ["k", "vocab_size", "train_tokens", "entropy_per_token_nats", "dose_mask_excess_nats", "md5"]}))


if __name__ == "__main__":
    main()
