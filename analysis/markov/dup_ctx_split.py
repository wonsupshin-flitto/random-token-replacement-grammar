"""Split the validation loss on the summary-token Markov source into entropy, transition and context terms (feeds tab:copy).

Generalization of ctx_split.py to the source built by markov_dup_source.py. Inputs: checkpoint and data directory (train.bin, val.bin, meta.json, hint.npy); output: one JSON.

In the token sequence a_1 b_1 a_2 b_2 ... the true next-token distribution is
  at positions whose input is b_t (target a_{t+1}): P[s_t], with sufficient state s_t = the preceding input a_t   <- positions with entropy; the main split uses these
  at positions whose input is a_t (target b_t):     delta(V + h(s_t)), entropy 0                                 <- loss reported separately
The main split is the identity L_exp = Hbar + TR + CTX of ctx_split.py, grouped by the sufficient state s_t.
CTX = fluctuation with context inside the same sufficient state (a dependence the true process lacks).
lam = how far the arithmetic-mean prediction moves toward the state stationary distribution pi (0 = true row, 1 = pi).

Usage: python dup_ctx_split.py --ckpt runs/x/ckpt.pt --data-dir data_bin_mkd_t05_k32 --out x.json [--split train --max-windows 97]
"""
import argparse, json, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--device", default=None); ap.add_argument("--split", default="val", choices=["val", "train"])
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))
    from model import GPT, GPTConfig  # model.py and markov_source.py live in ../../src/
    from markov_source import build_transition, stationary

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    assert meta["source"] == "markov_dup"
    V, k = meta["states"], meta["k"]
    bm = meta["base_meta"]
    P = build_transition(V, bm["temperature"], np.random.default_rng(bm["seed"]))
    h = np.load(os.path.join(a.data_dir, "hint.npy"))
    logP = np.log(P); H_s = -(P * logP).sum(1); pi = stationary(P)

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.ckpt, map_location="cpu")
    cfg = GPTConfig(**blob["cfg"]); cfg.grad_checkpoint = False
    model = GPT(cfg); model.load_state_dict(blob["model"]); model.to(dev).eval()
    Vm, B = cfg.vocab_size, cfg.max_seq_len
    assert B % 2 == 0
    data = np.fromfile(os.path.join(a.data_dir, f"{a.split}.bin"), dtype=np.uint16).astype(np.int64)
    nwin = (len(data) - 1) // B
    if a.max_windows: nwin = min(nwin, a.max_windows)

    Pt = torch.zeros(V, Vm, dtype=torch.float64, device=dev); Pt[:, :V] = torch.from_numpy(P)
    ht = torch.from_numpy(h).to(dev)
    S = torch.zeros(V, Vm, dtype=torch.float64, device=dev); A = torch.zeros_like(S)
    cnt = torch.zeros(V, dtype=torch.float64, device=dev)
    d_sum = d_sq = ls_sum = le_sum = 0.0; n = 0
    lb_sum = 0.0; nb = 0                                   # loss at summary-token positions (entropy 0)
    with torch.no_grad():
        for w0 in range(0, nwin, a.batch):
            ws = range(w0, min(w0 + a.batch, nwin))
            x = torch.stack([torch.from_numpy(data[w * B:w * B + B]) for w in ws]).to(dev)
            y = torch.stack([torch.from_numpy(data[w * B + 1:w * B + 1 + B]) for w in ws]).to(dev)
            z, _ = model(x)
            lq = F.log_softmax(z.float(), -1).double()
            # input b (odd positions): sufficient state = the preceding input a (even positions)
            s = x[:, 0::2].reshape(-1); lqa = lq[:, 1::2].reshape(-1, Vm); ya = y[:, 1::2].reshape(-1)
            assert bool((s < V).all()) and bool((x[:, 1::2] >= V).all())
            S.index_add_(0, s, lqa); A.index_add_(0, s, lqa.exp()); cnt.index_add_(0, s, torch.ones_like(s, dtype=torch.float64))
            ls = -lqa.gather(1, ya[:, None]).squeeze(1); le = -(Pt[s] * lqa).sum(1); d = ls - le
            d_sum += d.sum().item(); d_sq += (d * d).sum().item(); ls_sum += ls.sum().item(); le_sum += le.sum().item(); n += d.numel()
            # input a (even positions): target b = V + h(s), deterministic
            lqb = lq[:, 0::2].reshape(-1, Vm); yb = y[:, 0::2].reshape(-1)
            assert bool((yb == V + ht[s]).all())
            lb_sum += (-lqb.gather(1, yb[:, None]).squeeze(1)).sum().item(); nb += yb.numel()

    S, cnt, A = S.cpu().numpy(), cnt.cpu().numpy(), A.cpu().numpy()
    seen = cnt > 0
    G = S[seen] / cnt[seen][:, None]
    logZ = np.logaddexp.reduce(G, axis=1); logQt = G - logZ[:, None]
    Ps, lPs = P[seen], logP[seen]
    KL = (Ps * (lPs - logQt[:, :V])).sum(1)
    w = cnt[seen] / cnt.sum()
    Hbar, TR, CTX = float((w * H_s[seen]).sum()), float((w * KL).sum()), float((w * -logZ).sum())
    Am = A[seen][:, :V] / cnt[seen][:, None]
    TR_a = float((w * (Ps * (lPs - np.log(Am))).sum(1)).sum())
    dP = pi[None, :] - Ps
    lam = float((w * (((Am - Ps) * dP).sum(1) / (dP * dP).sum(1))).sum())
    L_sample, L_exp = ls_sum / n, le_sum / n
    se = float(np.sqrt(max(d_sq / n - (d_sum / n) ** 2, 0.0) / n))
    out = dict(ckpt=a.ckpt, iter=int(blob.get("iter", -1)), k=k, split=a.split, n_pos=int(n), n_states_seen=int(seen.sum()),
               L_sample=L_sample, L_exp=L_exp, H=Hbar, TR=TR, CTX=CTX, identity_err=L_exp - (Hbar + TR + CTX),
               sample_minus_expected=L_sample - L_exp, sample_minus_expected_se=se,
               TR_a=TR_a, CTX_a=L_exp - Hbar - TR_a, lam=lam, L_summary_tokens=lb_sum / nb,
               L_token_avg=(ls_sum + lb_sum) / (n + nb), dose=meta["dose_mask_excess_nats"])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
