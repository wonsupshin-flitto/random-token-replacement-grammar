"""Split the validation loss on a Markov source into entropy, transition and context terms (feeds tab:markovmain).

Inputs: a checkpoint and a Markov data directory (train.bin, val.bin, meta.json). Output: one JSON with H, TR, CTX, lam.

The true process is first-order Markov, so the true next-token distribution depends only on the previous token s (row P_s).
Over validation positions whose previous token is s, let G_s(y) = mean_t log Q_t(y) be the mean log prediction,
Z_s = sum_y exp G_s(y) (at most 1 by Jensen) and Q~_s = exp(G_s) / Z_s. Then

    mean_t CE(P_s, Q_t) = H(P_s) + KL(P_s || Q~_s) + (-log Z_s)

Weighted over positions this gives L_exp = Hbar + TR + CTX, an exact identity.
  TR  = error of the prediction Q~ that sees only the previous token
  CTX = fluctuation caused by context beyond the previous token; the true process has no such dependence
Also reported: the sample loss mean -log Q_t(y_t) and its gap to L_exp (with the standard error of the per-position gap),
and the L_exp of a predictor that uses the first-order frequencies P^ of the training bin (add-0.5) directly.
Arithmetic-mean variant: A_s = mean_t Q_t, TR_a = mean KL(P_s || A_s), CTX_a = L_exp - H - TR_a,
and the pull coefficient lam = <A_s - P_s, pi - P_s> / |pi - P_s|^2 averaged with position weights (0 = true row, 1 = stationary pi).

Usage:
  python ctx_split.py --ckpt runs/x/ckpt.pt --data-dir data_bin_mk_t05 --out x.json
"""
import argparse, json, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--split", default="val", choices=["val", "train"],
                    help="which windows to decompose; with train, use --max-windows to match the number of validation windows")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))
    from model import GPT, GPTConfig  # model.py and markov_source.py live in ../../src/
    from markov_source import build_transition, stationary

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    V = meta["vocab_size"]                                   # number of states; the model vocabulary is V+1 (one id reserved for the mask)
    P = build_transition(V, meta["temperature"], np.random.default_rng(meta["seed"]))
    logP = np.log(P)
    H_s = -(P * logP).sum(1)
    pi = stationary(P)

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.ckpt, map_location="cpu")
    cfg = GPTConfig(**blob["cfg"]); cfg.grad_checkpoint = False
    model = GPT(cfg); model.load_state_dict(blob["model"]); model.to(dev).eval()
    Vm, B = cfg.vocab_size, cfg.max_seq_len
    val = np.fromfile(os.path.join(a.data_dir, f"{a.split}.bin"), dtype=np.uint16).astype(np.int64)  # named val, but holds the windows chosen by --split
    nwin = (len(val) - 1) // B
    if a.max_windows: nwin = min(nwin, a.max_windows)

    Pt = torch.zeros(V, Vm, dtype=torch.float64, device=dev); Pt[:, :V] = torch.from_numpy(P)
    S = torch.zeros(V, Vm, dtype=torch.float64, device=dev)  # per-state sum of log Q
    cnt = torch.zeros(V, dtype=torch.float64, device=dev)
    A = torch.zeros(V, Vm, dtype=torch.float64, device=dev)  # per-state sum of Q (for the arithmetic mean)
    d_sum = d_sq = ls_sum = le_sum = 0.0; n = 0               # d = sample loss - expected loss, per position
    with torch.no_grad():
        for w0 in range(0, nwin, a.batch):
            ws = range(w0, min(w0 + a.batch, nwin))
            x = torch.stack([torch.from_numpy(val[w * B:w * B + B]) for w in ws]).to(dev)
            y = torch.stack([torch.from_numpy(val[w * B + 1:w * B + 1 + B]) for w in ws]).to(dev)
            z, _ = model(x)                                   # fp32 (no autocast)
            lq = F.log_softmax(z.float(), -1).double().reshape(-1, Vm)
            s, yy = x.reshape(-1), y.reshape(-1)
            S.index_add_(0, s, lq); A.index_add_(0, s, lq.exp()); cnt.index_add_(0, s, torch.ones_like(s, dtype=torch.float64))
            ls = -lq.gather(1, yy[:, None]).squeeze(1)                    # sample loss
            le = -(Pt[s] * lq).sum(1)                                     # expected loss under the true P
            d = ls - le
            d_sum += d.sum().item(); d_sq += (d * d).sum().item()
            ls_sum += ls.sum().item(); le_sum += le.sum().item(); n += d.numel()

    S, cnt, A = S.cpu().numpy(), cnt.cpu().numpy(), A.cpu().numpy()
    seen = cnt > 0
    G = S[seen] / cnt[seen][:, None]
    logZ = np.logaddexp.reduce(G, axis=1)
    logQt = G - logZ[:, None]
    Ps, lPs = P[seen], logP[seen]
    KL = (Ps * (lPs - logQt[:, :V])).sum(1)
    w = cnt[seen] / cnt.sum()
    Hbar, TR, CTX = float((w * H_s[seen]).sum()), float((w * KL).sum()), float((w * -logZ).sum())

    # arithmetic-mean variant and the predictor that uses the first-order frequencies of the training bin (add-0.5)
    Am = A[seen][:, :V] / cnt[seen][:, None]
    TR_a = float((w * (Ps * (lPs - np.log(Am))).sum(1)).sum())
    dP = pi[None, :] - Ps
    lam_s = ((Am - Ps) * dP).sum(1) / (dP * dP).sum(1)

    tr = np.fromfile(os.path.join(a.data_dir, "train.bin"), dtype=np.uint16).astype(np.int64)
    M = np.full((V, V), 0.5); np.add.at(M, (tr[:-1], tr[1:]), 1.0); M /= M.sum(1, keepdims=True)
    TR_hat = float((w * (Ps * (lPs - np.log(M[seen]))).sum(1)).sum())

    L_sample, L_exp = ls_sum / n, le_sum / n
    se = float(np.sqrt(max(d_sq / n - (d_sum / n) ** 2, 0.0) / n))
    out = dict(ckpt=a.ckpt, iter=int(blob.get("iter", -1)), temperature=meta["temperature"], n_pos=int(n),
               n_states_seen=int(seen.sum()), L_sample=L_sample, L_exp=L_exp, H=Hbar, TR=TR, CTX=CTX,
               identity_err=L_exp - (Hbar + TR + CTX), sample_minus_expected=L_sample - L_exp, sample_minus_expected_se=se,
               TR_a=TR_a, CTX_a=L_exp - Hbar - TR_a,
               lam=float((w * lam_s).sum()), Phat_TR=TR_hat, Phat_L_exp=Hbar + TR_hat,
               entropy_rate_nats_meta=meta["entropy_rate_bits"] * np.log(2))
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
