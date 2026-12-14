"""Compare the per-position back-off of a trained model with a Bayes predictor that assumes corrupted inputs (feeds tab:markov, column rho).

On clean validation windows, for each position t it computes D_t = KL(P_{x_t} || Q_t) (expected excess loss of the model prediction Q_t)
and D*_t = KL(P_{x_t} || Q*_t) (same for the hidden-Markov-model filter Q*_t that assumes corruption with rate p and uniform replacement),
then averages the Spearman correlation of (D, D*) within each state x_t = s, weighted by position count (states with at least 20 positions).
The filter resets to the prior pi at every window (same update as hmm_nll in hmm_bias.py). Windows are the same as in ctx_split.py.
Mean D should equal L_exp - H from ctx_split.py and mean D* should equal L_exp - H of the filter from hmm_floor.py.

Usage:
  python bayes_backoff.py --ckpt runs/x/ckpt_best.pt --data-dir data_bin_mk_t05 --out x.json [--max-windows 97]
"""
import argparse, json, os, sys
import numpy as np


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def within_state(s, a, b, min_n=20):
    num = den = 0.0
    for v in np.unique(s):
        m = s == v
        if m.sum() < min_n: continue
        r = spearman(a[m], b[m])
        if np.isnan(r): continue
        num += m.sum() * r; den += m.sum()
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-windows", type=int, default=97); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--p", type=float, default=0.15); ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))
    from model import GPT, GPTConfig  # model.py and markov_source.py live in ../../src/
    from markov_source import build_transition, stationary

    meta = json.load(open(os.path.join(a.data_dir, "meta.json")))
    V = meta["vocab_size"]
    P = build_transition(V, meta["temperature"], np.random.default_rng(meta["seed"]))
    pi = stationary(P)
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.ckpt, map_location="cpu")
    cfg = GPTConfig(**blob["cfg"]); cfg.grad_checkpoint = False
    model = GPT(cfg); model.load_state_dict(blob["model"]); model.to(dev).eval()
    Vm, B = cfg.vocab_size, cfg.max_seq_len
    q = 1.0 / Vm                                              # uniform replacement (training code uses randint(0, Vm))
    val = np.fromfile(os.path.join(a.data_dir, "val.bin"), dtype=np.uint16).astype(np.int64)
    nwin = min((len(val) - 1) // B, a.max_windows)

    Pt = torch.from_numpy(P).to(dev)                          # float64
    lPt = torch.log(Pt); pit = torch.from_numpy(pi).to(dev)
    Ds, Dbs, ws, lrs, ss = [], [], [], [], []
    with torch.no_grad():
        for w0 in range(0, nwin, a.batch):
            idx = range(w0, min(w0 + a.batch, nwin)); K = len(idx)
            x = torch.stack([torch.from_numpy(val[w * B:w * B + B]) for w in idx]).to(dev)
            z, _ = model(x)
            lq = F.log_softmax(z.float(), -1).double()[..., :V]               # (K, B, V)
            Px, lPx = Pt[x], lPt[x]                                           # true next-token distribution (K, B, V)
            D = (Px * (lPx - lq)).sum(-1)
            # HMM filter under the corruption assumption: prior = P(x_t | earlier observations), posterior ∝ prior(j) [p q + (1-p) 1(j = x_t)]
            prior = pit.expand(K, V).clone(); rows = torch.arange(K, device=dev)
            Db = torch.empty(K, B, dtype=torch.float64, device=dev)
            W = torch.empty_like(Db); LR = torch.empty_like(Db)
            for t in range(B):
                y = x[:, t]; r = prior[rows, y]
                W[:, t] = a.p * q / ((1 - a.p) * r + a.p * q)                 # the weight w of Proposition 2
                LR[:, t] = torch.log(r)
                post = prior * (a.p * q); post[rows, y] += (1 - a.p) * r
                post /= post.sum(1, keepdim=True)
                prior = post @ Pt                                              # Q*_t
                Db[:, t] = (Px[:, t] * (lPx[:, t] - torch.log(prior))).sum(-1)
            Ds.append(D.cpu().numpy().ravel()); Dbs.append(Db.cpu().numpy().ravel())
            ws.append(W.cpu().numpy().ravel()); lrs.append(LR.cpu().numpy().ravel()); ss.append(x.cpu().numpy().ravel())
    D, Db, W, LR, S = map(np.concatenate, (Ds, Dbs, ws, lrs, ss))

    dec = np.quantile(Db, np.linspace(0, 1, 11)); bins = np.clip(np.searchsorted(dec, Db, side="right") - 1, 0, 9)
    out = dict(ckpt=a.ckpt, iter=int(blob.get("iter", -1)), temperature=meta["temperature"], p=a.p, q=q,
               n_pos=int(len(D)), n_windows=int(nwin), mean_D=float(D.mean()), mean_Dstar=float(Db.mean()),
               mean_w=float(W.mean()),
               rho_within=within_state(S, D, Db), rho_global=spearman(D, Db),
               rho_within_surprisal=within_state(S, D, -LR),
               decile_mean_D=[float(D[bins == k].mean()) for k in range(10)],
               decile_mean_Dstar=[float(Db[bins == k].mean()) for k in range(10)])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("decile")}))


if __name__ == "__main__":
    main()
