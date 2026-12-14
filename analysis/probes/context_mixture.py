"""Measure whether a model mixes its prediction with a context-only prediction (feeds tab:weight).

At position t, with the none model:
  P(.)  = q_none(x_{t+1} = . | x_{<=t})        prediction that sees the observed token a = x_t
  r(b)  = q_none(x_t = b | x_{<t})             context prediction for the slot of a
  R(.)  = sum_b r(b) q_none(. | x_{<t}, b)      prediction that does not see a (approximated with the top K values of b, normalized by their mass)
For the prediction Q of each compared model it stores KL(Q || M) over a grid for four one-parameter families:
  mixR : M = (1-w) P + w R          temp : M = softmax(log P / tau)
  mixU : M = (1-l) P + l pi         mixV : M = (1-l) P + l / V
The fit (grid minimum, per-bin w, regression) is done by mixture_fit.py.
With --synthetic it builds synthetic Q per hypothesis from the none model's P and R instead of a compared model and stores the same curves (to check the fitting procedure).
Inputs: run checkpoints, a token bin and a design.npz; outputs: {name}_s{seed}.npz and .json in --out-dir.

Usage:
  python context_mixture.py --selftest
  python context_mixture.py --runs-dir runs --data-dir data_bin_babylm10m_16k --design design.npz --seed 1337 --conds replace replace_unigram ... --out-dir out [--synthetic]
"""
import argparse, json, math, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))  # model.py lives in ../../src/
G = 101
WGRID = np.linspace(0.0, 1.0, G)
TGRID = np.exp(np.linspace(0.0, math.log(8.0), G))


def load(path, dev):
    import torch
    from model import GPT, GPTConfig
    blob = torch.load(path, map_location="cpu")
    cfg = GPTConfig(**blob["cfg"]); cfg.grad_checkpoint = False
    m = GPT(cfg); m.load_state_dict(blob["model"]); m.to(dev).eval()
    return m, int(blob.get("iter", -1))


def base(model, W, T, K, batch, dev):
    """With the none model, compute per position log P, log R, r(a) and the top-K mass."""
    import torch, torch.nn.functional as F
    n, L = W.shape; m = T.shape[1]
    logP, logR, ra, cov = [], [], [], []
    with torch.no_grad():
        for i in range(n):
            x = torch.from_numpy(W[i:i + 1]).to(dev)
            lp = F.log_softmax(model(x)[0][0].float(), -1)                  # (L, V)
            for t in T[i]:
                t = int(t); a = int(W[i, t])
                lr = lp[t - 1]                                                # context prediction of x_t
                top = torch.topk(lr, K)
                ra.append(float(lr[a].exp())); cov.append(float(top.values.exp().sum()))
                logP.append(lp[t].cpu())
                acc = None
                for j in range(0, K, batch):
                    b = top.indices[j:j + batch]
                    xs = x[:, :t + 1].repeat(len(b), 1); xs[:, t] = b
                    lq = F.log_softmax(model(xs)[0][:, t].float(), -1)       # (k, V)
                    term = torch.logsumexp(top.values[j:j + batch, None] + lq, 0)
                    acc = term if acc is None else torch.logaddexp(acc, term)
                logR.append((acc - torch.logsumexp(top.values, 0)).cpu())
    return torch.stack(logP), torch.stack(logR), np.array(ra), np.array(cov)


def curves(logQ, logP, logR, logpi, dev, chunk=32):
    """Four KL(Q || M) curves over the grid, each of shape (n, G)."""
    import torch
    n, V = logQ.shape
    wg = torch.tensor(WGRID, dtype=torch.float32, device=dev)
    tg = torch.tensor(TGRID, dtype=torch.float32, device=dev)
    lw = torch.log(wg.clamp_min(1e-30)); l1w = torch.log((1 - wg).clamp_min(1e-30))
    out = {k: np.zeros((n, G), np.float32) for k in ("mixR", "temp", "mixU", "mixV")}
    lpi = logpi.to(dev); lv = torch.full((V,), -math.log(V), device=dev)
    for i in range(0, n, chunk):
        q = logQ[i:i + chunk].to(dev); p = logP[i:i + chunk].to(dev); r = logR[i:i + chunk].to(dev)
        Q = q.exp(); H = (Q * q).sum(-1, keepdim=True)                       # (c, 1)
        def mixkl(other):
            lm = torch.logaddexp(l1w[None, :, None] + p[:, None, :], lw[None, :, None] + other)   # (c, G, V)
            return (H - (Q[:, None, :] * lm).sum(-1)).cpu().numpy()
        out["mixR"][i:i + chunk] = mixkl(r[:, None, :])
        out["mixU"][i:i + chunk] = mixkl(lpi[None, None, :])
        out["mixV"][i:i + chunk] = mixkl(lv[None, None, :])
        lt = torch.log_softmax(p[:, None, :] / tg[None, :, None], -1)
        out["temp"][i:i + chunk] = (H - (Q[:, None, :] * lt).sum(-1)).cpu().numpy()
    return out


def stats(logQ, logP, logR, dev):
    import torch
    q, p, r = logQ.to(dev), logP.to(dev), logR.to(dev)
    klQP = (q.exp() * (q - p)).sum(-1); klPR = (p.exp() * (p - r)).sum(-1)
    return klQP.cpu().numpy(), klPR.cpu().numpy()


def synthetic(logP, logR, surp, lpa, dev):
    """Synthetic Q (log) per hypothesis. The mixing weight is a fixed w_t per position."""
    import torch
    p, r = logP.to(dev), logR.to(dev)
    sig = lambda z: 1 / (1 + np.exp(-z))
    s, u = surp, lpa                                                          # -log r(a), log pi(a)
    W = {
        "syn_bayes_uniform": sig(np.log(0.3 / 0.7) + (s - np.median(s))),
        "syn_bayes_unigram": sig(np.log(0.3 / 0.7) + (s - np.median(s)) + (u - np.median(u))),
        "syn_const": np.full_like(s, 0.3),
    }
    out = {}
    for k, w in W.items():
        wt = torch.tensor(w, dtype=torch.float32, device=dev)[:, None]
        out[k] = torch.logaddexp(torch.log1p(-wt) + p, torch.log(wt) + r).cpu()
    out["syn_temp"] = torch.log_softmax(p / 2.0, -1).cpu()
    return out, {k: v.tolist() for k, v in W.items()}


def run(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.fromfile(os.path.join(a.data_dir, f"{a.split}.bin"), dtype=np.uint16).astype(np.int64)
    tr = np.fromfile(os.path.join(a.data_dir, "train.bin"), dtype=np.uint16).astype(np.int64)
    d = np.load(a.design); starts, T = d["starts"][:a.windows], d["T"][:a.windows]
    W = np.stack([data[s:s + a.length] for s in starts])
    xt = W[np.repeat(np.arange(len(starts)), T.shape[1]), T.reshape(-1)]
    os.makedirs(a.out_dir, exist_ok=True)
    pre = lambda c: f"b_babylm10m_16k_97m_{c}_s{a.seed}"
    none, it = load(os.path.join(a.runs_dir, pre("none"), a.ckpt), dev)
    V = none.cfg.vocab_size
    logpi = torch.log(torch.tensor((np.bincount(tr, minlength=V) + 1.0) / (len(tr) + V), dtype=torch.float32))
    logP, logR, ra, cov = base(none, W, T, a.topk, a.batch, dev)
    surp = -np.log(ra); lpa = logpi.numpy()[xt]
    meta = dict(seed=a.seed, none_iter=it, n_pos=int(len(ra)), topk=a.topk, cov_mean=float(cov.mean()),
                cov_median=float(np.median(cov)))
    del none; torch.cuda.empty_cache() if dev == "cuda" else None
    def save(name, logQ, extra=None):
        c = curves(logQ, logP, logR, logpi, dev)
        klQP, klPR = stats(logQ, logP, logR, dev)
        np.savez(os.path.join(a.out_dir, f"{name}_s{a.seed}.npz"), surp=surp, lpa=lpa, cov=cov, klQP=klQP, klPR=klPR, **c)
        rec = dict(meta, name=name, klQP_mean=float(klQP.mean()), mixR_min_mean=float(c["mixR"].min(1).mean()), **(extra or {}))
        json.dump(rec, open(os.path.join(a.out_dir, f"{name}_s{a.seed}.json"), "w"), indent=1)
        print(json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)}), flush=True)
    if a.synthetic:
        syn, wts = synthetic(logP, logR, surp, lpa, dev)
        for k, lq in syn.items():
            save(k, lq, {"w_true": wts.get(k)})
        return
    for c in a.conds:
        other = c.startswith("none_seed")                                     # none run of another seed: floor from run-to-run differences alone
        path = os.path.join(a.runs_dir, f"b_babylm10m_16k_97m_none_s{c.split('none_seed')[1]}" if other else pre(c), a.ckpt)
        m, it2 = load(path, dev)
        lq = []
        with torch.no_grad():
            for i in range(len(starts)):
                lp = torch.log_softmax(m(torch.from_numpy(W[i:i + 1]).to(dev))[0][0].float(), -1)
                lq.append(lp[torch.from_numpy(T[i]).to(dev)].cpu())
        save(c, torch.cat(lq), {"iter": it2})
        del m; torch.cuda.empty_cache() if dev == "cuda" else None


def selftest():
    import torch
    from model import GPT, GPTConfig
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=40, n_layer=2, n_embd=32, n_head=4, n_kv_head=2, ffn_hidden=64, max_seq_len=64)
    m = GPT(cfg).eval()
    W = np.random.default_rng(1).integers(0, 40, (3, 64)); T = np.array([[10, 30], [20, 40], [50, 63]])
    # with K = V, R must be exact: compare with a hand-summed value
    logP, logR, ra, cov = base(m, W, T, 40, 7, "cpu")
    assert abs(cov.mean() - 1) < 1e-5
    with torch.no_grad():
        i, t = 1, 40; x = torch.from_numpy(W[i:i + 1])
        r = torch.softmax(m(x)[0][0, t - 1], -1); R = torch.zeros(40)
        for b in range(40):
            y = x.clone(); y[0, t] = b; R += r[b] * torch.softmax(m(y)[0][0, t], -1)
    assert float((R.log() - logR[3]).abs().max()) < 1e-4
    # later tokens have no influence (causality)
    with torch.no_grad():
        y = torch.from_numpy(W[:1].copy()); y[0, 11:] = 0
        assert float((torch.log_softmax(m(y)[0][0, 10], -1) - logP[0]).abs().max()) < 1e-5
    # a mixture built with a known w has its curve minimum at that w
    logpi = torch.log(torch.full((40,), 1 / 40))
    for w in (0.0, 0.25, 0.6):
        lq = torch.logaddexp(math.log1p(-w) + logP, math.log(max(w, 1e-30)) + logR) if w > 0 else logP.clone()
        c = curves(lq, logP, logR, logpi, "cpu")
        assert np.all(np.abs(WGRID[c["mixR"].argmin(1)] - w) <= 0.011), (w, WGRID[c["mixR"].argmin(1)])
        assert c["mixR"].min() > -1e-5
    # temperature 1 gives 0 at Q = P
    c = curves(logP, logP, logR, logpi, "cpu"); assert np.abs(c["temp"][:, 0]).max() < 1e-5
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir"); ap.add_argument("--data-dir"); ap.add_argument("--split", default="val")
    ap.add_argument("--design"); ap.add_argument("--seed", type=int); ap.add_argument("--conds", nargs="*", default=[])
    ap.add_argument("--out-dir"); ap.add_argument("--ckpt", default="ckpt.pt")
    ap.add_argument("--windows", type=int, default=256); ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--topk", type=int, default=128); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a)


if __name__ == "__main__":
    main()
