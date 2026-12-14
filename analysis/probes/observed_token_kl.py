"""Observed-token influence probe (Sec. 5, the KL sentence): how much a model trusts the input token x_t on real text.

At position t it computes the next-token prediction q(. | x_<=t) on the original input and on inputs where x_t alone is replaced by a random token z,
and records the influence s_t = mean_z KL(q_orig || q_z) in nats; a model that trusts x_t less has a smaller s_t. It also records the surprisal -log q(x_t | x_<t).
The substitute z is the same for all models: uniform on [0, V), excluding x_t and the mask id. No mark vector is used (inputs are treated as clean).
Inputs: checkpoints under --runs-dir and a token bin; outputs: per-run .npz and .json in --out-dir.

Usage:
  python observed_token_kl.py --runs-dir runs --runs r1 r2 ... --data-dir data_bin_babylm10m_16k --out-dir probe_out
  python observed_token_kl.py --selftest
"""
import argparse, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "..", "src"))  # model.py lives in ../../src/


def make_design(n_tok, V, mask_id, windows, length, per_win, subs, t_min, seed=0):
    rng = np.random.default_rng(seed)
    starts = np.arange(windows) * length
    assert starts[-1] + length <= n_tok
    T = np.stack([np.sort(rng.choice(np.arange(t_min, length), per_win, replace=False)) for _ in range(windows)])
    return starts, T, rng


def draw_subs(rng, xt, V, mask_id, subs):
    Z = rng.integers(0, V, size=(len(xt), subs))
    bad = (Z == xt[:, None]) | (Z == mask_id)
    while bad.any():
        Z[bad] = rng.integers(0, V, size=int(bad.sum()))
        bad = (Z == xt[:, None]) | (Z == mask_id)
    return Z


def probe(model, W, T, Z, batch, dev):
    """W: windows (n x L), T: positions per window (n x m), Z: substitute tokens per position (n*m x K). Returns influence s, surprisal u and the original next-token loss nll."""
    import torch
    import torch.nn.functional as F
    n, L = W.shape; m = T.shape[1]; K = Z.shape[1]
    wi = np.repeat(np.arange(n), m); ti = T.reshape(-1)
    lp_orig = []; u = []; nll = []
    with torch.no_grad():
        for i in range(0, n, batch):
            x = torch.from_numpy(W[i:i + batch]).to(dev)
            lp = F.log_softmax(model(x)[0].float(), -1)
            tt = torch.from_numpy(T[i:i + batch]).to(dev)
            r = torch.arange(x.shape[0], device=dev)[:, None]
            lp_orig.append(lp[r, tt].cpu())                                             # next-token prediction at position t
            u.append((-lp[r, tt - 1].gather(-1, x[r, tt][..., None]).squeeze(-1)).cpu().reshape(-1))   # surprisal of x_t
            nxt = torch.clamp(tt + 1, max=L - 1)
            nll.append((-lp[r, tt].gather(-1, x[r, nxt][..., None]).squeeze(-1)).cpu().reshape(-1))
        lp_orig = torch.cat([a.reshape(-1, a.shape[-1]) for a in lp_orig])
        u = torch.cat(u).numpy(); nll = torch.cat(nll).numpy()
        P = len(wi); kl = np.zeros((P, K)); ident = 0.0
        jobs = [(p, k) for p in range(P) for k in range(K)]
        for j0 in range(0, len(jobs), batch):
            J = jobs[j0:j0 + batch]
            p_ = np.array([a for a, _ in J]); k_ = np.array([b for _, b in J])
            x = W[wi[p_]].copy(); x[np.arange(len(J)), ti[p_]] = Z[p_, k_]
            lp = F.log_softmax(model(torch.from_numpy(x).to(dev))[0].float(), -1)
            lz = lp[torch.arange(len(J), device=dev), torch.from_numpy(ti[p_]).to(dev)].cpu()
            lo = lp_orig[torch.from_numpy(p_)]
            kl[p_, k_] = (lo.exp() * (lo - lz)).sum(-1).numpy()
            if j0 == 0:                                                                  # identity check: with z = x_t the prediction must equal the original one
                x2 = W[wi[p_]]
                lp2 = F.log_softmax(model(torch.from_numpy(x2).to(dev))[0].float(), -1)
                l2 = lp2[torch.arange(len(J), device=dev), torch.from_numpy(ti[p_]).to(dev)].cpu()
                ident = float((l2 - lo).abs().max())
    return kl.mean(1), kl, u, nll, ident


def selftest():
    import torch
    from model import GPT, GPTConfig
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=50, n_layer=2, n_embd=32, n_head=4, n_kv_head=2, ffn_hidden=64, max_seq_len=64)
    m = GPT(cfg).eval()
    data = np.random.default_rng(1).integers(0, 50, 2000).astype(np.int64)
    starts, T, rng = make_design(len(data), 50, 1, 8, 64, 5, 1, 8)
    W = np.stack([data[s:s + 64] for s in starts]); xt = W[np.repeat(np.arange(8), 5), T.reshape(-1)]
    Z = draw_subs(rng, xt, 50, 1, 3)
    assert not ((Z == xt[:, None]) | (Z == 1)).any()
    s, kl, u, nll, ident = probe(m, W, T, Z, 7, "cpu")
    assert ident < 1e-5 and (kl >= -1e-6).all() and s.shape == (40,)
    # causality: changing tokens after t leaves the prediction at t unchanged
    x = torch.from_numpy(W[:1].copy()); y = x.clone(); y[0, 40:] = 0
    with torch.no_grad():
        a = m(x)[0][0, 39]; b = m(y)[0][0, 39]
    assert float((a - b).abs().max()) < 1e-5
    # recompute the influence by hand once: first position, first substitute token
    p0, t0 = 0, int(T[0, 0]); x = torch.from_numpy(W[:1].copy()); xz = x.clone(); xz[0, t0] = int(Z[0, 0])
    with torch.no_grad():
        lo = torch.log_softmax(m(x)[0][0, t0], -1); lz = torch.log_softmax(m(xz)[0][0, t0], -1)
    assert abs(float((lo.exp() * (lo - lz)).sum()) - kl[0, 0]) < 1e-5
    print("selftest OK, identity max diff", ident)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir"); ap.add_argument("--runs", nargs="*"); ap.add_argument("--ckpt", default="ckpt.pt")
    ap.add_argument("--data-dir"); ap.add_argument("--split", default="val"); ap.add_argument("--out-dir")
    ap.add_argument("--windows", type=int, default=256); ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--per-win", type=int, default=16); ap.add_argument("--subs", type=int, default=4)
    ap.add_argument("--t-min", type=int, default=64); ap.add_argument("--mask-id", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    import torch
    from model import GPT, GPTConfig
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.fromfile(os.path.join(a.data_dir, f"{a.split}.bin"), dtype=np.uint16).astype(np.int64)
    os.makedirs(a.out_dir, exist_ok=True)
    V = None; design = None
    for run in a.runs:
        blob = torch.load(os.path.join(a.runs_dir, run, a.ckpt), map_location="cpu")
        cfg = GPTConfig(**blob["cfg"]); cfg.grad_checkpoint = False
        if V is None:
            V = cfg.vocab_size
            starts, T, rng = make_design(len(data), V, a.mask_id, a.windows, a.length, a.per_win, a.subs, a.t_min)
            W = np.stack([data[s:s + a.length] for s in starts])
            xt = W[np.repeat(np.arange(a.windows), a.per_win), T.reshape(-1)]
            Z = draw_subs(rng, xt, V, a.mask_id, a.subs)
            np.savez(os.path.join(a.out_dir, "design.npz"), starts=starts, T=T, Z=Z, xt=xt)
        assert cfg.vocab_size == V
        m = GPT(cfg); m.load_state_dict(blob["model"]); m.to(dev).eval()
        s, kl, u, nll, ident = probe(m, W, T, Z, a.batch, dev)
        np.savez(os.path.join(a.out_dir, f"{run}.npz"), s=s, kl=kl, u=u, nll=nll)
        rec = dict(run=run, iter=int(blob.get("iter", -1)), n_pos=int(len(s)), identity_max_diff=ident,
                   s_mean=float(s.mean()), u_mean=float(u.mean()), nll_mean=float(nll.mean()))
        json.dump(rec, open(os.path.join(a.out_dir, f"{run}.json"), "w"), indent=1)
        print(json.dumps(rec), flush=True)
        del m; torch.cuda.empty_cache() if dev == "cuda" else None


if __name__ == "__main__":
    main()
