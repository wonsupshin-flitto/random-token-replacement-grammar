"""Restoration probe for public diffusion LMs: at corrupted positions, save what the model predicts instead of the original token.

Model loading and the noise formulas are used as they are from `score_dlm_blimp.py`. The analysis (frequency measures) is done separately
on the saved per-position values by probe_analysis.py.

  --data wiki  : all 1,024-token windows (BOS, 1022 tokens, EOS) of the concatenated WikiText-103 test set
  --data blimp : BLiMP filtered good sentences as [BOS] sentence [EOS]
  --diag-sents FILE : instead of probing, print the accuracy at corrupted positions at t 0.05 for the first 20 sentences of FILE
                      (64 rows per sentence, seed 0), a quick check of the loaded model
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_dlm_blimp as S

NEG = -1e9


def corrupt(kind, x0, t, r, z, V):
    """Same corruption as score_dlm_blimp.elbo_rows. BOS and EOS positions are not corrupted."""
    alpha, _ = S.noise(t)
    move = r < (1 - alpha)[:, None]
    move[:, 0] = False; move[:, -1] = False
    xt = torch.where(move, torch.full_like(x0, V - 1) if kind in ("mdlm", "sedd") else z, x0)
    sigma = -torch.log(alpha)
    sig_in = torch.zeros_like(sigma) if kind == "mdlm" else sigma
    return xt, move, sig_in


def probe_rows(model, kind, x0, t, r, z, V, logpi):
    """Values per corrupted position (MDLM and SEDD: masked positions; Duo: xt != x0). main = for Duo the distribution without the visible token, raw = the distribution without that removal."""
    xt, move, sig_in = corrupt(kind, x0, t, r, z, V)
    pos = move & (xt != x0) if kind == "duo" else move
    lg = model(xt, sig_in)[pos].float()           # (M, V)
    lg[:, V - 1] = NEG                             # the mask token is not a candidate
    raw = lg.log_softmax(-1)
    main = raw
    if kind == "duo":
        lg2 = lg.clone(); lg2.scatter_(1, xt[pos][:, None], NEG)
        main = lg2.log_softmax(-1)
    pm, pr = main.exp(), raw.exp()
    return dict(row=pos.nonzero()[:, 0], x0=x0[pos], xt=xt[pos],
                top1_main=main.argmax(-1), top1_raw=raw.argmax(-1),
                elogpi_main=(pm * logpi).sum(-1), elogpi_raw=(pr * logpi).sum(-1),
                H_main=-(pm * main).sum(-1))


def diag(model, kind, V, dev, sents_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    sents = [l.strip() for l in open(sents_path)][:20]
    X = [[50256] + tok(s, add_special_tokens=False)["input_ids"] + [50256] for s in sents]
    g = torch.Generator().manual_seed(0); acc = []
    for x in X:
        x0 = torch.tensor([x]).repeat(64, 1); L = x0.shape[1]
        t = torch.full((64,), 0.05)
        r = torch.rand(64, L, generator=g); z = torch.randint(0, V, (64, L), generator=g)
        alpha, _ = S.noise(t); move = r < (1 - alpha)[:, None]        # this check also corrupts BOS and EOS
        xt = torch.where(move, torch.full_like(x0, V - 1) if kind in ("mdlm", "sedd") else z, x0)
        sig_in = torch.zeros(64) if kind == "mdlm" else -torch.log(alpha)
        with torch.no_grad():
            lg = model(xt.to(dev), sig_in.to(dev)).float().cpu()
        acc.append(float((lg.argmax(-1)[move] == x0[move]).float().mean()))
    print(json.dumps(dict(kind=kind, acc_t005=float(np.mean(acc)))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", required=True, choices=["mdlm", "sedd", "duo"])
    ap.add_argument("--data", choices=["wiki", "blimp"]); ap.add_argument("--blimp")
    ap.add_argument("--owt", help="npz written by owt_unigram.py"); ap.add_argument("--t", type=float, nargs="+", default=[0.15, 0.05, 0.5])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tok-budget", type=int, default=8192)
    ap.add_argument("--out"); ap.add_argument("--diag-sents", default=None); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, meta = S.load_model(a.ckpt, a.kind); model = model.to(dev).eval(); V = meta["vocab"]
    if a.diag_sents:
        return diag(model, a.kind, V, dev, a.diag_sents)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    c = np.load(a.owt); cnt = sum(c[k] for k in c.files).astype(np.float64) + 1.0
    lp = np.full(V, np.log(1.0 / cnt.sum())); lp[:50257] = np.log(cnt / cnt.sum())
    logpi = torch.tensor(lp, device=dev, dtype=torch.float32)
    if a.data == "wiki":
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
        ids = tok("".join(pq.read_table(p).column("text").to_pylist()), add_special_tokens=False)["input_ids"]
        X = [[50256] + ids[w * 1022:(w + 1) * 1022] + [50256] for w in range(len(ids) // 1022)]
    else:
        X = []
        for f in sorted(glob.glob(f"{a.blimp}/*.jsonl")):
            for l in open(f):
                X.append([50256] + tok(json.loads(l)["sentence_good"].strip(), add_special_tokens=False)["input_ids"] + [50256])
    by_len = {}
    for u, x in enumerate(X):
        by_len.setdefault(len(x), []).append(u)
    out = {}; t0 = time.time()
    with torch.no_grad():
        for tv in a.t:
            rec = {k: [] for k in ["unit", "x0", "xt", "top1_main", "top1_raw", "elogpi_main", "elogpi_raw", "H_main"]}
            for L, us in sorted(by_len.items()):
                step = max(1, a.tok_budget // L)
                for i in range(0, len(us), step):
                    b = us[i:i + step]
                    R = []
                    for u in b:                         # fixed random numbers per unit: the three models use the same positions and replacement tokens
                        g = torch.Generator().manual_seed(a.seed * 1_000_003 + u)
                        R.append((torch.rand(L, generator=g), torch.randint(0, V, (L,), generator=g)))
                    x0 = torch.tensor([X[u] for u in b], device=dev)
                    r = torch.stack([q[0] for q in R]).to(dev); z = torch.stack([q[1] for q in R]).to(dev)
                    t = torch.full((len(b),), tv, device=dev)
                    o = probe_rows(model, a.kind, x0, t, r, z, V, logpi)
                    rec["unit"].append(torch.tensor(b, device=dev)[o.pop("row")].cpu().numpy())
                    for k, v in o.items():
                        rec[k].append(v.cpu().numpy())
            rec = {k: np.concatenate(v) for k, v in rec.items()}
            acc = float((rec["top1_main"] == rec["x0"]).mean())
            print(f"t={tv} positions {len(rec['x0'])} accuracy(main) {acc:.4f} {time.time() - t0:.0f}s", flush=True)
            for k, v in rec.items():
                out[f"t{tv}_{k}"] = v
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, n_units=len(X), kind=a.kind, data=a.data, seed=a.seed,
                        peak_mem_mb=torch.cuda.max_memory_allocated() // 2**20 if dev.type == "cuda" else -1, **out)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
