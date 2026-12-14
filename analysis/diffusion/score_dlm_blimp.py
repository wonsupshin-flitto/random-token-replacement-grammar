"""Sentence scores of public discrete diffusion language models (AR, MDLM, SEDD, Duo; trained on OpenWebText, GPT-2 tokenizer) on BLiMP pairs.

Used for the diffusion-model check. Needs only torch, transformers and omegaconf. The model structure and losses are ported from the official code below.
- Backbone: DIT of the Duo repository `models/dit.py` (same computation as MDLM `models/dit.py` and `models/autoregressive.py`).
  PyTorch SDPA replaces flash-attn, and the same formula (non-interleaved, on q and k only) replaces flash-attn rotary embeddings.
- Losses: `AR.nll`, `MDLM.nll_per_token`, `SEDDAbsorb.nll_per_token` and `DUO_BASE.nll_per_token` of the Duo repository `algo.py`.
- Noise: the defaults of the Duo repository used by its official evaluation scripts (`scripts/eval_owt_*.sh`): log-linear eps 1e-3, sampling_eps 1e-3,
  stratified (antithetic) time samples. The script does not branch on the config stored in the checkpoint.
- Weights: EMA as in the official evaluation. shadow_params are matched to the parameter keys of the checkpoint state_dict in order (buffers excluded).

Sentence score = negative log-likelihood sum of [BOS] sentence [EOS]. AR is exact (from the token after BOS); for diffusion models it is the ELBO token sum
averaged over n_t time samples. The two sentences of a pair use the same random numbers (time, mask uniform numbers, replacement tokens), i.e. common random numbers.
Each sentence estimate stays unbiased and only the variance of the within-pair difference shrinks.
Inputs: checkpoint, BLiMP jsonl directory; output: gzipped JSON with per-pair NLLs.
"""
import argparse, glob, gzip, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

EPS = 1e-3          # noise eps (Duo repository configs/noise/log-linear.yaml)
SAMPLING_EPS = 1e-3  # configs/config.yaml training.sampling_eps
BOS = EOS = 50256
NEG_INF = -1000000.0


# ---------------------------------------------------------------- backbone (Duo models/dit.py)
def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class Rotary(nn.Module):
    def __init__(self, dim, base=10_000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()  # (s, d)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x, cos, sin):
    """Same as flash_attn apply_rotary_emb_torch(interleaved=False). x: (b, s, h, d), cos and sin: (s, d)"""
    cos, sin = cos[:, None, :].to(x.dtype), sin[:, None, :].to(x.dtype)
    return x * cos + rotate_half(x) * sin


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t, max_period=10000):
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Block(nn.Module):
    """DDiTBlock (adaLN) and DDiTBlockCausal together. Parameters are registered in the same order as the original."""
    def __init__(self, dim, n_heads, adaLN, cond_dim=None, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.n_heads, self.adaLN = n_heads, adaLN
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim, bias=True), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim, bias=True))
        self.dropout2 = nn.Dropout(dropout)
        if adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)

    def forward(self, x, cos, sin, c, causal):
        b, s, _ = x.shape
        x_skip = x
        x = self.norm1(x)
        if self.adaLN:
            sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
            x = modulate(x, sh_msa, sc_msa)
        qkv = self.attn_qkv(x).view(b, s, 3, self.n_heads, -1)
        with torch.autocast("cuda", enabled=False):
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal)
        a = a.transpose(1, 2).reshape(b, s, -1)
        if self.adaLN:
            x = x_skip + g_msa * self.attn_out(a)
            x = x + g_mlp * self.mlp(modulate(self.norm2(x), sh_mlp, sc_mlp))
        else:
            x = x_skip + self.attn_out(a)
            x = x + self.mlp(self.norm2(x))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden, out, cond_dim, adaLN):
        super().__init__()
        self.norm_final = LayerNorm(hidden)
        self.linear = nn.Linear(hidden, out)
        self.adaLN = adaLN
        if adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden, bias=True)

    def forward(self, x, c):
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = self.adaLN_modulation(c)[:, None].chunk(2, dim=2)
            x = modulate(x, shift, scale)
        return self.linear(x)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab, dim)))

    def forward(self, x):
        return self.embedding[x]


class DIT(nn.Module):
    def __init__(self, vocab, causal, dim=768, cond_dim=128, n_blocks=12, n_heads=12):
        super().__init__()
        self.causal = causal
        self.vocab_embed = EmbeddingLayer(dim, vocab)
        if not causal:
            self.sigma_map = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // n_heads)
        self.blocks = nn.ModuleList([Block(dim, n_heads, adaLN=not causal, cond_dim=cond_dim) for _ in range(n_blocks)])
        self.output_layer = FinalLayer(dim, vocab, cond_dim, adaLN=not causal)

    def forward(self, x, sigma):
        h = self.vocab_embed(x)
        c = None if self.causal else F.silu(self.sigma_map(sigma))
        cos, sin = self.rotary_emb(x.shape[1], x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for blk in self.blocks:
                h = blk(h, cos, sin, c, self.causal)
            h = self.output_layer(h, c)
        return h


def load_model(path, kind, use_ema=True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    pkeys = [k for k in sd if not k.endswith("rotary_emb.inv_freq")]
    assert all(k.startswith("backbone.") for k in pkeys), "parameters outside the backbone exist"
    sh = ck["ema"]["shadow_params"]
    assert len(sh) == len(pkeys), f"{len(sh)} EMA tensors != {len(pkeys)} parameter keys"
    vocab = sd["backbone.vocab_embed.embedding"].shape[0]
    model = DIT(vocab, causal=(kind == "ar"))
    new, rel = {}, []
    for k, p in zip(pkeys, sh):
        assert p.shape == sd[k].shape, f"{k}: EMA {tuple(p.shape)} ≠ raw {tuple(sd[k].shape)}"
        rel.append(float((p.float() - sd[k].float()).norm() / (sd[k].float().norm() + 1e-12)))
        new[k[len("backbone."):]] = p if use_ema else sd[k]
    missing, unexpected = model.load_state_dict(new, strict=False)
    assert unexpected == [] and set(missing) == {"rotary_emb.inv_freq"}, (missing, unexpected)
    meta = dict(global_step=ck.get("global_step"), ema_num_updates=ck["ema"].get("num_updates"), vocab=vocab,
                n_params=len(pkeys), ema_raw_rel_diff_max=max(rel), ema_raw_rel_diff_median=float(np.median(rel)),
                saved_config={k: str(v) for k, v in _saved_names(ck["hyper_parameters"]["config"]).items()})
    return model, meta


def _saved_names(cfg):
    from omegaconf import OmegaConf
    d = OmegaConf.to_container(cfg, resolve=False)
    out = {k: d.get(k) for k in ["backbone", "parameterization", "diffusion", "time_conditioning"] if k in d}
    if "algo" in d:
        out.update({f"algo.{k}": d["algo"].get(k) for k in ["name", "parameterization", "time_conditioning"]})
    out["noise"] = d.get("noise")
    out["data.train"] = d.get("data", {}).get("train")
    out["data.tokenizer"] = d.get("data", {}).get("tokenizer_name_or_path")
    return out


# ---------------------------------------------------------------- losses (Duo algo.py, alpha notation)
def noise(t):
    alpha = 1 - (1 - EPS) * t
    dalpha = -(1 - EPS) * torch.ones_like(t)
    return alpha, dalpha


def elbo_rows(model, kind, x0, t, r, z, vocab):
    """x0: (R, L) target tokens; t, r, z: per-row time (R,), mask uniform numbers (R, L), replacement tokens (R, L). Returns the token sum (R,)."""
    mask_index = vocab - 1
    alpha, dalpha = noise(t)                       # (R,)
    sigma = -torch.log(alpha)
    move = r < (1 - alpha)[:, None]
    if kind in ("mdlm", "sedd"):
        xt = torch.where(move, torch.full_like(x0, mask_index), x0)
    else:
        xt = torch.where(move, z, x0)
    sig_in = torch.zeros_like(sigma) if kind == "mdlm" else sigma  # MDLM uses time_conditioning=False
    logits = model(xt, sig_in)
    if kind == "mdlm":
        lg = logits[move].float()                  # (M, V) only masked positions carry loss
        lg[:, mask_index] += NEG_INF
        logp = lg.gather(-1, x0[move][:, None]).squeeze(-1) - torch.logsumexp(lg, -1)
        coef = (dalpha / (1 - alpha))[:, None].expand_as(x0)[move]
        tok = torch.zeros(x0.shape, device=x0.device, dtype=torch.float32)
        tok[move] = logp * coef
        return tok.sum(-1)
    if kind == "sedd":
        lg = logits[move].float()
        sig = sigma[:, None].expand_as(x0)[move].double()
        esig_log = torch.where(sig < 0.5, torch.expm1(sig), sig.exp() - 1).log()
        log_norm = esig_log + math.log(vocab - 1)
        lse = torch.logsumexp(lg.index_fill(1, torch.tensor([mask_index], device=lg.device), float("-inf")), -1).double()
        pos = torch.exp(lse - log_norm)
        q_ratio = 1 / torch.expm1(sig)
        neg = q_ratio * (lg.gather(-1, x0[move][:, None]).squeeze(-1).double() - log_norm)
        const = q_ratio * (q_ratio.log() - 1)
        dsig = (-dalpha / alpha)[:, None].expand_as(x0)[move].double()
        tok = torch.zeros(x0.shape, device=x0.device, dtype=torch.float64)
        tok[move] = dsig * (pos - neg + const)
        return tok.sum(-1).float()
    # duo (DUO_BASE.nll_per_token)
    V = vocab
    a = alpha[:, None]; da = dalpha[:, None]
    x_reconst = logits.float().log_softmax(-1).exp()
    x_bar = V * a[:, :, None] * x_reconst + 1 - a[:, :, None]
    coeff = da / (V * a)
    x_eq = (x0 == xt).float(); x_neq = 1 - x_eq
    xbar_xt = (1 - a) + V * a * x_eq
    xbar_theta_xt = x_bar.gather(-1, xt[..., None]).squeeze(-1)
    xbar_theta_x = x_bar.gather(-1, x0[..., None]).squeeze(-1)
    term1 = V * (1 / xbar_xt - 1 / xbar_theta_xt)
    const = (1 - a) / (V * a + 1 - a)
    term2_coefs = x_eq * const + x_neq
    term2_offset = ((V - 1) * const * x_eq - (1 / const) * x_neq) * const.log()
    term2_theta = -term2_coefs * (x_bar.log().sum(-1) - V * xbar_theta_xt.log())
    term2_theta = term2_theta - V * a / (1 - a) * (xbar_theta_x.log() - xbar_theta_xt.log()) * x_neq
    return (coeff * (term1 - (term2_theta + term2_offset))).sum(-1)


def ar_rows(model, x0):
    out = model(x0[:, :-1], None).float()
    out[:, :, 50257] = NEG_INF
    lp = out.log_softmax(-1).gather(-1, x0[:, 1:, None]).squeeze(-1)
    return -lp.sum(-1)


# ---------------------------------------------------------------- BLiMP
def load_blimp(d):
    P = []
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        pos = {}
        for l in open(f):
            r = json.loads(l); u = r["UID"]; i = pos.get(u, 0); pos[u] = i + 1
            P.append((u, i, r["sentence_good"].strip(), r["sentence_bad"].strip()))
    return P


def pair_random(seed, pid, n_t, L, vocab):
    """Common random numbers of pair pid. The time samples use the same stratified formula as `_sample_t` of Duo/MDLM."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + pid)
    u = torch.rand(n_t, generator=g)
    u = (u / n_t + torch.arange(n_t) / n_t) % 1
    t = (1 - SAMPLING_EPS) * u + SAMPLING_EPS
    r = torch.rand(n_t, L, generator=g)
    z = torch.randint(0, vocab, (n_t, L), generator=g)
    return t, r, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", required=True, choices=["ar", "mdlm", "sedd", "duo"])
    ap.add_argument("--blimp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-t", type=int, default=512); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tok-budget", type=int, default=12288, help="upper bound of rows x length per forward pass")
    ap.add_argument("--limit", type=int, default=0, help="number of evenly spaced pairs (for quick checks); 0 means all")
    ap.add_argument("--raw", action="store_true", help="use the raw weights instead of EMA (for checks)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    dev = torch.device(a.device)
    model, meta = load_model(a.ckpt, a.kind, use_ema=not a.raw)
    model = model.to(dev).eval()
    V = meta["vocab"]
    tok = AutoTokenizer.from_pretrained("gpt2")
    P = load_blimp(a.blimp)
    if a.limit:
        P = [P[i] for i in np.linspace(0, len(P) - 1, a.limit).round().astype(int)]
    enc = lambda s: [BOS] + tok(s, add_special_tokens=False)["input_ids"] + [EOS]
    X = [(enc(g), enc(b)) for _, _, g, b in P]
    # sentence-level jobs: (pair id, 0=good/1=bad), grouped by length
    jobs = {}
    for pid, (xg, xb) in enumerate(X):
        jobs.setdefault(len(xg), []).append((pid, 0)); jobs.setdefault(len(xb), []).append((pid, 1))
    nll = np.zeros((len(P), 2))
    t0 = time.time(); done = 0
    with torch.no_grad():
        for L, js in sorted(jobs.items()):
            if a.kind == "ar":
                step = max(1, a.tok_budget // L)
                for i in range(0, len(js), step):
                    b = js[i:i + step]
                    x0 = torch.tensor([X[p][s] for p, s in b], device=dev)
                    v = ar_rows(model, x0).cpu().numpy()
                    for (p, s), val in zip(b, v): nll[p, s] = val
            else:
                spb = max(1, a.tok_budget // (a.n_t * L))       # sentences per batch
                rows_per = a.n_t if spb >= 1 and a.n_t * L <= a.tok_budget else max(1, a.tok_budget // L)
                for i in range(0, len(js), spb):
                    b = js[i:i + spb]
                    acc = torch.zeros(len(b), device=dev, dtype=torch.float64)
                    R = [pair_random(a.seed, p, a.n_t, max(len(X[p][0]), len(X[p][1])), V) for p, _ in b]
                    for j0 in range(0, a.n_t, rows_per):
                        j1 = min(a.n_t, j0 + rows_per)
                        x0 = torch.tensor([X[p][s] for p, s in b], device=dev).repeat_interleave(j1 - j0, 0)
                        t = torch.cat([r[0][j0:j1] for r in R]).to(dev)
                        rr = torch.cat([r[1][j0:j1, :L] for r in R]).to(dev)
                        zz = torch.cat([r[2][j0:j1, :L] for r in R]).to(dev)
                        v = elbo_rows(model, a.kind, x0, t, rr, zz, V).double().view(len(b), j1 - j0)
                        acc += v.sum(1)
                    v = (acc / a.n_t).cpu().numpy()
                    for (p, s), val in zip(b, v): nll[p, s] = val
            done += len(js)
            print(f"L={L} sentences {len(js)} done {done}/{2*len(P)} {time.time()-t0:.0f}s", flush=True)
    lens = np.array([[len(xg), len(xb)] for xg, xb in X])
    out = dict(meta=dict(kind=a.kind, ckpt=a.ckpt, n_t=a.n_t, seed=a.seed, weights="raw" if a.raw else "ema",
                         n_pairs=len(P), seconds=round(time.time() - t0), eps=EPS, sampling_eps=SAMPLING_EPS, **meta,
                         nll_per_token_good=float(nll[:, 0].sum() / (lens[:, 0] - 1).sum()),
                         acc=float(np.mean(nll[:, 0] < nll[:, 1])),
                         peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None),
               pairs=[dict(uid=u, k=k, nll_good=round(float(n[0]), 5), nll_bad=round(float(n[1]), 5),
                           len_good=int(l[0]), len_bad=int(l[1])) for (u, k, _, _), n, l in zip(P, nll, lens)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with gzip.open(a.out, "wt") as f:
        json.dump(out, f)
    print(json.dumps(out["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
