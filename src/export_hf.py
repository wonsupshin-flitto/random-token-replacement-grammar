"""Convert a checkpoint of our GPT to a HuggingFace LlamaForCausalLM directory (for the BabyLM evaluation pipeline).

The architecture matches Llama (GQA + RoPE + RMSNorm pre-norm + SwiGLU + tied embedding, no bias).
The only difference is the RoPE rotation pairing. Our apply_rope rotates adjacent pairs (0,1),(2,3)...
while HF Llama rotates (j, j+hd/2) pairs via rotate_half. So the q and k output rows of every head are
reordered to [even dims, odd dims]. q and k change together, so attention scores are unchanged.

Tokenizer: the SentencePiece .model is wrapped as a LlamaTokenizerFast. Training data has only EOS
between documents and no BOS, so the token prepended to a sentence is EOS (bos_token = eos piece).
This avoids giving the model a BOS id (1) it never saw in training.

Usage:
  python export_hf.py --ckpt runs/x/ckpt.pt --tokenizer tok.model --out hf/x
  python export_hf.py --selftest          # check logits on a small random model (CPU)
"""
import argparse, os
import torch


def rope_perm(n_heads, hd):
    """Row indices per head in the order [0,2,4,...,1,3,5,...]."""
    per = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])
    return torch.cat([per + h * hd for h in range(n_heads)])


def to_hf(model):
    from transformers import LlamaConfig, LlamaForCausalLM
    c = model.cfg
    hcfg = LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.n_embd, intermediate_size=c.ffn_hidden,
        num_hidden_layers=c.n_layer, num_attention_heads=c.n_head,
        num_key_value_heads=c.n_kv_head, head_dim=c.head_dim,
        max_position_embeddings=c.max_seq_len, rope_theta=c.rope_theta,
        rms_norm_eps=1e-6, hidden_act="silu", tie_word_embeddings=c.tie_embeddings,
        attention_bias=False, mlp_bias=False, torch_dtype="float32",
    )
    hf = LlamaForCausalLM(hcfg)
    pq, pk = rope_perm(c.n_head, c.head_dim), rope_perm(c.n_kv_head, c.head_dim)
    sd = {"model.embed_tokens.weight": model.tok_emb.weight,
          "model.norm.weight": model.norm_f.weight}
    for i, b in enumerate(model.blocks):
        p = f"model.layers.{i}."
        sd[p + "input_layernorm.weight"] = b.n1.weight
        sd[p + "post_attention_layernorm.weight"] = b.n2.weight
        sd[p + "self_attn.q_proj.weight"] = b.attn.q.weight[pq]
        sd[p + "self_attn.k_proj.weight"] = b.attn.k.weight[pk]
        sd[p + "self_attn.v_proj.weight"] = b.attn.v.weight
        sd[p + "self_attn.o_proj.weight"] = b.attn.o.weight
        sd[p + "mlp.gate_proj.weight"] = b.mlp.gate.weight
        sd[p + "mlp.up_proj.weight"] = b.mlp.up.weight
        sd[p + "mlp.down_proj.weight"] = b.mlp.down.weight
    if not c.tie_embeddings:
        sd["lm_head.weight"] = model.lm_head.weight
    missing, unexpected = hf.load_state_dict({k: v.detach().clone() for k, v in sd.items()}, strict=False)
    missing = [m for m in missing if not (c.tie_embeddings and m == "lm_head.weight")]
    assert not missing and not unexpected, (missing, unexpected)
    hf.tie_weights()
    return hf.eval()


PROBES = ["The cat sat on the mat. Is this ok?", "A: Did I?\nB: Yes,  she did. ", " is worn in  a pool",
           "rip ", "naïve café ﬁne", "Tab\tseparated ‘quotes’ — dash"]


def save_tokenizer(tok_path, out):
    """The evaluation pipeline needs a fast tokenizer (offset mapping). The converted fast tokenizer lacks
    SentencePiece normalization (nmt_nfkc: newline/tab to space, collapse repeated spaces, strip), so its ids
    differ from sp.encode. The same normalization is attached as a normalizer."""
    from transformers import LlamaTokenizerFast
    from tokenizers import normalizers, Regex
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=tok_path)
    eos = sp.id_to_piece(sp.eos_id())
    tok = LlamaTokenizerFast(vocab_file=tok_path, legacy=True, from_slow=True, add_bos_token=True,
                             add_eos_token=False, bos_token=eos, eos_token=eos,
                             unk_token=sp.id_to_piece(sp.unk_id()),
                             pad_token=sp.id_to_piece(sp.pad_id()) if sp.pad_id() >= 0 else eos)
    tok._tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.Replace(Regex("[​-‏  ﻿]"), " "),
        normalizers.Replace(Regex(r"\s+"), " "), normalizers.Strip(),
        normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    for p in PROBES:
        assert tok(p)["input_ids"] == [sp.eos_id()] + sp.encode(p), f"tokenizer mismatch: {p!r}"
    tok.save_pretrained(out)


def selftest():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model import GPT, GPTConfig
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=512, n_layer=3, n_head=8, n_kv_head=2, n_embd=128,
                    ffn_hidden=352, max_seq_len=64)
    m = GPT(cfg).eval()
    for p in m.parameters():                      # perturb norm weights too, as after training
        p.data.add_(torch.randn_like(p) * 0.02)
    hf = to_hf(m)
    x = torch.randint(0, cfg.vocab_size, (2, 48))
    with torch.no_grad():
        a, _ = m(x)
        b = hf(x).logits
    d = (a - b).abs().max().item()
    print(f"max |logit diff| = {d:.2e}")
    assert d < 1e-4, "conversion mismatch"
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--tokenizer")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model import GPT, GPTConfig
    ck = torch.load(args.ckpt, map_location="cpu")
    m = GPT(GPTConfig(**ck["cfg"]))
    m.load_state_dict(ck["model"])
    hf = to_hf(m.eval())
    os.makedirs(args.out, exist_ok=True)
    hf.save_pretrained(args.out, safe_serialization=True)
    save_tokenizer(args.tokenizer, args.out)
    print(f"saved {args.out} (iter {ck.get('iter')})")


if __name__ == "__main__":
    main()
