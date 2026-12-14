"""Build token .bin files from the BabyLM Strict-Small raw text.

A validation split is cut from the training text. Each source file is split into blocks of
consecutive lines, and the same fraction of blocks is drawn at random per source for validation.
Blocks are used so that adjacent lines of short-line corpora (e.g. dialogue) do not leak
across the train/validation boundary.

Encoding: each line is encoded separately and an EOS id is appended at the end of the line (no BOS).
With --train-tokenizer a SentencePiece model is trained on the training split only.

Usage:
  python build_babylm_bin.py --raw-dir babylm/strict_small --out-dir data_bin_babylm10m \
      --train-tokenizer --vocab 16000
  python build_babylm_bin.py --raw-dir ... --out-dir ... --tokenizer tok.model
Output: train.bin, val.bin (uint16), train.txt, val.txt, meta.json (+ tok_*.model)
"""
import argparse, glob, json, os, random
import numpy as np
import sentencepiece as spm


def split_blocks(path, block_lines, val_frac, rng):
    lines = [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    lines = [l for l in lines if l.strip()]
    blocks = [lines[i:i + block_lines] for i in range(0, len(lines), block_lines)]
    n_val = max(1, round(len(blocks) * val_frac))
    val_idx = set(rng.sample(range(len(blocks)), n_val))
    tr = [l for i, b in enumerate(blocks) if i not in val_idx for l in b]
    va = [l for i, b in enumerate(blocks) if i in val_idx for l in b]
    return tr, va


def encode(sp, lines, out_path, chunk=50000):
    eos, n, seen = sp.eos_id(), 0, np.zeros(sp.vocab_size(), dtype=bool)
    with open(out_path, "wb") as f:
        for i in range(0, len(lines), chunk):
            buf = []
            for enc in sp.encode(lines[i:i + chunk]):
                buf.extend(enc); buf.append(eos)
            arr = np.array(buf, dtype=np.uint16)
            seen[arr] = True
            arr.tofile(f); n += len(arr)
    return n, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="folder with the *.train.txt source files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default=None, help="existing SentencePiece .model (otherwise pass --train-tokenizer)")
    ap.add_argument("--train-tokenizer", action="store_true")
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--model-type", default="unigram", choices=["unigram", "bpe"])
    ap.add_argument("--block-lines", type=int, default=200)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens-per-step", type=int, default=8 * 2048, help="used to convert tokens to epochs (batch x block)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    files = sorted(glob.glob(os.path.join(args.raw_dir, "*.train.txt")))
    assert files, f"no *.train.txt in {args.raw_dir}"
    train, val, per_src = [], [], {}
    for p in files:
        tr, va = split_blocks(p, args.block_lines, args.val_frac, rng)
        src = os.path.basename(p).split(".")[0]
        per_src[src] = {"train_words": sum(len(l.split()) for l in tr),
                        "val_words": sum(len(l.split()) for l in va)}
        train += tr; val += va
    for name, lines in (("train", train), ("val", val)):
        with open(os.path.join(args.out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    if args.train_tokenizer:
        prefix = os.path.join(args.out_dir, f"tok_babylm_{args.vocab // 1000}k")
        spm.SentencePieceTrainer.train(
            input=os.path.join(args.out_dir, "train.txt"), model_prefix=prefix,
            vocab_size=args.vocab, model_type=args.model_type, character_coverage=0.9995,
            byte_fallback=True, input_sentence_size=5_000_000, shuffle_input_sentence=True,
            unk_id=0, bos_id=1, eos_id=2, pad_id=3,
            unk_piece="<unk>", bos_piece="<s>", eos_piece="</s>", pad_piece="<pad>",
            minloglevel=2)
        tok_path = prefix + ".model"
    else:
        assert args.tokenizer, "pass --tokenizer or --train-tokenizer"
        tok_path = args.tokenizer
    sp = spm.SentencePieceProcessor(model_file=tok_path)

    n_tr, seen = encode(sp, train, os.path.join(args.out_dir, "train.bin"))
    n_va, _ = encode(sp, val, os.path.join(args.out_dir, "val.bin"))
    words_tr = sum(v["train_words"] for v in per_src.values())
    meta = {
        "source": "BabyLM-community/BabyLM-2026-Strict-Small", "tokenizer": os.path.basename(tok_path),
        "vocab_size": sp.vocab_size(), "eos_id": sp.eos_id(), "block_lines": args.block_lines,
        "val_frac": args.val_frac, "seed": args.seed,
        "train_tokens": n_tr, "val_tokens": n_va, "train_words": words_tr,
        "val_words": sum(v["val_words"] for v in per_src.values()),
        "tokens_per_word": round(n_tr / words_tr, 4),
        # replacement draws uniformly from [0, vocab_size); this is the fraction of ids occurring in the training split
        "in_corpus_vocab_frac": round(float(seen.mean()), 4),
        "steps_per_epoch": round(n_tr / args.tokens_per_step, 1),
        "per_source": per_src,
    }
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
