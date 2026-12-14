#!/usr/bin/env bash
# Build the training data used in the paper. Run from the code_release directory.
#   BabyLM: token bins and a 16k SentencePiece tokenizer from the BabyLM Strict-Small raw text
#   Markov: order-1 chains (1,024 states) at temperatures 0.2, 0.5, 2.0, and the redundancy-controlled variants
set -euo pipefail
SRC=src

# ---- BabyLM ---------------------------------------------------------------
# data/babylm_strict_small/ holds the *.train.txt files of the BabyLM 2026 Strict-Small corpus.
python $SRC/build_babylm_bin.py --raw-dir data/babylm_strict_small --out-dir data/data_bin_babylm10m_16k \
    --train-tokenizer --vocab 16000

# BabyLM Strict (100M words) with the tokenizer of BabyLM Strict-Small
python $SRC/build_babylm_bin.py --raw-dir data/babylm_strict --out-dir data/data_bin_babylm100m_16k \
    --tokenizer data/data_bin_babylm10m_16k/tok_babylm_16k.model
# Writes train.bin, val.bin, meta.json and tok_babylm_16k.model into data/data_bin_babylm10m_16k.

# ---- Markov chains ----------------------------------------------------------
# 2M training tokens and 200k validation tokens per temperature.
for T in 0.2:t02 0.5:t05 2.0:t20; do
  python $SRC/markov_source.py --vocab-size 1024 --temperature ${T%%:*} --n-tokens 2000000 --val-tokens 200000 \
      --seed 0 --out-dir data/data_bin_mk_${T##*:}
done

# Chains with controlled information redundancy (summary token after every state), temperature 0.5.
for K in 1 32 1024; do
  python $SRC/markov_dup_source.py --base-dir data/data_bin_mk_t05 --k $K --out-dir data/data_bin_mkd_t05_k$K
done

# ---- Grammar benchmarks (optional) -----------------------------------------
# Zorro and FreqBLiMP converted to the format of the BabyLM zero-shot pipeline:
#   python $SRC/build_grammar_bench.py --zorro ZORRO/sentences/babyberta --freqblimp FREQBLIMP/data/freqblimp --out data/bench
