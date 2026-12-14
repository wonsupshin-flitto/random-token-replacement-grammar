#!/usr/bin/env bash
# BabyLM runs: three model sizes x corruption conditions x three seeds. Run from the code_release directory.
# Single GPU. For several GPUs use "torchrun --nproc_per_node=N src/train.py ..." (the learning-rate settings assume batch 8 per process).
set -euo pipefail
DATA=data/data_bin_babylm10m_16k          # train.bin, val.bin, tok_babylm_16k.model (see prepare_data.sh)
TOK=$DATA/tok_babylm_16k.model
RUNS=runs
mkdir -p $RUNS

# Shared settings: vocabulary 16,000, context 2,048, batch 8, 20,700 steps, warmup 300 steps, constant learning rate
# after warmup (--min-lr equals --lr), AdamW(0.9, 0.95), weight decay 0.1, gradient clipping 1.0, corruption rate 0.15.
# Mask token id 1 never occurs in the data. Validation loss every 300 steps; checkpoints every 1,800 steps
# plus the minimum-loss checkpoint (ckpt_best.pt) and the last one (ckpt.pt).
COMMON="--data-dir $DATA --vocab-size 16000 --schedule constant --warmup 300 --max-iters 20700 --batch 8 --block-size 2048 \
  --grad-checkpoint --eval-interval 300 --log-interval 200 --keep-checkpoints --keep-every 1800 --save-best \
  --aug-p 0.15 --mir-mask-id 1"

# Architecture and peak learning rate per size (the recipe table of the paper).
arch() {
  case $1 in
    97m)  echo "--n-layer 14 --n-embd 768  --n-head 12 --n-kv-head 2 --ffn-hidden 2048 --lr 6e-4   --min-lr 6e-4" ;;
    287m) echo "--n-layer 24 --n-embd 1024 --n-head 16 --n-kv-head 4 --ffn-hidden 2816 --lr 3e-4   --min-lr 3e-4" ;;
    935m) echo "--n-layer 20 --n-embd 2048 --n-head 16 --n-kv-head 4 --ffn-hidden 5632 --lr 2.5e-4 --min-lr 2.5e-4" ;;
  esac
}

# Conditions: none, replace, mask, replace_mark (marked replacement), replace_unigram (unigram replacement),
# replace_unigram_mark. Other conditions of the paper: replace_placebo, replace_rtd, and mix with --mask-frac
# (for example --aug mix --mask-frac 0.95).
CONDITIONS="none replace mask replace_mark replace_unigram replace_unigram_mark"
SEEDS="1337 1338 1339"

for SIZE in 97m 287m 935m; do
  for COND in $CONDITIONS; do
    for SEED in $SEEDS; do
      OUT=$RUNS/b_${SIZE}_${COND}_s${SEED}
      [[ -e $OUT ]] && { echo "exists, skip: $OUT"; continue; }
      mkdir -p $OUT
      python src/train.py $COMMON $(arch $SIZE) --aug $COND --seed $SEED --out-dir $OUT 2>&1 | tee $OUT/train.log
      # Zero-shot evaluation with the BabyLM evaluation pipeline (set EVAL_REPO to its checkout).
      #   fast: all kept checkpoints; full: minimum-loss and last checkpoints
      #   EVAL_REPO=/path/to/evaluation-pipeline bash src/eval_babylm.sh $OUT $TOK fast
      #   EVAL_REPO=/path/to/evaluation-pipeline bash src/eval_babylm.sh $OUT $TOK full best last
    done
  done
done

# Cosine schedule runs (97M and 287M): decay to one tenth of the peak at step 20,700, for example
#   python src/train.py $COMMON --n-layer 14 --n-embd 768 --n-head 12 --n-kv-head 2 --ffn-hidden 2048 \
#       --lr 6e-4 --min-lr 6e-5 --schedule cosine --aug replace --seed 1337 --out-dir $RUNS/b_97m_cos_replace_s1337
# Corruption-rate runs change only --aug-p.
# BabyLM Strict runs (every size, none, replace, mask, replace_mark) change only --data-dir to
# data/data_bin_babylm100m_16k; the step count stays 20,700, about 2.2 epochs.
