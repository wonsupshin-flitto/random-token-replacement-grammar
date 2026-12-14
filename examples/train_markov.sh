#!/usr/bin/env bash
# Markov-source runs: 271.6M model, 8,000 steps, three seeds. Run from the code_release directory (after prepare_data.sh).
set -euo pipefail
RUNS=runs; mkdir -p $RUNS

# Vocabulary 1,025 = 1,024 states plus one unused row, which is the mask token (id 1024).
# Architecture: the default of train.py (24 layers, hidden 1024, 16 heads, 4 key-value heads, feed-forward 2816).
COMMON="--vocab-size 1025 --mir-mask-id 1024 --schedule constant --lr 3e-4 --min-lr 3e-4 --warmup 300 --max-iters 8000 \
  --batch 8 --block-size 2048 --grad-checkpoint --eval-interval 250 --log-interval 200 --save-best"

# Main runs: temperatures 0.2, 0.5, 2.0 x none, replace, mask, replace_mark x three seeds.
for T in t02 t05 t20; do
  for COND in none replace mask replace_mark; do
    for SEED in 1337 1338 1339; do
      OUT=$RUNS/mk_${T}_${COND}_s${SEED}
      [[ -e $OUT ]] && { echo "exists, skip: $OUT"; continue; }
      mkdir -p $OUT
      python src/train.py $COMMON --data-dir data/data_bin_mk_${T} --out-dir $OUT --aug $COND --seed $SEED 2>&1 | tee $OUT/train.log
    done
  done
done

# Redundancy-controlled chains (temperature 0.5, summary tokens with k = 1, 32, 1024 groups).
# The vocabulary is 1,024 states + k summary tokens + 1 mask token, and the mask id is 1,024 + k.
for K in 1 32 1024; do
  for COND in none replace mask; do
    for SEED in 1337 1338 1339; do
      OUT=$RUNS/mkd_k${K}_${COND}_s${SEED}
      [[ -e $OUT ]] && { echo "exists, skip: $OUT"; continue; }
      mkdir -p $OUT
      python src/train.py --schedule constant --lr 3e-4 --min-lr 3e-4 --warmup 300 --max-iters 8000 --batch 8 --block-size 2048 \
        --grad-checkpoint --eval-interval 250 --log-interval 200 --save-best \
        --vocab-size $((1024 + K + 1)) --mir-mask-id $((1024 + K)) --data-dir data/data_bin_mkd_t05_k${K} \
        --out-dir $OUT --aug $COND --seed $SEED 2>&1 | tee $OUT/train.log
    done
  done
done
