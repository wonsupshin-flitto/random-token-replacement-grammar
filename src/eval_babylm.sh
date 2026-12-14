#!/usr/bin/env bash
# Convert the kept checkpoints of one run to HuggingFace format and score them with the official
# BabyLM 2026 evaluation pipeline (strict track).
#
#   MODE=fast : fast zero-shot on all ckpt_iter*.pt (BLiMP, supplement, entity tracking, EWoK if present)
#   MODE=full : full zero-shot on the given iterations (BLiMP, supplement, EWoK, entity tracking, COMPS)
#   MODE=ft   : (Super)GLUE fine-tuning on 7 tasks (defaults of the official eval_finetuning.sh)
#
# Usage:
#   EVAL_REPO=/path/to/evaluation-pipeline PY=/path/to/venv/bin/python \
#   bash eval_babylm.sh RUN_DIR TOKENIZER.model MODE [ITER ...]
#   ITER: a number (ckpt_iterN.pt), best (ckpt_best.pt, lowest validation loss) or last (ckpt.pt, last evaluation)
# Results: RUN_DIR/babylm/{hf_iterN, results/...}. In fast mode hf_iterN is deleted after scoring (disk space).
set -euo pipefail
RUN_DIR=$(cd "$1" && pwd); TOK=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); MODE=$3; shift 3
: "${EVAL_REPO:?set EVAL_REPO to the path of the BabyLM evaluation repo (strict track)}"; PY=${PY:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$RUN_DIR/babylm; mkdir -p "$OUT/results"

if [[ $# -gt 0 ]]; then ITERS=("$@")
else ITERS=($(ls "$RUN_DIR"/ckpt_iter*.pt | sed -E 's/.*ckpt_iter([0-9]+)\.pt/\1/' | sort -n)); fi

zs() {  # $1=hf dir, $2=task, $3=data subdir
  [[ -d "$EVAL_REPO/evaluation_data/$3" ]] || { echo "skip $3 (not found)"; return; }
  (cd "$EVAL_REPO" && "$PY" -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name "$1" \
     --backend causal --task "$2" --data_path "evaluation_data/$3" --save_predictions \
     --output_dir "$OUT/results")
}

for it in "${ITERS[@]}"; do
  HF=$OUT/hf_iter$it
  case $it in best) CK=$RUN_DIR/ckpt_best.pt ;; last) CK=$RUN_DIR/ckpt.pt ;; *) CK=$RUN_DIR/ckpt_iter$it.pt ;; esac
  [[ -f "$HF/config.json" ]] || "$PY" "$HERE/export_hf.py" --ckpt "$CK" --tokenizer "$TOK" --out "$HF" ${EXPORT_ARGS:-}
  case $MODE in
    fast)
      zs "$HF" blimp fast_eval/blimp_fast
      zs "$HF" blimp fast_eval/supplement_fast
      zs "$HF" ewok fast_eval/ewok_fast
      zs "$HF" entity_tracking fast_eval/entity_tracking_fast
      rm -rf "$HF" ;;
    full)
      zs "$HF" blimp full_eval/blimp_filtered
      zs "$HF" blimp full_eval/supplement_filtered
      zs "$HF" ewok full_eval/ewok_filtered
      zs "$HF" entity_tracking full_eval/entity_tracking
      zs "$HF" comps full_eval/comps ;;
    ft)
      # Per-task settings of the official scripts/eval_finetuning.sh, except --save (saving a model per task),
      # and the results folder is separate per run (the official script writes to a fixed results/ and runs would overwrite each other)
      LR=${LR:-3e-5}; SEED=${SEED:-42}
      while read -r task nl bsz ep metric_valid metrics; do
        G=evaluation_data/full_eval/glue_filtered
        (cd "$EVAL_REPO" && "$PY" -m evaluation_pipeline.finetune.run --model_name_or_path "$HF" \
           --train_data "$G/$task.train.jsonl" --valid_data "$G/$task.valid.jsonl" --predict_data "$G/$task.valid.jsonl" \
           --task "$task" --num_labels "$nl" --batch_size "$bsz" --learning_rate "$LR" --num_epochs "$ep" \
           --sequence_length 512 --results_dir "$OUT/results" --metrics ${metrics//,/ } \
           --metric_for_valid "$metric_valid" --seed "$SEED" --padding_side left --take_final < /dev/null)
      done <<'EOF'
boolq 2 16 10 accuracy accuracy,f1,mcc
multirc 2 16 10 accuracy accuracy,f1,mcc
rte 2 32 10 accuracy accuracy,f1,mcc
wsc 2 32 30 accuracy accuracy,f1,mcc
mrpc 2 32 10 f1 accuracy,f1,mcc
qqp 2 32 10 f1 accuracy,f1,mcc
mnli 3 32 10 accuracy accuracy
EOF
      ;;
    *) echo "MODE=fast|full|ft"; exit 1 ;;
  esac
done
