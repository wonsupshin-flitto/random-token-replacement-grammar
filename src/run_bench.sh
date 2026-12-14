# Score the best and last HF exports of one run (left by "eval_babylm.sh ... full" as hf_iterbest, hf_iterlast)
# on Zorro and FreqBLiMP head/tail.
# Usage: EVAL_REPO=/path/to/evaluation-pipeline BENCH=/path/to/bench bash run_bench.sh RUN_DIR
#   BENCH holds the folders zorro, freqblimp_head, freqblimp_tail built by build_grammar_bench.py.
#   Results: RUN_DIR/babylm/results/hf_iter{best,last}/main/zero_shot/causal/blimp/{zorro,freqblimp_head,freqblimp_tail}/
set -euo pipefail
: "${EVAL_REPO:?set EVAL_REPO}"; : "${BENCH:?set BENCH}"; EPY=${EPY:-python}; ER=$EVAL_REPO; RUN=$(cd "$1" && pwd)
for it in best last; do
  HF=$RUN/babylm/hf_iter$it; [[ -f $HF/config.json ]] || { echo "missing: $HF"; exit 1; }
  for d in zorro freqblimp_head freqblimp_tail; do
    [[ -f $RUN/babylm/results/hf_iter$it/main/zero_shot/causal/blimp/$d/predictions.json ]] && continue
    (cd "$ER" && "$EPY" -m evaluation_pipeline.sentence_zero_shot.run --model_path_or_name "$HF" --backend causal \
       --task blimp --data_path "$BENCH/$d" --save_predictions --output_dir "$RUN/babylm/results")
  done
done
