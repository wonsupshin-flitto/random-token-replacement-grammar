# Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words

Code for training the models, running the evaluations and reproducing every table and figure of the paper.

## Layout

```
src/                 model, training with all input-corruption conditions, data and evaluation tools
examples/            example commands for data preparation and training
analysis/babylm/     BabyLM analyses (frequency interaction, robustness, scoring, benchmarks, random fraction)
analysis/markov/     Markov-source analyses (context term, within-state correlation, Bayes-optimal predictor)
analysis/probes/     observed-token KL and backoff-weight fit on BabyLM text
analysis/diffusion/  check on released diffusion language models
aggregates/          small per-seed results used to draw the figures and the appendix score table
figures/             scripts that regenerate Figures 1 to 3 and the appendix score table
```

## Requirements

- Python 3.10, PyTorch 2.7, `numpy`, `sentencepiece`, `matplotlib` (see `requirements.txt`)
- BabyLM evaluation pipeline, commit `6f825c2` of the official repository, with transformers 4.51

## Conditions

All conditions corrupt each input position with probability `p` (0.15 by default) and keep the original tokens as targets.

| Paper name | `--aug` |
|---|---|
| NONE | `none` |
| REPLACE (uniform random tokens) | `replace` |
| MASK | `mask` |
| REPLACE+MARK (corruption marker) | `replace_mark` |
| REPLACE-UNI (unigram tokens) | `replace_unigram` |
| REPLACE-UNI+MARK | `replace_unigram_mark` |
| placebo marker | `replace_placebo` |
| replaced-token detection loss | `replace_rtd` |
| mixed corruption with random fraction `s` | `mix` with `--mask-frac 1-s` |

For a given seed, all conditions start from the same initial weights and see the same batches.

## Reproducing the paper

1. **Data.** `examples/prepare_data.sh` builds the 16k tokenizer and the token bins for BabyLM Strict-Small and BabyLM Strict, and the Markov chains.
2. **Training.** `examples/train_babylm.sh` and `examples/train_markov.sh` list the commands for every size, condition and seed. Hyperparameters follow Table 4 of the paper.
3. **Evaluation.** `src/eval_babylm.sh` converts a checkpoint to the Hugging Face format and runs the BabyLM pipeline. `src/run_bench.sh` scores Zorro and FreqBLiMP.
4. **Analysis.** Each script in `analysis/` states in its header which table or figure it produces and what it reads. The scripts expect run directories named `b_babylm10m_16k_{size}{condition}_s{seed}`, where `{size}` is empty for 287M, and the evaluation outputs under `<run>/babylm/results/`.
5. **Figures.** `python figures/make_figures.py`, `python figures/fig_trajectory.py` and `python figures/make_tables.py` redraw Figures 1 to 3 and the appendix score table from `aggregates/` without a GPU.

One Markov run (REPLACE at temperature 2.0, seed 1339) is excluded from the minimum-loss analyses because its rerun did not reproduce the original minimum-loss checkpoint.

## License

MIT
