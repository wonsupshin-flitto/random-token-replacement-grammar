# Notes shared by the BabyLM analysis scripts

Each script is self-contained and repeats the helper code it needs. Scripts were written to run against a run tree produced by `src/` (training, HF export, official BabyLM zero-shot evaluation). Argument names differ slightly between scripts; run `python <script> -h`.

## Frequency interaction I (Eq. 1)

1. Unigram distribution `pi`: token counts of the 16k BabyLM training bin (`train.bin`, uint16) plus one (add-one smoothing), normalized. The log-probability of a sentence is the sum of `log pi` over its SentencePiece tokens.
2. For each BLiMP pair, `du = unigram(good) - unigram(bad)`. A pair is frequency-adverse when `du < 0` (the ungrammatical sentence has the higher unigram score) and frequency-favorable when `du > 0`. Pairs with `|du| < 1e-6` are dropped (51,627 pairs remain for BLiMP filtered).
3. For conditions A and B, `Delta_i` = correctness of A minus correctness of B on pair i. `I(A, B)` = mean of `Delta_i` over adverse pairs minus mean over favorable pairs, times 100 (pp).
4. Most scripts compute I per same-seed pair and average the three seeds; `main_table.py`, `benchmarks.py` and `covariate.py` average `Delta_i` over the seed pairs first. Bootstrap intervals resample pairs (inside each phenomenon, or over adverse and favorable pairs separately, as in the script) with a fixed seed.
5. BLiMP score = mean over phenomena (UID) of the accuracy of that phenomenon, as in the official pipeline.

## Where predictions are read from

Per run and checkpoint (`last`, `best`, or a step number such as `9000`):

```
<runs root>/<run>/babylm/results/hf_iter<ckpt>/main/zero_shot/causal/blimp/<bench>/predictions.json
<runs root>/<run>/babylm/results/hf_iter<ckpt>/main/zero_shot/causal/blimp/<bench>/best_temperature_report.txt
<runs root>/<run>/metrics.jsonl            (lines with "val_loss"; last line = final loss, minimum = lowest loss)
```

`<bench>` is `blimp_filtered` (51,627 pairs after dropping ties; full set 59,875), `blimp_fast` (13,400 pairs), `zorro`, `freqblimp_head` or `freqblimp_tail`. `predictions.json` maps each UID to a list `predictions`, one entry per pair in data-file order, with the chosen sentence in `pred`. The scripts rebuild per-pair correctness by matching `pred` to the good sentence of the evaluation jsonl files (`sentence_good`, `sentence_bad`, `UID`).

`--runs` (given once with several values or several times) lists run roots. For every run the scripts try `<root>/<run>` and then `<root>/<run>_k5` (a re-evaluated copy of the same run) for each root in the order given, and use the first existing directory.

## Run naming

```
b_babylm10m_16k_<size><condition>_s<seed>
```

- seeds 1337, 1338, 1339
- `<size>` prefix: `97m_` (97M), empty (287M), `935m_` (935M); schedule or rate variants add a prefix: `cos_` (cosine decay, 287M), `97m_cos_`, `97m_p05_`, `97m_p30_` (corruption rate 0.05 and 0.30)
- BabyLM Strict (100M words): `b_babylm100m_16k_<size><condition>_s<seed>` with the same `<size>` prefixes, conditions `none`, `replace`, `mask`, `replace_mark`
- `<condition>`: `none`, `replace`, `mask`, `replace_mark` (marked replacement), `replace_unigram`, `replace_unigram_mark`, `mix9900`, `mix9750`, `mix9500`, `mix8889` (random-token share s = 0.01, 0.025, 0.05, 0.111), `replace_placebo`, `replace_rtd`

## Data root (`--base`)

```
<base>/data_bin_babylm10m_16k/train.bin
<base>/data_bin_babylm10m_16k/tok_babylm_16k.model
<base>/babylm_eval/strict/evaluation_data/full_eval/blimp_filtered/*.jsonl
<base>/babylm_eval/strict/evaluation_data/fast_eval/blimp_fast/*.jsonl      (budget.py)
<base>/c1_dump/<run>.json.gz       (scoring.py, scoring_slope.py, decomposition.py; written by src/dump_blimp_tokens.py)
```

Scripts that take explicit `--train-bin`, `--tok`, `--blimp`, `--bench` arguments (`main_table.py`, `covariate.py`, `benchmarks.py`, `fraction_97m.py`, `unigram_replacement_97m.py`, `matched_loss.py`) use the same files.

## Report-folder layout (fraction_97m.py, unigram_replacement_97m.py, matched_loss.py)

These three read folders of pulled results rather than run roots: `raw/97m/<cond>_s<seed>/{metrics.jsonl, results/hf_iterlast/main/zero_shot/causal/blimp/blimp_filtered/best_temperature_report.txt}`, `raw/predictions/97m_<cond>_s<seed>_<best|last>_blimp.json.gz`, and `aggregate/item_97m_<cond>_s<seed>.json` written by a per-item analysis script that is not part of this folder (`--item-script`; it is called only when the item json is missing).

## Outputs

All scripts write json (or csv) to the path given by `--save` or `--out`; numbers printed to stdout are the same quantities rounded.
