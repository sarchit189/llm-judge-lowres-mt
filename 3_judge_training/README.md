# Phase 3: training a Bhojpuri judge (Sections 3.3.5, 4.5, 4.6)

## 01_data_and_training

**Judge training data.** The training data is ACES-style and built from the synthetic Bhojpuri translations (`2_translation_finetuning/02_synthetic_formal_data/data/bhojpuri_synthetic_formal.json`):
- good (label 5): the GPT-4.1 translation;
- average (label 3): GPT-4.1 injects one minor error (lexical choice, number, date, tense, negation, omission, ...);
- bad (label 1): Llama-3.1-8B translations, wrong-language outputs (Hindi, Marathi), mixed Hindi-Bhojpuri, romanised output, plus mismatched sentences.

The notebooks are in `data_generation/` and run in this order (CPU Colab is enough; they only call OpenRouter):

| Notebook | What it does |
|---|---|
| `01_average_class_gpt41_error_injection.ipynb` | GPT-4.1 adds exactly one minor error of a given phenomenon to each good translation. Edits outside an edit ratio of 0.02-0.35 are rejected. Writes `average_bho_v2.jsonl` (v2 = the fixed prompt; v1 was a 200-row test). Cost about $17 |
| `02_bad_class_llama31_translations.ipynb` | Finds a weak model that works on OpenRouter (Mistral-7B was not available; Llama-3.1-8B was used, which is also one of the 12 WMT-MIST judges). It translates the same sources and labels the outputs (Hindi, Marathi, mixed, romanised, ...). Writes `bad_bho.jsonl` |
| `03_merge_filter_and_split.ipynb` | Merges good, average and bad and applies the filters: bad rows with chrF++ ≥ 50 against the good translation are dropped unless they are wrong-language, negation flips are moved to bad, wrong-language rows are capped at 1/3 of the bad class and number/date errors at 20% of the average class, and 10% length-matched mismatched-sentence rows are added. Then it splits by source sentence (500 val, 500 test sources) and checks there is no overlap. Writes everything in `data/` |

`average_bho_v2.jsonl` and `bad_bho.jsonl` are intermediate files on Google Drive; all their rows are in `data/aces_expanded_en-bho.csv`, which has columns for phenomenon, generator, chrF, split and whether the row was used in training. `data/merge_summary.json` has the counts and what was dropped.

| File | What it is |
|---|---|
| `make_judge_data_v1_programmatic.py` | First version of the judge data: average and bad translations made by rule-based corruptions (dropped words, swaps, truncation, shuffling, ...). It was replaced by the ACES-style data above; only its "mismatched sentence" rows (`generator = programmatic`) are still in the final set |
| `build_eval_set.py` | Builds `data/wmt25_eval/judge_eval_<lp>.csv` from `wmt25-genmt-humeval.jsonl`, with labels binned as <40 → 1, 40-70 → 3, ≥70 → 5 (plus ±5 variants for a sensitivity check) |
| `01_build_data_and_train_judge.ipynb` | Trains and evaluates the judge, see below |

**Training.** `01_build_data_and_train_judge.ipynb` reads `judge_data/` and:
1. checks that the answer is a single token and the prompt tokenizes cleanly;
2. **trains Qwen2.5-7B with QLoRA**, using the prompt "Rate this translation: 1 (bad), 3 (average), 5 (good)" with source and translation cut to 400 characters, and loss on the answer token only. Checkpoints are saved at 2k, 3k, 5k, 15k and 22,353 examples.
3. **scores** all 3,402 WMT25 en-bho segments with the expected score over P("1"), P("3") and P("5").

The last cell, "RUNS EVERYTHING", resumes from `state.json` after a Colab disconnect.

| Path | Content |
|---|---|
| `data/` | `val.jsonl`, `test.jsonl` and `aces_pairs_test.csv` (829 held-out pairs for preference accuracy), plus `merge_summary.json`. `aces_expanded_en-bho.csv` is the full ACES-style set (24,401 rows, with split and `used_in_training` columns). `train.jsonl` (22,353 rows) is not included; it holds the rows of the CSV with `split = train`, in the judge prompt format |
| `results/results.csv`, `results/results.jsonl` | Learning curve (Table 4.13, Figure 4.6): Spearman, Kendall, QWK, validation accuracy per checkpoint |
| `results/scores_<n>.npy` | Judge score per segment for the base model and each checkpoint, in the row order of `data/wmt25_eval/judge_eval_en-bho_IN.csv` |
| `results/extras_22353.json` | Score distribution and per-phenomenon accuracy of the final checkpoint |

GPU: an A100; training on 22,353 examples takes a few hours.

## 02_baselines (Section 4.5.2, Table 4.14)

`01_comet_cometkiwi_chrf_gpt41.ipynb` scores the same 3,402 segments with:
- chrF++ (sacreBLEU, `word_order=2`, against the WMT25 reference);
- COMET-22 (reference-based);
- CometKiwi-22, at full length and at 400 characters;
- GPT-4.1 zero-shot with the GEMBA-DA prompt, through OpenRouter.

COMET runs in a separate virtual environment because its dependencies clash with the training stack. Bootstrap confidence intervals and paired tests are in `results/baselines_table.csv` and `results/baselines_paired_tests.csv`. The GPT-4.1 raw outputs are in `results/gpt41_*.jsonl`.

## 03_robustness (Section 4.6)

| Notebook | Thesis | What it does |
|---|---|---|
| `01_bhojpuri_only_and_paired_tests.ipynb` | 4.5, 4.6 | Paired bootstrap tests between checkpoints, and the analysis restricted to outputs that are not Hindi (`results/analysis_bhojpuri_only.csv`). Shows which systems produce the Hindi outputs |
| `02_style_shortcut_and_first_forgetting_check.ipynb` | 4.6.2, 4.6.3 | Generator-shortcut test (percentile shift of GPT-4.1 and Llama-4-Maverick translations, preference for GPT-like or Llama-like text) and the first forgetting check on three pairs |
| `03_system_level_ci_and_all_13_pairs.ipynb` | 4.6.1, 4.6.3, 4.6.4 | System-level agreement with bootstrap intervals, leave-one-system-out and system ranks; the forgetting check on all 13 other pairs (Table 4.16, Figure 4.8); the longer-input (1,000 characters) rescoring |

Results: `results/forgetting/` (`scores_base_<lp>.npy`, `scores_n22353_<lp>.npy`, the summary CSVs and figures), `results/system_level/` and `results/longer_input/`.

## adapters/

The trained judge adapters `adapter_{2000,3000,5000,15000,22353}` share the same `adapter_config.json`, which is included. The weights (40 MB each) are on Google Drive under `judge_runs/judge_only_v1/`. The final judge is `adapter_22353`.
