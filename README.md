# LLM judges for low-resource machine translation

Code, data and results for my master's thesis at TUM (M.Sc. Data Engineering and Analytics):

**Investigating LLM Judge Reliability across Language Resource Levels in Machine Translation Evaluation**
Archit Sharma, supervised by Katharina Hämmerl, examiner Prof. Alexander Fraser, December 2026.

The thesis asks whether LLM judges become less reliable when the target language is low-resource, why, and whether a small open judge (Qwen2.5-7B-Instruct) can be improved by fine-tuning for English-Bhojpuri.

Most of the work was done in Google Colab notebooks (A100), with some training runs on the LRZ AI cluster. The notebooks are kept as they were run, including their outputs and the cells where I was debugging, so the numbers in the thesis can be traced back to an actual run.

## Repository layout

| Folder | Thesis part | What is in it |
|---|---|---|
| `1_analysis/` | Ch. 4.1-4.3, App. C.1-C.4 | Reliability of the 12 WMT-MIST judges, our own judges on WMT DA, score distributions, translation competence vs judging (ρ = 0.881), fluency reliance and related varieties |
| `2_translation_finetuning/` | Ch. 4.4 | Translation fine-tuning of Qwen2.5-7B (casual and synthetic formal data), the translation adapters used as judges, side effects on other languages |
| `3_judge_training/` | Ch. 4.5-4.6 | Synthetic ACES-style judge data, judge training, baselines (chrF++, COMET-22, CometKiwi, GPT-4.1), robustness checks |
| `data/wmt25_eval/` | Section 3.3.1 | WMT25 human-evaluation segments per language pair, as used by all judge notebooks |
| `figures/` | all chapters | Scripts that produce the thesis figures, plus the figure files |

Each phase folder has its own README with a table: which notebook produces which result, what it reads, what it writes, and what hardware it needs.

## Setup

```bash
pip install -r requirements.txt
```

The notebooks install their own packages in the first cell (Colab), so the requirements file is mainly for running locally. Training and inference need a GPU; QLoRA runs fit on a single A100 40 GB. The analysis notebooks that only read saved scores run on CPU.

### Tokens

No keys are stored in this repository. Where a notebook needs one, it contains a placeholder:

- `YOUR_HF_TOKEN`: a Hugging Face **read** token (not fine-grained). It is needed for the gated FLORES+ dataset (`openlanguagedata/flores_plus`) and for downloading Qwen.
- `YOUR_OPENROUTER_KEY`: OpenRouter, used for GPT-4.1 (synthetic data, GEMBA-DA baseline) and Llama-3.1-8B (bad-class translations).

Replace the placeholder, or better, set it as an environment variable or a Colab secret.

### Paths

The notebooks were written for Colab with Google Drive mounted, so they use paths like `/content/drive/MyDrive/...`. If you run them from this repository, point the path variables at the top of each notebook to the folders here:

| Path in the notebooks | Folder in this repository |
|---|---|
| `MyDrive/judge_eval/judge_eval_<lp>.csv` | `data/wmt25_eval/` |
| `MyDrive/judge_data/` | `3_judge_training/01_data_and_training/data/` |
| `MyDrive/judge_runs/judge_only_v1/` | `3_judge_training/01_data_and_training/results/` (scores, results), `.../03_robustness/results/` (forgetting, system_level, longer_input), `.../02_baselines/results/` (baselines), `1_analysis/03_fluency_and_variety/results/` (perplexity) |
| `MyDrive/judge_runs/judge_only_v1/mt_adapters/` | `2_translation_finetuning/03_translator_as_judge/results/mt_adapters/` |
| `MyDrive/bhojpuri_synthetic_formal.json` (and kazakh, icelandic) | `2_translation_finetuning/02_synthetic_formal_data/data/` |
| `MyDrive/qwen-bho-synthetic-*-adapters/` | `2_translation_finetuning/adapters/` |
| `MyDrive/judge_runs/judge_only_v1/adapter_*` | `3_judge_training/adapters/` |

External data is cloned or downloaded inside the notebooks:
- [wmt-mist](https://github.com/wmt-conference/wmt-mist): judge outputs and system-level human scores. It needs `git-lfs` for `mist_25.json`.
- [wmt25-general-mt](https://github.com/wmt-conference/wmt25-general-mt): segment-level human scores (`wmt25-genmt-humeval.jsonl`).
- `RicardoRei/wmt-da-human-evaluation` (Hugging Face): WMT DA 2017-2022.
- `openlanguagedata/flores_plus` (Hugging Face, gated).
- `nilayshenai/English-Bhojpuri_Translation_Dataset` (Hugging Face): the same data as the JNU-BHLTR eng-bho corpus.

## Files that are not in the repository

Two files from the runs are not included:

| File | Size | Where it is |
|---|---|---|
| `judge_data/train.jsonl` | 27 MB | Google Drive `judge_data/`. It holds the `split = train` rows of `aces_expanded_en-bho.csv` in prompt format |
| `optimizer.pt` of the judge run | 81 MB | not needed for evaluation |

All judge adapters and translation adapters are included (`3_judge_training/adapters/`, `2_translation_finetuning/adapters/`).

## Reproducing the thesis numbers

- **Tables and numbers from saved results** (Chapter 4.1-4.3, Appendix C): run the analysis notebooks on CPU. They read the CSV and `.npy` files in the `results/` folders.
- **Judge scores**: the `scores_*.npy` files contain the expected score of each judge for every segment of `data/wmt25_eval/judge_eval_en-bho_IN.csv`, in row order. All correlations, bootstrap intervals and paired tests are computed from these.
- **Training**: re-running training needs a GPU and the tokens above. All runs used seed 42. Each configuration was trained once (see Section 5.4 of the thesis).

## Notes

- Translation quality in Section 4.4 is plain chrF (sacreBLEU defaults, `sentence_chrf`), even where an old print statement in a notebook says "chrF++". chrF++ (`word_order=2`) is used only as the reference-based judge baseline.
- Some notebooks contain earlier attempts that did not work, for example the `wmt-mist` pseudo-reference evaluation in `2_translation_finetuning/01_casual_corpus/03_casual_in_domain_vs_flores.ipynb`. They are kept on purpose; the thesis explains which results were used.
