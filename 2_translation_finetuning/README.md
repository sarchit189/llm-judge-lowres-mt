# Phase 2: translation fine-tuning (Section 4.4)

We fine-tune Qwen2.5-7B-Instruct with QLoRA (4-bit NF4, double quantisation, LoRA r = 16, α = 32, dropout 0.05 on q/k/v/o, learning rate 2e-4, 3 epochs, effective batch size 8, seed 42) to translate English into Bhojpuri, Kazakh and Icelandic. We then test whether a better translator is also a better judge. Translation quality is chrF on the first 200 FLORES+ sentences, computed per sentence with sacreBLEU.

## 01_casual_corpus: casual English-Bhojpuri data (Section 4.4.1)

The data is `nilayshenai/English-Bhojpuri_Translation_Dataset`, which is identical to the JNU-BHLTR eng-bho training data. After filtering, 27,693 of the 28,999 pairs remain.

| File | What it does |
|---|---|
| `01_first_attempt_mistral_lora.ipynb` | Very first attempt: Mistral-7B with plain LoRA in fp16, including the dataset search (NLLB loading fails, only nilayshenai works). Not used in the thesis, kept for the record |
| `lrz/train_bho_curve.py` | The same idea as an LRZ batch script (Mistral, FLORES+) |
| `02_casual_curve_qwen_flores.ipynb` | Qwen curve on casual data, evaluated on FLORES+. Base 23.67; 5,000 pairs gives 22.06 |
| `03_casual_in_domain_vs_flores.ipynb` | In-domain test vs FLORES+ (Table 4.9: in-domain 16.3 → 27.1, FLORES+ flat around 23). The `wmt_mist` column (GPT-4.1 outputs as pseudo-references) turned out to be a flawed setup and is not used. The end of the notebook shows that the JNU corpus is the same data |

## 02_synthetic_formal_data: synthetic formal-domain data (Section 4.4.2)

GPT-4.1 (through OpenRouter) translates English Wikipedia sentences of 8-60 words into the target language. The results are Table 4.10 and Figure 4.5.

| File | What it does |
|---|---|
| `00a_generate_bhojpuri_data.ipynb` | The actual generation run for `data/bhojpuri_synthetic_formal.json`, done on a free CPU Colab because it only makes API calls. The first 7,500 sentences ran in one session; after a runtime reset, cell 1 regenerates the same source sentences and continues to 15,000. Result: 14,761 pairs after filtering |
| `00b_generate_kazakh_data.ipynb` | Same for Kazakh (6,000 pairs, Cyrillic-script filter), plus a check for truncated outputs. Writes `data/kazakh_synthetic_formal.json` |
| `00c_generate_icelandic_data.ipynb` | Same for Icelandic (6,000 pairs; the filter requires Icelandic letters so plain English is rejected). Writes `data/icelandic_synthetic_formal.json` |
| `01_generate_data_and_bhojpuri_curve.ipynb` | Bhojpuri curve on Colab (1k, 5k, 6.9k pairs). Its first cells hold an earlier copy of the generation code, marked `#skip`, because generation moved to `00a` |
| `02_kazakh_curve.ipynb` | Kazakh curve on `data/kazakh_synthetic_formal.json`: base 26.64, then 29.19 / 32.29 / 35.42 at 1k / 3k / 5.5k pairs (`results/kazakh_curve_results.json`) |
| `03_icelandic_curve.ipynb` | Icelandic curve on `data/icelandic_synthetic_formal.json`: base 26.76, then 29.11 / 31.03 / 32.83 at 1k / 3k / 5.5k pairs. The results JSON it writes is not on Drive any more, so the numbers are in the notebook output |
| `lrz/Training_15K.ipynb`, `lrz/train.py` | The Bhojpuri runs on LRZ with 10,000 pairs (30.79) and all 14,261 pairs (31.65). `train.py` is the script the notebook writes and calls; the notebook also contains the environment setup with `uv` |
| `lrz/logs/` | Slurm logs. `bho_all_5762857.log` is the full-data run; `bho_test_5762633.log` is a 100-pair test that hit the time limit |

`results/*.json` are the curve results as saved by the notebooks. Sources are English Wikipedia sentences of 8-60 words, translated by GPT-4.1 through OpenRouter at temperature 0.2. Each generation notebook saves every 100 sentences and skips sentences already done, so it can resume after a disconnect.

## 03_translator_as_judge: does the better translator judge better? (Section 4.4.3)

The translation adapters are used as judges on the 3,402 WMT25 English-Bhojpuri segments.

| Notebook | What it does |
|---|---|
| `01_first_system_level_eval.ipynb` | First attempt at system level on WMT-MIST, including working out the system-name mapping between submissions and human evaluation |
| `02_adapter_system_level_eval.ipynb` | System-level evaluation with the 6,915-pair adapter (`results/bhojpuri_judge_eval_results_v2.json`) |
| `02b_adapter_system_level_rerun.ipynb` | Rerun of the same evaluation (no saved outputs). The rerun gave a very different ρ on the same 7 systems, which is why we moved to segment level |
| `03_adapter_segment_level_0-100_prompt.ipynb` | Segment level with the earlier 0-100 prompt. It contains the search for segment-level human scores, which led to `wmt25-general-mt` |
| `04_adapters_with_judge_prompt.ipynb` | The final comparison, Table 4.11: base model and the 1k, 5k and 6.9k adapters with the same 1/3/5 expected-score prompt as the trained judge, at 400 and 1,000 characters. Output: `results/mt_adapters/` |
| `05_icelandic_setup_unfinished.ipynb` | First set-up for the same test in Icelandic; it stopped because the Icelandic adapters were not on Drive at that point |
| `06_icelandic_adapter_system_level.ipynb` | Icelandic 3k adapter as a judge at system level (8 matched WMT-MIST systems, 0-100 prompt). Scores are almost constant (about 85 for every system) and ρ = -0.22, not significant. The printout and the JSON call it the 5,500-pair adapter, but the code loads `qwen-icelandic-synthetic-3000-adapters`. Output: `results/icelandic_judge_eval_results.json` |
| `07_icelandic_adapter_segment_level.ipynb` | Icelandic 3k adapter as a judge on the 3,636 WMT25 en-is segments: base ρ = 0.053, adapter ρ = 0.066. Output: `results/icelandic_segment_judge.json` |
| `08_find_human_eval_kazakh_icelandic.ipynb` | Checks which human evaluation exists for Kazakh and Icelandic. WMT-MIST and WMT25 have en-is but no en-kk; WMT DA only has kk-en (the wrong direction). This is why there is no Kazakh judge evaluation |

## 04_other_languages: side effects on other languages (Section 4.4.4)

`00_check_languages_in_wmt25_humeval.ipynb` checks which candidate languages have human scores in the WMT25 human evaluation, to choose the languages for this check.

`01_translation_into_other_languages.ipynb` translates the first 200 FLORES+ sentences into nine other languages with the base model and each adapter (Table 4.12). It also runs the Bhojpuri adapter as a judge with the 0-100 prompt on 1,500 segments for en-zh, en-is and cs-de. Results are in `results/forgetting_bhojpuri*.json`; `_COMPLETE` is the final version.

`02_kazakh_icelandic_adapters_other_languages.ipynb` runs the same check for the Kazakh 5.5k and Icelandic 3k adapters on the same nine languages plus Bhojpuri. The last cell prints the comparison table of all three adapters. Output: `results/forgetting_kk_is_lite.json`.

## adapters/

| Folder | Weights included |
|---|---|
| `qwen-bho-synthetic-{1000,5000,6915}-adapters` | yes (20 MB each) |
| `qwen-kazakh-synthetic-{1000,3000,5500}-adapters` | yes (40 MB each) |
| `qwen-icelandic-synthetic-{1000,3000}-adapters` | yes (40 MB each). The 5.5k Icelandic adapter was not saved |

Load an adapter with `PeftModel.from_pretrained(base_model, "adapters/<folder>")` on top of `Qwen/Qwen2.5-7B-Instruct`.
