# Phase 1: analysis of existing judges

Thesis Chapter 4.1-4.3 and Appendix C. Everything in this phase evaluates judges that already exist; nothing is trained here.

## 01_wmt_da_own_judges: our own judges on WMT DA (Sections 3.3.3, 4.1.2, 4.2.1, App. C.1, C.3)

Mistral-7B-Instruct and Qwen2.5-7B-Instruct score translations from the WMT DA human-evaluation data (`RicardoRei/wmt-da-human-evaluation`, WMT 2017-2022) on a 0-100 scale. We then correlate the scores with the human DA scores per language pair (first 100 rows per pair).

| Notebook | What it does | Output |
|---|---|---|
| `01_mistral_pilot_wmt22.ipynb` | First pilot with Mistral-7B on WMT 2022 (20 rows per pair). The scores were almost constant (95-100), which is why we scaled up and switched models | printed only |
| `02_mistral_wmt_da_scaled_up.ipynb` | Mistral-7B on 15 pairs, 100 rows each, plus the length-ratio check (Section 4.2.1) | Mistral rows of `results/experiment6_chrf_judge_correlation.csv` |
| `03_qwen_wmt_da.ipynb` | Qwen2.5-7B on 27 pairs, including Xhosa-Zulu and Zulu-Xhosa | `results/qwen-7b_wmt_results.csv` (Table 4.2, Table C.1); the `partial` files are intermediate saves of the same run |

`results/segment_vs_system_comparison.csv` puts the segment-level values next to the system-level ones. `results/experiment6_chrf_judge_correlation.csv` adds the chrF of the evaluated translations, used for the check in Appendix C.3.

GPU: about 1 hour on an A100 for the Qwen run.

## 02_wmt_mist_judges: the 12 WMT-MIST judges (Sections 4.1.1, 4.1.3, 4.2.2, App. C.2, C.4)

These notebooks use the judge outputs released by the WMT25 Multilingual Instruction Shared Task (`wmt-mist` repository) and the WMT25 human scores. They run on CPU.

| Notebook | What it does | Output |
|---|---|---|
| `01_score_distributions_and_tiers.ipynb` | Score distributions per judge and language pair, inter-judge spread, the Maasai deep dive and the seven all-zero African target languages (RQ2, Table 4.3, Table C.3) | `results/score_distributions_clean.csv`, `results/score_distributions_extended.csv` |
| `02_system_segment_correlations_and_competence.ipynb` | System-level judge-human correlations for all 12 judges × 14 pairs, tier tests (Kruskal-Wallis, Mann-Whitney), segment-level correlations, chrF on WMT DA, and "experiment 6": translation quality vs judging quality (ρ = 0.881, Figure 4.2, Table 4.4) | `results/judge_human_system_correlations.csv`, `results/lp_judge_*.csv`, `results/experiment6_*.csv` |
| `03_other_human_eval_data_mqm_sqm.ipynb` | Looks at the other WMT human-evaluation releases. MQM covers only zh-en, en-de and en-ru; SQM 2022 contains Sakha-Russian and Livonian-English, which were prepared but not scored (Section 3.3.3, Section 5.6). The attempted Qwen run on 14 more pairs failed at parsing and is not used | `data/sqm_human_eval.csv` |

The tier tables in the notebooks use the first tier grouping; the thesis uses the Joshi-based tiers (Section 3.2), and Appendix C.2 compares the two. The within-judge and pair-level tests in Section 4.1.1 can be recomputed directly from `results/judge_human_system_correlations.csv`.

## 03_fluency_and_variety: fluency reliance and related varieties (Section 4.3)

Fluency is the length-normalised log-probability of the translation under Qwen2.5-7B. "Fluency reliance" is the partial Spearman correlation between judge score and fluency, controlling for the human score.

| Notebook | What it does | Output |
|---|---|---|
| `01_fluency_reliance_12_judges.ipynb` | Computes fluency for all 14 pairs, fluency reliance for the 12 WMT-MIST judges (Figure 4.3 heatmap), the fluency-as-quality check (4.3.1), and the Hindi-vs-Bhojpuri and Standard-Arabic-vs-Egyptian analysis (4.3.3, Tables 4.7-4.8). GPU for the perplexities, then CPU | `results/rq3_*.csv`, `results/nll_*.npy`, `results/ntok_*.npy`, heatmap figures |
| `02_fluency_base_vs_trained_judge.ipynb` | Side study: fluency reliance of base Qwen vs the trained judge (Section 4.3.4) | `results/q1_*.csv`, `results/q2_*.csv`, `results/bho_*.csv`, `fig_fluency_reliance.*` |

`nll_uncond_<lp>.npy` and `ntok_<lp>.npy` hold the negative log-likelihood and the token count per segment, in the row order of `data/wmt25_eval/judge_eval_<lp>.csv`. `nll_cond_*` is the source-conditioned version, which only exists for four pairs.
