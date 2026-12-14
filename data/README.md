# WMT25 evaluation data

`wmt25_eval/judge_eval_<lp>.csv` contains one file per language pair, built from the WMT25 General MT human evaluation (`wmt25-genmt-humeval.jsonl`) with `3_judge_training/01_data_and_training/build_eval_set.py`. Each row is one (source, translation, human score) triple: the system translation of one segment, with the human ESA score averaged over annotators.

Every judge notebook reads these files and stores its scores in the same row order, so a `scores_*.npy` file can be lined up with its CSV directly. The English-Bhojpuri file has 3,402 rows: 189 segments translated by 18 systems.
