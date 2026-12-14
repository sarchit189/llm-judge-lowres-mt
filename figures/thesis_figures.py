"""
thesis_figures.py
=================
Scripts that produce every figure (and generated table) in the thesis
"Investigating LLM Judge Reliability across Language Resource Levels in
Machine Translation Evaluation" (Archit Sharma, TUM).

One function per figure. Each function writes a PDF (for LaTeX) and a PNG
(for previews) to OUT_DIR. Diagram figures need no data; data figures read
the result files listed in their docstring (CSV/NPY files from the
experiment notebooks).

Usage
-----
    python thesis_figures.py            # build all figures
    python thesis_figures.py 3.1 4.3    # build selected figures
    python thesis_figures.py tests      # print the tier tests (Sections 4.1.1, 4.3.2)

In Google Colab:
    from google.colab import drive; drive.mount('/content/drive')
    %env THESIS_FIG_DIR=/content/drive/MyDrive/thesis/figures
    %env THESIS_DATA_DIR=/content/drive/MyDrive/thesis/results
    !python thesis_figures.py 3.1

Requirements: matplotlib >= 3.7 (data figures will also need pandas, numpy).
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# --------------------------------------------------------------------------
# Paths and shared style
# --------------------------------------------------------------------------
OUT_DIR = Path(os.environ.get("THESIS_FIG_DIR", "figures"))
DATA_DIR = Path(os.environ.get("THESIS_DATA_DIR", "results"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "pdf.fonttype": 42,  # embed TrueType fonts (required by many PDF checkers)
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Muted palette, readable in greyscale print
C = {
    "analysis": "#E8EEF6",     # light blue fill
    "analysis_edge": "#3B5B8C",
    "interv": "#F4EDE4",       # light sand fill
    "interv_edge": "#8C5B2E",
    "data": "#FFFFFF",
    "rq": "#3B5B8C",
    "text": "#1A1A1A",
    "muted": "#6B6B6B",
}


def save(fig, name):
    """Save a figure as PDF and PNG in OUT_DIR."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT_DIR / name}.pdf/.png")


# --------------------------------------------------------------------------
# Small drawing helpers for diagrams
# --------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc="white", ec="#333333", lw=1.0, bold=False,
        size=8.5, ls="-", align="center"):
    """Rounded box with centred text. (x, y) is the lower-left corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.8",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if align == "center" else x + 1.2
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=C["text"],
            linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, ls="-", color="#333333", lw=1.0, text=None,
          text_offset=(0, 0), rad=0.0):
    """Arrow from point p to point q, with an optional label."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10,
                                 lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))
    if text:
        mx = (p[0] + q[0]) / 2 + text_offset[0]
        my = (p[1] + q[1]) / 2 + text_offset[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=7.5,
                color=color, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.5))


def top(b):    return (b[0] + b[2] / 2, b[1] + b[3])
def bottom(b): return (b[0] + b[2] / 2, b[1])
def left(b):   return (b[0], b[1] + b[3] / 2)
def right(b):  return (b[0] + b[2], b[1] + b[3] / 2)


# --------------------------------------------------------------------------
# Figure 3.1  Research design
# --------------------------------------------------------------------------
def fig_3_1_research_design():
    """Figure 3.1: overview of the two-phase research design.

    Diagram only, no data. RQ numbering follows the condensed RQs:
    RQ1 agreement vs resource level, RQ2 inter-judge agreement,
    RQ3 surface heuristics (length, fluency, related varieties),
    RQ4 translation competence vs judging, RQ5 judge fine-tuning.
    """
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 66)
    ax.axis("off")

    # phase panels
    box(ax, 1, 1, 46, 64, "", fc=C["analysis"], ec=C["analysis_edge"], lw=1.2)
    box(ax, 52, 1, 57, 64, "", fc=C["interv"], ec=C["interv_edge"], lw=1.2)
    ax.text(24, 62, "Analysis phase (observational)", ha="center",
            fontsize=11, fontweight="bold", color=C["analysis_edge"])
    ax.text(24, 59.3, "existing judge scores, nothing is changed", ha="center",
            fontsize=8, color=C["muted"], style="italic")
    ax.text(80.5, 62, "Intervention phase (experimental)", ha="center",
            fontsize=11, fontweight="bold", color=C["interv_edge"])
    ax.text(80.5, 59.3, "one model, changed in a controlled way", ha="center",
            fontsize=8, color=C["muted"], style="italic")

    # analysis phase
    h1 = box(ax, 3, 48, 20.5, 8.5,
             "WMT25 human scores\n14 language pairs\n4 resource tiers")
    h2 = box(ax, 25, 48, 20, 8.5,
             "WMT-MIST judge scores\n12 LLM judges\n(+ translations)")
    al = box(ax, 8, 38.5, 32, 6, "Align judge and human scores\n(segment and system level)",
             fc="#F7F9FC")
    arrow(ax, bottom(h1), (bottom(h1)[0], top(al)[1]))
    arrow(ax, bottom(h2), (bottom(h2)[0], top(al)[1]))

    rq_boxes = [
        ("RQ1  Agreement with humans across tiers", 30.5),
        ("RQ2  Inter-judge agreement, score distributions", 23.5),
        ("RQ3  Length, fluency and related-variety bias", 16.5),
        ("RQ4  Translation quality vs judging quality\n        (across 12 models)", 8.0),
    ]
    rqb = []
    for txt, y in rq_boxes:
        h = 6.2 if "\n" in txt else 5.2
        b = box(ax, 4, y, 40, h, txt, ec=C["rq"], align="left", size=8.5)
        rqb.append(b)
    arrow(ax, bottom(al), (bottom(al)[0], top(rqb[0])[1]))
    # vertical spine connecting the analyses
    ax.plot([2.6, 2.6], [rqb[-1][1] + rqb[-1][3] / 2, rqb[0][1] + rqb[0][3] / 2],
            color=C["rq"], lw=0.8)
    for b in rqb:
        ax.plot([2.6, b[0]], [b[1] + b[3] / 2] * 2, color=C["rq"], lw=0.8)
    ax.text(24, 3.2, "ρ = 0.881 across models: competence or common cause?",
            ha="center", fontsize=8, style="italic", color=C["analysis_edge"])

    # intervention phase
    q = box(ax, 70, 49, 35, 7.5,
            "Qwen2.5-7B-Instruct\nbase judge: ρ = −0.007 on en–bho",
            fc="white", ec=C["interv_edge"], lw=1.3, bold=False)

    # (a) translation fine-tuning
    ta = box(ax, 54, 37, 25, 7, "(a) Translation fine-tuning\nQLoRA", bold=True,
             ec=C["interv_edge"])
    da1 = box(ax, 54, 29.5, 25, 6.0,
              "Casual Bhojpuri corpus\n(no gain on formal text)",
              fc=C["data"], ls="--", size=8)
    da2 = box(ax, 54, 18.5, 25, 7,
              "Synthetic formal data\nWikipedia → GPT-4.1\nBhojpuri, Icelandic, Kazakh",
              fc=C["data"], size=8)
    ea = box(ax, 54, 6.5, 25, 9.5,
             "Better translator →\nbetter judge?\nWMT25 en–bho\n(RQ4, within one model)",
             ec=C["rq"], size=8)

    # (b) judge fine-tuning
    tb = box(ax, 82, 37, 25, 7, "(b) Judge fine-tuning\nQLoRA", bold=True,
             ec=C["interv_edge"])
    db = box(ax, 82, 24, 25, 10.5,
             "Synthetic ACES-style\njudgement data (en–bho)\ngood / average / bad\n22,353 training examples",
             fc=C["data"], size=8)
    eb = box(ax, 82, 3.5, 25, 17,
             "Trained judge vs humans\nWMT25 en–bho (RQ5)\n\nBaselines: chrF++,\nCOMET, CometKiwi, GPT-4.1\n\nRobustness, side effects\non 13 other pairs",
             ec=C["rq"], size=8)

    arrow(ax, (80, q[1]), top(ta))
    arrow(ax, (94.5, q[1]), top(tb))
    arrow(ax, bottom(ta), top(da1))
    arrow(ax, bottom(da1), top(da2), text="replaced by", text_offset=(6.5, 0))
    arrow(ax, bottom(da2), top(ea))
    arrow(ax, bottom(tb), top(db))
    arrow(ax, bottom(db), top(eb))
    # comparison between the two interventions
    arrow(ax, right(ea), (eb[0], ea[1] + ea[3] / 2), ls="--",
          color=C["interv_edge"], text="compare", text_offset=(0, 1.6))

    # link between phases
    # route: right edge of the RQ4 box -> gap between panels -> Qwen box
    y4 = rqb[-1][1] + rqb[-1][3] / 2
    ya = q[1] + 1.8
    ax.plot([rqb[-1][0] + rqb[-1][2], 49.5, 49.5], [y4, y4, ya],
            color=C["analysis_edge"], lw=1.3)
    arrow(ax, (49.5, ya), (q[0], ya), color=C["analysis_edge"], lw=1.3)
    ax.text(60.5, 54.6, "causal test:\nfix the model, change\nonly its translation\nability",
            ha="center", va="center", fontsize=7.5, style="italic",
            color=C["analysis_edge"], linespacing=1.15)

    save(fig, "fig_3_1_research_design")



# --------------------------------------------------------------------------
# Shared: language pairs, Joshi-based tiers (Table 3.1), judge order
# --------------------------------------------------------------------------
import json
import re

TIER_OF = {  # by target language, Joshi et al. (2020): 4-5 high, 2-3 mid, 1 low, 0 very low
    "en-zh": "high", "en-ja": "high", "en-ru": "high", "en-it": "high",
    "en-cs": "high", "en-sr": "high", "cs-de": "high",
    "en-uk": "mid", "en-et": "mid", "en-ar_EG": "mid", "cs-uk": "mid", "en-is": "mid",
    "en-bho": "low", "en-mas": "very low",
}
TIER_ORDER = ["high", "mid", "low", "very low"]
LP_ORDER = list(TIER_OF)  # column order of the heatmap
JUDGE_ORDER = ["GPT-4.1", "Claude-4", "CommandA", "DeepSeek-V3", "Qwen3-235B", "AyaExpanse-32B",
               "Llama-4-Maverick", "AyaExpanse-8B", "Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B",
               "CommandR7B"]  # fallback order (overall agreement with humans) if no agreement column


def short_lp(lp):
    """'en-sr_Cyrl_RS' -> 'en-sr', 'en-ar_EG' -> 'en-ar_EG', 'cs-de_DE' -> 'cs-de'."""
    lp = str(lp).replace(" (trained on)", "").strip()
    if lp.startswith("en-ar"):
        return "en-ar_EG"
    return lp.split("_")[0]


def find_col(df, *cands, required=True):
    """Return the first column whose lower-case name contains one of the candidate strings."""
    for c in cands:
        for col in df.columns:
            if c in col.lower():
                return col
    if required:
        raise KeyError(f"none of {cands} in columns {list(df.columns)}")
    return None


def parse_ci(v):
    """'[0.1, 0.2]' or '[-0.1 0.2]' -> (lo, hi)."""
    if isinstance(v, (list, tuple)):
        return float(v[0]), float(v[1])
    nums = re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", str(v))
    return float(nums[0]), float(nums[1])


# --------------------------------------------------------------------------
# Tier tests: Kruskal-Wallis + one-sided Mann-Whitney
# --------------------------------------------------------------------------
def _tier_tests(df, value_col, label):
    from scipy.stats import kruskal, mannwhitneyu
    import numpy as np
    df = df.dropna(subset=[value_col])
    groups = {t: df.loc[df.tier == t, value_col].values for t in TIER_ORDER if (df.tier == t).any()}
    print(f"\n=== {label}: {value_col} ({len(df)} judge x pair values) ===")
    for t, g in groups.items():
        print(f"  {t:<9} n={len(g):>3}  mean={np.mean(g):+.3f}  median={np.median(g):+.3f}")
    H, p = kruskal(*groups.values())
    print(f"  Kruskal-Wallis across tiers: H = {H:.2f}, p = {p:.2e}")
    hi = groups["high"]
    for name, lo in [("low", groups.get("low")), ("very low", groups.get("very low")),
                     ("low + very low", np.concatenate([groups.get("low", []), groups.get("very low", [])]))]:
        if lo is None or len(lo) == 0:
            continue
        U, p1 = mannwhitneyu(hi, lo, alternative="greater")
        _, p2 = mannwhitneyu(lo, hi, alternative="greater")
        rb = 2 * U / (len(hi) * len(lo)) - 1  # rank-biserial effect size
        print(f"  high > {name:<14} U = {U:.0f}, p = {p1:.2e}, rank-biserial = {rb:.3f}   "
              f"({name} > high: p = {p2:.3f})")


def stats_tier_tests():
    """Recompute the tier tests with the Joshi-based tiers. Needs (in THESIS_DATA_DIR):
    - judge_human_system_correlations.csv  (Phase 1; one row per judge x language pair)
    - rq3_judge_lp_fluency_reliance.csv     (notebook cell G5)
    - rq3_fluency_reliance_all_vs_clean.csv (notebook cell G7; optional)
    Missing files are skipped. Prints the numbers for Sections 4.1.1 and 4.3.2."""
    import pandas as pd
    jobs = [("judge_human_system_correlations.csv", "Phase 1 system-level agreement (4.1.1)", ["spearman", "rho", "corr"]),
            ("rq3_judge_lp_fluency_reliance.csv", "RQ3 fluency reliance (4.3.2)", ["fluency reliance"]),
            ("rq3_fluency_reliance_all_vs_clean.csv", "RQ3 fluency reliance, all vs clean (4.3.2)", ["fluency reliance"])]
    for fname, label, value_hints in jobs:
        path = DATA_DIR / fname
        if not path.exists():
            print(f"\n[skip] {path} not found")
            continue
        df = pd.read_csv(path)
        lp_col = find_col(df, "language pair", "lp", "pair")
        df["tier"] = df[lp_col].map(lambda x: TIER_OF.get(short_lp(x)))
        unknown = sorted(set(df.loc[df.tier.isna(), lp_col]))
        if unknown:
            print(f"[note] {fname}: pairs without a tier are ignored: {unknown}")
        df = df[df.tier.notna()]
        cols = [c for c in df.columns if any(h in c.lower() for h in value_hints)
                and "ci" not in c.lower() and "p_" not in c.lower() and pd.api.types.is_numeric_dtype(df[c])]
        if not cols:
            print(f"[skip] {fname}: no numeric value column matching {value_hints}; columns: {list(df.columns)}")
            continue
        for c in cols:
            _tier_tests(df, c, label)


# --------------------------------------------------------------------------
# Figure 4.3  Fluency-reliance heatmap (12 judges x 14 pairs, Joshi tiers)
# --------------------------------------------------------------------------
def fig_5_3_heatmap():
    """Figure 4.3. Reads rq3_judge_lp_fluency_reliance.csv (cell G5): one row per judge x pair with the
    fluency reliance and, if present, its 95% CI (a 'ci' column '[lo, hi]' or 'lo'/'hi' columns) and the
    judge's overall agreement with humans."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(DATA_DIR / "rq3_judge_lp_fluency_reliance.csv")
    jcol = find_col(df, "judge")
    lcol = find_col(df, "language pair", "lp")
    vcol = [c for c in df.columns if "fluency reliance" in c.lower() and "clean" not in c.lower()
            and "ci" not in c.lower() and pd.api.types.is_numeric_dtype(df[c])][0]
    df["lp"] = df[lcol].map(short_lp)
    df = df[df.lp.isin(TIER_OF)]
    # significance: CI excludes 0
    cicol = find_col(df, "ci", required=False)
    locol, hicol = find_col(df, "lo", required=False), find_col(df, "hi", required=False)
    if cicol is not None and not pd.api.types.is_numeric_dtype(df[cicol]):
        lohi = df[cicol].map(parse_ci)
        df["sig"] = [(a > 0) or (b < 0) for a, b in lohi]
    elif locol and hicol and locol != hicol:
        df["sig"] = (df[locol] > 0) | (df[hicol] < 0)
    else:
        df["sig"] = False
        print("[note] no CI column found: no significance stars drawn")
    # judge order: by overall agreement if available
    acol = find_col(df, "agreement", "overall", required=False)
    if acol is not None:
        agree = df.groupby(jcol)[acol].first().sort_values(ascending=False)
        judges = list(agree.index)
    else:
        agree = None
        judges = [j for j in JUDGE_ORDER if j in set(df[jcol])] + sorted(set(df[jcol]) - set(JUDGE_ORDER))
    lps = [lp for lp in LP_ORDER if lp in set(df.lp)]
    M = df.pivot_table(index=jcol, columns="lp", values=vcol).reindex(index=judges, columns=lps)
    S = df.pivot_table(index=jcol, columns="lp", values="sig", aggfunc="first").reindex(index=judges, columns=lps)

    fig, ax = plt.subplots(figsize=(11, 5.6))
    lim = np.nanmax(np.abs(M.values))
    im = ax.imshow(M.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}" + ("*" if S.values[i, j] == True else ""), ha="center", va="center",
                        fontsize=7, color="white" if abs(v) > 0.6 * lim else C["text"])
    ylabels = [f"{j} ({agree[j]:.2f})" if agree is not None else j for j in judges]
    ax.set_yticks(range(len(judges)), ylabels, fontsize=8)
    ax.set_xticks(range(len(lps)), lps, rotation=45, ha="right", fontsize=8)
    # tier separators and labels
    pos = 0
    for t in TIER_ORDER:
        n = sum(TIER_OF[lp] == t for lp in lps)
        if n == 0:
            continue
        ax.text(pos + n / 2 - 0.5, -0.9, t.replace(" ", "\n") if n == 1 else t, ha="center", va="bottom", fontsize=9, fontweight="bold")
        pos += n
        if pos < len(lps):
            ax.axvline(pos - 0.5, color="black", lw=1.2)
    ax.set_ylim(len(judges) - 0.5, -1.4)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("fluency reliance (partial Spearman)", fontsize=8)
    save(fig, "fig_5_3_fluency_reliance_heatmap")


# --------------------------------------------------------------------------
# Figure 4.8  Forgetting forest plot (change after judge training, per pair)
# --------------------------------------------------------------------------
def fig_5_8_forgetting():
    """Figure 4.8. Reads forgetting_results_all.csv (notebook cell R4)."""
    import numpy as np
    import pandas as pd
    fg = pd.read_csv(DATA_DIR / "forgetting_results_all.csv")
    fg["lp"] = fg["language"].map(short_lp)
    fg["tier"] = fg.lp.map(TIER_OF)
    fg["trained_on"] = fg["language"].str.contains("trained on")
    fg[["lo", "hi"]] = pd.DataFrame(fg["change_ci"].map(parse_ci).tolist(), index=fg.index)
    fg["tier_i"] = fg.tier.map({t: i for i, t in enumerate(TIER_ORDER)})
    fg = fg.sort_values(["trained_on", "tier_i", "change"], ascending=[False, True, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(fg) + 1.4))
    y = np.arange(len(fg))[::-1]
    for yi, (_, r) in zip(y, fg.iterrows()):
        col = C["analysis_edge"] if r.trained_on else "#7a7a7a"
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.6)
        ax.plot(r.change, yi, "o", color=col, ms=6)
        ax.text(max(r.hi, r.change) + 0.012, yi, f"{r.change:+.3f}", va="center", fontsize=8)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(y, [f"{r.lp}  ({r.tier})" + ("  trained on" if r.trained_on else "") for _, r in fg.iterrows()],
                  fontsize=8)
    ax.set_xlabel("change in Spearman with human scores (trained judge minus base), 95% CI", fontsize=8)
    oth = fg[~fg.trained_on]
    w, b = int((oth.hi < 0).sum()), int((oth.lo > 0).sum())
    ax.set_title(f"Other {len(oth)} pairs: {w} significantly worse, {b} better, {len(oth) - w - b} no clear change",
                 fontsize=9, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "fig_5_8_forgetting")
    # tier summary
    from scipy.stats import wilcoxon, spearmanr
    print(oth.groupby("tier").change.agg(["mean", "count"]).reindex(TIER_ORDER).dropna().round(3))
    print(f"Wilcoxon across pairs: p = {wilcoxon(oth.change).pvalue:.3f}; "
          f"rho(change, base) = {spearmanr(oth.change, oth.base)[0]:.2f} (p = {spearmanr(oth.change, oth.base)[1]:.3f})")


# --------------------------------------------------------------------------
# Registry: add new figures here as they are written
# --------------------------------------------------------------------------
FIGURES = {
    "3.1": fig_3_1_research_design,
    "4.3": fig_5_3_heatmap,
    "4.8": fig_5_8_forgetting,
    "tests": stats_tier_tests,      # prints the tier tests; draws nothing
}


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(FIGURES)
    for key in wanted:
        if key not in FIGURES:
            sys.exit(f"unknown figure {key}; available: {', '.join(FIGURES)}")
        FIGURES[key]()
