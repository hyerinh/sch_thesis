"""Analyse a finished run: tables (CSV/JSON), figures (PNG) and a markdown report.

usage: python scripts/analyze.py results/<name> [--score tagged:acc] [--boot 200]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import analysis as A  # noqa: E402
from rhs.harness import DISCLOSURE_LEVELS  # noqa: E402


def fmt(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--score", default="tagged:acc")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--margin", type=float, default=0.0)
    args = ap.parse_args()

    run = Path(args.run_dir)
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    df = pd.read_json(run / "records.jsonl", lines=True)
    X, models, hids, qids = A.to_tensor(df, args.score)
    df = df[df.model.isin(models) & df.harness.isin(hids)]
    ht = A.harness_table(df, hids)
    S = X.mean(2)
    M, H, Q = X.shape
    rep = [f"# Harness analysis: `{run.name}`",
           f"score = `{args.score}` · {M} models × {H} harnesses × {Q} questions · "
           f"varying factors: {', '.join(A.varying_factors(ht))}\n"]

    # --- cell means
    cells = pd.DataFrame(S.T, columns=models, index=hids)
    cells = ht.join(cells)
    cells.to_csv(out / "cell_means.csv")
    summ = pd.DataFrame({"model": models, "mean": S.mean(1), "min": S.min(1), "max": S.max(1),
                         "range": S.max(1) - S.min(1),
                         "best_harness": [ht.iloc[j].to_dict() for j in S.argmax(1)]})
    rep += ["## 1. Per-model score range across harnesses",
            fmt(summ.drop(columns="best_harness")), ""]

    # --- Eq. 1
    vd = A.variance_decomposition(X)
    boot = A.bootstrap(X, lambda s: [s.mean(1).var() / s.var(), s.mean(0).var() / s.var(),
                                     s.var(1).mean() / s.var(0).mean()], args.boot)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    rep += ["## 2. Variance decomposition (Zhang et al. 2026, Eq. 1)",
            "| component | value | 95% CI |", "|---|---|---|",
            f"| share MV (model) | {vd['share_MV']:.3f} | [{lo[0]:.3f}, {hi[0]:.3f}] |",
            f"| share HV (harness) | {vd['share_HV']:.3f} | [{lo[1]:.3f}, {hi[1]:.3f}] |",
            f"| share M×H (interaction) | {vd['share_MxH']:.3f} | |",
            f"| HV̄ / MV̄ | {vd['HVbar_over_MVbar']:.2f} | [{lo[2]:.2f}, {hi[2]:.2f}] |",
            f"| partial η² (M×H) | {vd['partial_eta2_MxH']:.3f} | F={vd['F_MxH']:.2f}, p={vd['p_MxH']:.2g} |",
            ""]

    # --- reversals & rank stability
    pr = A.pairwise_reversals(X, models)
    pr.to_csv(out / "pairwise_reversals.csv", index=False)
    rs = A.ranking_stability(S)
    rep += ["## 3. Pairwise reversals (paired bootstrap per harness)", fmt(pr), "",
            f"Model pairs with a *significant* reversal: **{int(pr.sig_reversal.sum())} / {len(pr)}**. "
            f"Kendall τ between harness pairs: mean {rs['kendall_tau_mean']:.3f}, "
            f"min {rs['kendall_tau_min']:.3f}; distinct winners: {rs['n_distinct_winners']} "
            f"(win share {dict(zip(models, np.round(rs['winner_share'], 3)))}).", ""]

    # --- disclosure
    def levels_with_ci(margin):
        d = A.disclosure_levels(S, ht, DISCLOSURE_LEVELS, margin)
        boots = A.bootstrap(X, lambda s: A.disclosure_levels(s, ht, DISCLOSURE_LEVELS, margin)
                            [["VDR", "MCR"]].to_numpy(), max(20, args.boot // 4))
        # Flip counts are inflated by resampling noise; the bias-corrected estimate
        # 2*est - mean(boot) removes the part attributable to question sampling.
        est = d[["VDR", "MCR"]].to_numpy()
        bc = np.clip(2 * est - boots.mean(0), 0, 1)
        d["VDR_bc"], d["MCR_bc"] = bc[:, 0], bc[:, 1]
        d["VDR_boot_mean"], d["MCR_boot_mean"] = boots.mean(0)[:, 0], boots.mean(0)[:, 1]
        return d

    dl = levels_with_ci(args.margin)
    dl.to_csv(out / "disclosure_levels.csv", index=False)
    sh = A.disclosure_shapley(S, ht, args.margin)
    sh.to_csv(out / "disclosure_shapley.csv", index=False)
    gr = A.greedy_disclosure(S, ht, args.margin)
    gr.to_csv(out / "greedy_disclosure.csv", index=False)
    # noise-aware version: only differences larger than the question-sampling
    # resolution count as a verdict
    nm = A.noise_margin(X)
    dlm = levels_with_ci(nm)
    dlm.to_csv(out / "disclosure_levels_margin.csv", index=False)
    shm = A.disclosure_shapley(S, ht, nm)
    shm.to_csv(out / "disclosure_shapley_margin.csv", index=False)
    rep += ["## 4. Disclosure levels → comparison reliability",
            "Admissible comparison = model A under h vs model B under h', h and h' equal on the "
            "disclosed factors. VDR = chance two admissible comparisons point opposite ways "
            "(ambiguity caused by non-disclosure, 0 at full disclosure); *_bc = bias-corrected for question-sampling noise (2·est − bootstrap mean); MCR_cond = share "
            "contradicting the verdict implied by the disclosed setting; MCR = share "
            "contradicting the harness-averaged verdict (its floor at full disclosure = "
            "generalisation failure of a fully specified comparison); GAP = range of "
            "reportable score differences.", fmt(dl), "",
            "### Shapley value of disclosing each factor (VDR reduction)", fmt(sh), "",
            "### Greedy disclosure order", fmt(gr), "",
            f"### Noise-aware version (margin = {nm:.3f}, median 95% CI half-width of a "
            "paired model difference)", fmt(dlm), "",
            "### Shapley value, noise-aware", fmt(shm), ""]

    # --- factor ANOVA
    fa = A.factor_anova(S, models, ht)
    fa.to_csv(out / "factor_anova.csv")
    rep += ["## 5. Factor ANOVA on cell means (type II)",
            fa[["sum_sq", "df", "F", "PR(>F)", "share_SS"]].to_markdown(floatfmt=".4g"), ""]
    fe = A.factor_effects(S, models, ht)
    fe.to_csv(out / "factor_effects.csv", index=False)

    # --- distance
    dp = A.distance_profile(S, ht)
    dp.to_csv(out / "distance_profile.csv", index=False)
    rep += ["## 6. Harness distance vs. instability", fmt(dp), ""]

    # --- metric / parser choice
    scores = [c for c in df.columns if ":" in c]
    ms = A.metric_sensitivity(df[df.harness.isin(hids)], scores)
    means = df[df.harness.isin(hids)].groupby("model")[scores].mean()
    rep += ["## 7. Evaluation-layer choice (parser × metric)",
            means.reset_index().to_markdown(index=False, floatfmt=".3f"), "",
            fmt(ms), ""]

    # --- retrieval diagnostics
    if "gold_recall" in df:
        rd = df[df.harness.isin(hids)].groupby(["retriever", "chunk_size", "reranker", "top_k"]) \
            [["gold_recall", "n_ctx_words"]].mean().reset_index()
        rep += ["## 8. Retrieval diagnostics (gold-title recall of shown context)", fmt(rd), ""]

    # --- evaluation layer as harness factors
    rep += extended_analysis(df, [c for c in df.columns if ":" in c], out, max(20, args.boot // 4))

    (out / "report.md").write_text("\n".join(rep), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({
        "score": args.score, "variance": {k: v for k, v in vd.items() if k != "score_range_per_model"},
        "ranking": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rs.items()},
        "sig_reversal_pairs": int(pr.sig_reversal.sum()), "n_pairs": len(pr),
        "disclosure": dl.to_dict("records"), "shapley": sh.to_dict("records"),
        "noise_margin": nm, "disclosure_margin": dlm.to_dict("records"),
        "shapley_margin": shm.to_dict("records"),
    }, indent=2, default=float), encoding="utf-8")
    make_figures(out, S, models, ht, dl, sh, dp, fe)
    print((out / "report.md").read_text(encoding="utf-8"))


EXT_LEVELS = {**DISCLOSURE_LEVELS}
EXT_LEVELS["L3 +prompt,loop (full)"] = DISCLOSURE_LEVELS["L3 +prompt,loop (full)"]
EXT_LEVELS["L4 +parser,metric"] = DISCLOSURE_LEVELS["L3 +prompt,loop (full)"] + ["parser", "metric"]
EVAL_ONLY_LEVELS = {"E1 metric": ["metric"], "E2 parser,metric": ["parser", "metric"],
                    "E3 +prompt": ["parser", "metric", "prompt"]}


def extended_analysis(df, scores, out, n_boot):
    """Section 9: the same analyses with parser and metric as extra harness factors."""
    long = A.expand_eval(df, scores)
    X, models, hids, _ = A.to_tensor(long, "score")
    ht = A.harness_table(long, hids, A.RUN_FACTORS + A.EVAL_FACTORS)
    S = X.mean(2)
    vd = A.variance_decomposition(X)
    rs = A.ranking_stability(S)
    pr = A.pairwise_reversals(X, models, n_boot=300)
    pr.to_csv(out / "ext_pairwise_reversals.csv", index=False)
    levels = {**EXT_LEVELS, **EVAL_ONLY_LEVELS}
    dl = A.disclosure_levels(S, ht, levels)
    boots = A.bootstrap(X, lambda s: A.disclosure_levels(s, ht, levels)[["VDR", "MCR"]].to_numpy(), n_boot)
    bc = np.clip(2 * dl[["VDR", "MCR"]].to_numpy() - boots.mean(0), 0, 1)
    dl["VDR_bc"], dl["MCR_bc"] = bc[:, 0], bc[:, 1]
    dl.to_csv(out / "ext_disclosure_levels.csv", index=False)
    nm = A.noise_margin(X, 300)
    dlm = A.disclosure_levels(S, ht, levels, nm)
    dlm.to_csv(out / "ext_disclosure_levels_margin.csv", index=False)
    sh = A.disclosure_shapley(S, ht)
    sh.to_csv(out / "ext_disclosure_shapley.csv", index=False)
    shm = A.disclosure_shapley(S, ht, nm)
    shm.to_csv(out / "ext_disclosure_shapley_margin.csv", index=False)
    json.dump({"variance": {k: v for k, v in vd.items() if k != "score_range_per_model"},
               "ranking": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in rs.items()},
               "sig_reversal_pairs": int(pr.sig_reversal.sum()), "n_pairs": len(pr),
               "noise_margin": nm},
              (out / "ext_summary.json").open("w", encoding="utf-8"), indent=2, default=float)
    return ["## 9. Evaluation layer as harness factors (parser × metric added)",
            f"{len(models)} models × {len(hids)} harnesses (run × parser × metric). "
            f"share MV {vd['share_MV']:.3f}, HV {vd['share_HV']:.3f}, M×H {vd['share_MxH']:.3f}; "
            f"HV̄/MV̄ {vd['HVbar_over_MVbar']:.2f}; significant-reversal pairs "
            f"{int(pr.sig_reversal.sum())}/{len(pr)}; Kendall τ mean {rs['kendall_tau_mean']:.3f}; "
            f"distinct winners {rs['n_distinct_winners']}.", "",
            fmt(pr[["model_a", "model_b", "mean_diff", "min_diff", "max_diff", "a_wins", "b_wins",
                    "sig_a_wins", "sig_b_wins", "flip_rate", "sig_reversal"]]), "",
            "### Disclosure levels", fmt(dl), "",
            f"### Noise-aware (margin {nm:.3f})", fmt(dlm), "",
            "### Shapley (VDR reduction)", fmt(sh), "",
            "### Shapley, noise-aware", fmt(shm), ""]


def make_figures(out, S, models, ht, dl, sh, dp, fe):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#2a6fdb", "#e0622a", "#23a37a", "#9b59b6", "#c9a227", "#555555", "#d64f8a"]

    # Fig 1: score of each model across harnesses (sorted by harness mean)
    order = np.argsort(S.mean(0))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, m in enumerate(models):
        ax.plot(range(S.shape[1]), S[i, order], ".", ms=4, color=colors[i % len(colors)], label=m)
    ax.set_xlabel("harness (sorted by mean score)")
    ax.set_ylabel("score")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_scores_by_harness.png", dpi=200)
    plt.close(fig)

    # Fig 2: VDR (raw and bias-corrected) and MCR by disclosure level
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = np.arange(len(dl))
    for off, key, col, lab in [(-0.27, "VDR", "#2a6fdb", "VDR"),
                               (0.0, "VDR_bc", "#8fb3ee", "VDR (noise-corrected)"),
                               (0.27, "MCR", "#e0622a", "MCR")]:
        ax.bar(x + off, dl[key], width=0.26, color=col, label=lab)
    ax.set_xticks(x, [l.split(" ")[0] for l in dl.level])
    ax.set_ylabel("rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_disclosure_mcr.png", dpi=200)
    plt.close(fig)

    # Fig 3: Shapley
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.barh(sh.factor[::-1], sh.shapley_reduction[::-1], color="#23a37a")
    ax.set_xlabel("VDR reduction (Shapley)")
    fig.tight_layout()
    fig.savefig(out / "fig_shapley.png", dpi=200)
    plt.close(fig)

    # Fig 4: distance profile
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(dp.distance, dp.pair_flip_prob, "o-", color="#e0622a")
    ax.set_xlabel("Hamming distance between harnesses")
    ax.set_ylabel("P(model pair flips)")
    fig.tight_layout()
    fig.savefig(out / "fig_distance.png", dpi=200)
    plt.close(fig)

    # Fig 5: factor effects per model
    facs = fe.factor.unique()
    fig, axes = plt.subplots(1, len(facs), figsize=(1.9 * len(facs), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, facs):
        sub = fe[fe.factor == f]
        lvls = list(dict.fromkeys(sub.level))
        for i, m in enumerate(models):
            y = [sub[(sub.model == m) & (sub.level == l)].score.iloc[0] for l in lvls]
            ax.plot(range(len(lvls)), y, "o-", color=colors[i % len(colors)], ms=3, lw=1,
                    label=m if f == facs[0] else None)
        ax.set_xticks(range(len(lvls)), [str(l) for l in lvls], rotation=30, fontsize=7)
        ax.set_title(f, fontsize=8)
    axes[0].set_ylabel("score")
    fig.legend(frameon=False, fontsize=7, loc="upper center", ncol=len(models))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "fig_factor_effects.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
