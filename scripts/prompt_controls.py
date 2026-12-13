"""Prompt-control analysis: does the ranking change come from wording, from asking for
reasoning, or from the generation cap?

Joins the main run (minimal, reasoning) with the control run (minimal_alt, reasoning_long)
on the shared harness slice (reranker=none, loop=single) and reports, per prompt pair,
how often model pairs swap order and how scores move.

usage: python scripts/prompt_controls.py results/gpu_hotpotqa results/gpu_prompt
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import analysis as A  # noqa: E402

SCORE = "tagged:acc"
PROMPTS = ["minimal", "minimal_alt", "reasoning", "reasoning_long"]
SLICE = ["retriever", "chunk_size", "top_k"]


def main():
    main_run, ctrl_run = Path(sys.argv[1]), Path(sys.argv[2])
    m = pd.read_json(main_run / "records.jsonl", lines=True)
    c = pd.read_json(ctrl_run / "records.jsonl", lines=True)
    m = m[(m.reranker == "none") & (m.loop == "single")]
    d = pd.concat([m, c], ignore_index=True)
    d = d[d.prompt.isin(PROMPTS)]
    out = main_run / "analysis"
    out.mkdir(exist_ok=True)

    # answer-format failures: reasoning outputs without an "Answer:" line
    d["has_answer_tag"] = d.output.str.contains(r"answer\s*:", case=False, regex=True)
    fmt = d.groupby(["model", "prompt"]).agg(
        acc=(SCORE, "mean"), em=("tagged:em", "mean"), answer_tag=("has_answer_tag", "mean"),
        out_words=("output", lambda s: s.str.split().str.len().mean())).reset_index()

    margin = json.loads((out / "summary.json").read_text(encoding="utf-8"))["noise_margin"]         if (out / "summary.json").exists() else 0.0
    cell = d.groupby(["model", "prompt"] + SLICE)[SCORE].mean().reset_index()
    models = sorted(cell.model.unique())
    rows = []
    for p1, p2 in itertools.combinations(PROMPTS, 2):
        flips, pairs, taus, deltas, mflips = 0, 0, [], [], 0
        for key, g in cell.groupby(SLICE):
            s1 = g[g.prompt == p1].set_index("model")[SCORE].reindex(models)
            s2 = g[g.prompt == p2].set_index("model")[SCORE].reindex(models)
            if s1.isna().any() or s2.isna().any():
                continue
            from scipy.stats import kendalltau
            taus.append(kendalltau(s1, s2).statistic)
            deltas.append((s2 - s1).abs().mean())
            for a, b in itertools.combinations(models, 2):
                x, y = s1[a] - s1[b], s2[a] - s2[b]
                pairs += 1
                flips += (x * y) < 0
                mflips += (x * y < 0) and abs(x) > margin and abs(y) > margin
        rows.append({"prompt_a": p1, "prompt_b": p2, "pair_flip_rate": flips / pairs if pairs else np.nan,
                     "pair_flip_rate_m": mflips / pairs if pairs else np.nan,
                     "kendall_tau_mean": float(np.nanmean(taus)), "mean_abs_score_change": float(np.mean(deltas))})
    flips = pd.DataFrame(rows)

    # significance per model pair: paired bootstrap over questions, prompt pooled over the slice
    sig = []
    q = d.groupby(["model", "prompt", "qid"])[SCORE].mean().reset_index()
    for p in PROMPTS:
        sub = q[q.prompt == p].pivot(index="qid", columns="model", values=SCORE).dropna()
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(sub), size=(1000, len(sub)))
        for a, b in itertools.combinations(models, 2):
            diff = (sub[a] - sub[b]).to_numpy()
            boots = diff[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            sig.append({"prompt": p, "model_a": a, "model_b": b, "diff": diff.mean(),
                        "lo": lo, "hi": hi, "sig": int(lo > 0) - int(hi < 0)})
    sig = pd.DataFrame(sig)
    winners = q.groupby(["prompt", "model"])[SCORE].mean().reset_index() \
        .sort_values(["prompt", SCORE], ascending=[True, False]).groupby("prompt").head(1)

    fmt.to_csv(out / "prompt_controls_format.csv", index=False)
    flips.to_csv(out / "prompt_controls_flips.csv", index=False)
    sig.to_csv(out / "prompt_controls_sig.csv", index=False)
    rep = ["# Prompt controls", "",
           "## Scores and answer-format compliance (slice: reranker=none, loop=single)",
           fmt.pivot(index="model", columns="prompt", values="acc").round(3).to_markdown(), "",
           "Answer-tag rate:", fmt.pivot(index="model", columns="prompt", values="answer_tag").round(3).to_markdown(), "",
           "Mean output words:", fmt.pivot(index="model", columns="prompt", values="out_words").round(1).to_markdown(), "",
           f"## Model-pair order changes between prompt variants (_m: both differences > {margin:.3f})", flips.round(3).to_markdown(index=False), "",
           "## Winner per prompt", winners.round(3).to_markdown(index=False), "",
           "## Significant pair differences per prompt (1 = a>b, -1 = b>a)",
           sig.pivot_table(index=["model_a", "model_b"], columns="prompt", values="sig").to_markdown()]
    (out / "prompt_controls.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
