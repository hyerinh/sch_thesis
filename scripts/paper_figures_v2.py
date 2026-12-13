"""Figures for the GPU (v2) thesis: reuses paper_figures.py and adds prompt-control,
serving-stack and model-scale figures. Writes to paper/figs_v2.

usage:
  python scripts/paper_figures_v2.py main results/gpu_hotpotqa_all [--prefix mh_]
  python scripts/paper_figures_v2.py prompt results/gpu_hotpotqa_all/analysis
  python scripts/paper_figures_v2.py serving results/gpu_hotpotqa_all/analysis
  python scripts/paper_figures_v2.py scale results/model_sets_hotpotqa
  python scripts/paper_figures_v2.py recall results/gpu_hotpotqa_all results/gpu_multihoprag_all
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as P  # noqa: E402
from paper_figures import plt  # noqa: E402

P.FIGS = P.ROOT / "paper" / "figs_v2"
P.FIGS.mkdir(parents=True, exist_ok=True)
ORDER = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Gemma-2-2B", "Gemma-2-9B", "Granite-3.3-2B",
         "Granite-3.3-8B", "Llama-3.2-3B", "Llama-3.1-8B", "Phi-4-mini"]
FAM_COLOR = {"Qwen": "#2a6fdb", "Gemma": "#e0622a", "Granite": "#23a37a", "Llama": "#9b59b6",
             "Phi": "#c9a227"}


def family(m):
    return "Qwen" if m.startswith("Qwen") else m.split("-")[0]


MODEL_COLOR = {"Qwen2.5-1.5B": "#9cc0f5", "Qwen2.5-3B": "#2a6fdb", "Qwen2.5-7B": "#0d2f6b",
               "Gemma-2-2B": "#f0a27c", "Gemma-2-9B": "#9a3a0e", "Granite-3.3-2B": "#7fd3b6",
               "Granite-3.3-8B": "#0f6b4d", "Llama-3.2-3B": "#c9a3dc", "Llama-3.1-8B": "#5e2a7a",
               "Phi-4-mini": "#c9a227"}


def mcolor(m):
    return MODEL_COLOR.get(m, FAM_COLOR.get(family(m), "#555"))


def is_large(m):
    return any(t in m for t in ("7B", "8B", "9B"))


# palette used by the reused figure functions: models are sorted alphabetically there
def _patch_colors(models):
    P.MODEL_COLORS = [mcolor(m) for m in sorted(models)]


def fig_scores(a: Path):
    cells = pd.read_csv(a / "cell_means.csv", index_col=0)
    factors = ["retriever", "chunk_size", "top_k", "reranker", "prompt", "loop",
               "context_order", "context_budget", "max_steps"]
    models = [c for c in cells.columns if c not in factors]
    order = sorted(models, key=lambda m: cells[m].mean())
    summ = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    ext = json.loads((a / "ext_summary.json").read_text(encoding="utf-8"))
    all_models = sorted(models)
    h = 0.32 * len(models) + 1.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, h), gridspec_kw={"width_ratios": [1.5, 1]})
    data = [cells[m].to_numpy() for m in order]
    ax1.boxplot(data, vert=False, widths=0.55, showfliers=False,
                medianprops={"color": "#222"}, boxprops={"color": "#999"},
                whiskerprops={"color": "#999"}, capprops={"color": "#999"})
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        y = i + 1 + rng.uniform(-0.18, 0.18, len(data[i]))
        ax1.scatter(data[i], y, s=5, alpha=0.55, color=mcolor(m),
                    marker="s" if is_large(m) else "o")
    ax1.set_yticks(range(1, len(order) + 1), order)
    ax1.set_xlabel("정확도 (tagged:acc)")
    ax1.set_title(f"(a) harness {len(cells)}개에 걸친 모델별 정확도", fontsize=9, loc="left")
    w_main = np.array(summ["ranking"]["winner_share"])
    w_ext = np.array(ext["ranking"]["winner_share"])
    y = np.arange(len(all_models))
    ax2.barh(y + 0.2, w_main, height=0.38, color=P.C_RETR, label=f"검색·생성 요인 {len(cells)}개")
    ax2.barh(y - 0.2, w_ext, height=0.38, color=P.C_IFACE, label=f"+파서·지표 {6 * len(cells)}개")
    ax2.set_yticks(y, all_models)
    ax2.set_xlabel("1위를 차지한 harness 비율")
    ax2.set_title("(b) harness별 1위 모델", fontsize=9, loc="left")
    ax2.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    P.save(fig, "ko_scores.png")


def fig_factor_effects(a: Path):
    fe = pd.read_csv(a / "factor_effects.csv")
    facs = list(dict.fromkeys(fe.factor))
    models = [m for m in ORDER if m in set(fe.model)] + sorted(set(fe.model) - set(ORDER))
    fig, axes = plt.subplots(1, len(facs), figsize=(7.8, 2.7), sharey=True)
    for ax, f in zip(axes, facs):
        sub = fe[fe.factor == f]
        lv = list(dict.fromkeys(sub.level))
        for m in models:
            y = [sub[(sub.model == m) & (sub.level == l)].score.iloc[0] for l in lv]
            ax.plot(range(len(lv)), y, "s--" if is_large(m) else "o-", ms=3, lw=1.0, color=mcolor(m),
                    label=m if f == facs[0] else None)
        ax.set_xticks(range(len(lv)), [str(l).replace("cross-encoder", "CE") for l in lv], fontsize=7)
        ax.set_xlim(-0.3, len(lv) - 0.7)
        ax.set_title(P.FACTOR_KO[f], fontsize=9, color=P.GROUP[f])
    axes[0].set_ylabel("정확도")
    fig.legend(frameon=False, fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    P.save(fig, "ko_factor_effects.png")


def fig_prompt(a: Path):
    fmt = pd.read_csv(a / "prompt_controls_format.csv")
    prompts = ["minimal", "minimal_alt", "reasoning", "reasoning_long"]
    lab = {"minimal": "minimal", "minimal_alt": "minimal\n(다른 문구)", "reasoning": "reasoning\n(160토큰)",
           "reasoning_long": "reasoning\n(320토큰)"}
    models = [m for m in ORDER if m in set(fmt.model)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.0))
    for m in models:
        g = fmt[fmt.model == m].set_index("prompt").reindex(prompts)
        ax1.plot(range(4), g.acc, "s--" if is_large(m) else "o-", ms=3, lw=1.0, color=mcolor(m), label=m)
        ax2.plot(range(4), g.answer_tag, "s--" if is_large(m) else "o-", ms=3, lw=1.0, color=mcolor(m))
    for ax in (ax1, ax2):
        ax.set_xticks(range(4), [lab[p] for p in prompts], fontsize=7)
    ax1.set_ylabel("정확도 (tagged:acc)")
    ax1.set_title("(a) 프롬프트 수준별 정확도", fontsize=9, loc="left")
    ax2.set_ylabel("``Answer:'' 줄이 있는 출력 비율".replace("``", "").replace("''", ""))
    ax2.set_title("(b) 답 형식 준수율", fontsize=9, loc="left")
    fig.legend(frameon=False, fontsize=6.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    P.save(fig, "ko_prompt_controls.png")


def fig_serving(a: Path):
    """(a) engine swap: llama.cpp Q8 vs vLLM bf16, same-output and same-decision rate;
    (b) same-engine re-run without cache."""
    eng = pd.read_csv(a / "engine_agreement.csv")
    noi = pd.read_csv(a / "noise_agreement.csv") if (a / "noise_agreement.csv").exists() else None
    panels = [(eng, "(a) 엔진·정밀도 교체 (llama.cpp Q8 → vLLM bf16)")]
    if noi is not None:
        panels.append((noi, "(b) 같은 vLLM 서버에서 캐시 없이 재실행"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (d, title) in zip(axes, panels):
        models = [m for m in ORDER if m in set(d.model)]
        x = np.arange(len(models))
        for k, (p, off) in enumerate([("minimal", -0.2), ("reasoning", 0.2)]):
            g = d[d.prompt == p].set_index("model").reindex(models)
            ax.bar(x + off, g.same_output, 0.38, color=["#8fb3ee", "#f3b08f"][k],
                   label=f"{p}: 같은 출력")
            ax.scatter(x + off, g.same_decision, color=["#1b3f80", "#a3410f"][k], s=12, zorder=3,
                       label=f"{p}: 같은 정오 판정")
        ax.set_xticks(x, models, rotation=60, ha="right", fontsize=6.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=8.5, loc="left")
    axes[0].set_ylabel("일치 비율")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    P.save(fig, "ko_serving.png")


def fig_scale(d: Path):
    per = pd.read_csv(d / "per_model_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.6))
    cols = [("mean", "평균 정확도"), ("range", "harness 간 점수 범위"), ("eff_prompt", "프롬프트 효과 (reasoning - minimal)")]
    for ax, (c, lab) in zip(axes, cols):
        for fam, g in per.groupby("family"):
            g = g.sort_values("params_b")
            ax.plot(g.params_b, g[c], "o-", ms=4, lw=1.1, color=FAM_COLOR.get(fam, "#555"), label=fam)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([1.5, 3, 5, 9], ["1.5", "3", "5", "9"])
        ax.set_xlabel("파라미터 (B)")
        ax.set_title(lab, fontsize=9, loc="left")
        if c == "eff_prompt":
            ax.axhline(0, color="#bbb", lw=0.8)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    P.save(fig, "ko_scale.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--prefix" in args:
        i = args.index("--prefix")
        P.PREFIX = args[i + 1]
        del args[i:i + 2]
    cmd = args[0]
    if cmd == "main":
        a = Path(args[1]) / "analysis"
        cells = pd.read_csv(a / "cell_means.csv", index_col=0)
        _patch_colors([c for c in cells.columns if c not in P.FACTOR_KO and c not in
                       ("context_order", "context_budget", "max_steps")])
        fig_scores(a)
        P.fig_shapley(a)
        P.fig_disclosure(a)
        fig_factor_effects(a)
    elif cmd == "prompt":
        fig_prompt(Path(args[1]))
    elif cmd == "serving":
        fig_serving(Path(args[1]))
    elif cmd == "scale":
        fig_scale(Path(args[1]))
    elif cmd == "recall":
        P.fig_recall({("HotpotQA" if "hotpot" in p else "MultiHop-RAG"): Path(p) for p in args[1:]})
