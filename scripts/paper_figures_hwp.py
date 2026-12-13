"""Column-width English figures for the 2-column HWP journal version (figs_hwp/)."""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parents[1] / "paper" / "figs_hwp"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "legend.frameon": False, "savefig.dpi": 300})
W = 3.15
FAM = {"Qwen": "#2a6fdb", "Gemma": "#e0622a", "Granite": "#1a9e77", "Llama": "#8e59c2", "Phi": "#c9a227"}
def fam(m): return next(f for f in FAM if m.startswith(f))
SMALL = ["Qwen2.5-1.5B", "Qwen2.5-3B", "Gemma-2-2B", "Granite-3.3-2B", "Llama-3.2-3B", "Phi-4-mini"]
LS = {"Qwen2.5-1.5B": "--"}

def fig_scores():
    c = pd.read_csv(R / "gpu_hotpotqa/analysis/cell_means.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    order = sorted(SMALL, key=lambda m: c[m].mean())
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        y = c[m].values * 100
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=5, color=FAM[fam(m)], alpha=0.55, lw=0)
        ax.plot([i - 0.3, i + 0.3], [y.mean()] * 2, color="k", lw=1.2)
    ax.set_xticks(range(len(order)), [m.replace("-", "-\n", 1) for m in order], fontsize=6.5)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_scores.png"); plt.close(fig)

def fig_shapley():
    sets = [("HotpotQA\nsmall 6", "gpu_hotpotqa"), ("HotpotQA\nlarge 4", "gpu_hotpotqa_large"),
            ("MultiHop-RAG\nsmall 4", "gpu_multihoprag"), ("MultiHop-RAG\nlarge 4", "gpu_multihoprag_large")]
    groups = [("Metric", ["metric"], "#c0392b"), ("Prompt", ["prompt"], "#e67e22"), ("Parser", ["parser"], "#f1c40f"),
              ("Retrieval + loop", ["retriever", "chunk_size", "top_k", "reranker", "loop"], "#5b8bd0")]
    fig, ax = plt.subplots(figsize=(W, 1.75))
    for j, (lab, d) in enumerate(sets):
        s = pd.read_csv(R / d / "analysis/ext_disclosure_shapley_margin.csv").set_index("factor")["share_of_total"]
        left = 0
        for g, fs, col in groups:
            v = s.reindex(fs).fillna(0).sum() * 100
            ax.barh(j, v, left=left, color=col, height=0.62, label=g if j == 0 else None)
            if v > 6: ax.text(left + v / 2, j, f"{v:.0f}", ha="center", va="center", fontsize=6.5)
            left += v
    ax.set_yticks(range(len(sets)), [s[0] for s in sets], fontsize=6.5); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of disclosure value (%)")
    ax.legend(ncol=4, fontsize=6, loc="lower center", bbox_to_anchor=(0.42, 1.0), handlelength=1, columnspacing=0.8)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_shapley.png"); plt.close(fig)

def fig_prompt():
    f = pd.read_csv(R / "gpu_hotpotqa/analysis/prompt_controls_format.csv")
    lv = ["minimal", "minimal_alt", "reasoning", "reasoning_long"]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    for m in SMALL:
        d = f[f.model == m].set_index("prompt").reindex(lv)
        ax.plot(range(4), d.acc * 100, marker="o", ms=3, lw=1, color=FAM[fam(m)], ls=LS.get(m, "-"), label=m)
    ax.set_xticks(range(4), ["minimal", "minimal_alt", "reasoning\n(160 tok)", "reasoning_long\n(320 tok)"], fontsize=6.5)
    ax.set_ylabel("Accuracy (%)"); ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(fontsize=5.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=0.8)
    fig.set_size_inches(W, 2.2)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_prompt.png"); plt.close(fig)

def fig_scale():
    p = pd.read_csv(R / "model_sets_hotpotqa/per_model_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(W, 2.0))
    for fm, d in p.groupby("family"):
        d = d.sort_values("params_b")
        off = {"Qwen": -0.12, "Gemma": 0.12, "Granite": -0.06, "Llama": 0.06, "Phi": 0}[fm]
        x = d.params_b + off
        ax.errorbar(x, d["mean"] * 100, yerr=[(d["mean"] - d["min"]) * 100, (d["max"] - d["mean"]) * 100],
                    fmt="o-", ms=3.5, lw=0.9, elinewidth=0.7, capsize=1.5, color=FAM[fm], label=fm)
    ax.set_xlabel("Parameters (B)"); ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([1.5, 3, 5, 7, 9]); ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(fontsize=6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=0.8)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_scale.png"); plt.close(fig)

def fig_mh_prompt():
    h = pd.read_csv(R / "model_sets_hotpotqa/per_model_sensitivity.csv").set_index("model")
    m = pd.read_csv(R / "model_sets_multihoprag/per_model_sensitivity.csv").set_index("model")
    order = ["Gemma-2-2B", "Granite-3.3-2B", "Llama-3.2-3B", "Phi-4-mini",
             "Gemma-2-9B", "Granite-3.3-8B", "Llama-3.1-8B", "Qwen2.5-7B"]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    x = np.arange(len(order)); w = 0.38
    ax.bar(x - w / 2, h.loc[order, "eff_prompt"] * 100, w, color="#9bb7e0", label="HotpotQA")
    ax.bar(x + w / 2, m.loc[order, "eff_prompt"] * 100, w, color="#d9534f", label="MultiHop-RAG")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(3.5, color="0.6", lw=0.5, ls=":")
    ax.set_xticks(x, [o.replace("-", "-\n", 1) for o in order], fontsize=5.8)
    ax.set_ylabel("reasoning − minimal (%p)"); ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.text(1.5, 9, "small", ha="center", fontsize=6.5); ax.text(5.5, 9, "large (7–9B)", ha="center", fontsize=6.5)
    ax.set_ylim(-29, 12); ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_mh_prompt.png"); plt.close(fig)

for fn in (fig_scores, fig_shapley, fig_prompt, fig_scale, fig_mh_prompt): fn()
print("ok", sorted(p.name for p in OUT.glob("*.png")))
