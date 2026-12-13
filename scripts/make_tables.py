"""Turn scripts/analyze.py output into LaTeX tables and figure copies for the paper.

usage: python scripts/make_tables.py results/<name> [paper_dir]
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

FACTOR_KO = {"retriever": "retriever", "chunk_size": "chunk\\_size", "top_k": "top\\_k",
             "reranker": "reranker", "prompt": "prompt", "loop": "loop",
             "context_order": "context\\_order", "context_budget": "context\\_budget",
             "max_steps": "max\\_steps"}


def tex_escape(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%")


def main():
    run = Path(sys.argv[1])
    paper = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "paper"
    a = run / "analysis"
    tdir, fdir = paper / "tables", paper / "figs"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    for f in a.glob("fig_*.png"):
        shutil.copy(f, fdir / f.name)

    cells = pd.read_csv(a / "cell_means.csv", index_col=0)
    summ = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    models = [c for c in cells.columns if c not in FACTOR_KO]

    # per-model range
    rows = []
    for m in models:
        s = cells[m]
        rows.append(f"{tex_escape(m)} & {s.mean():.3f} & {s.min():.3f} & {s.max():.3f} & {s.max() - s.min():.3f} \\\\")
    (tdir / "model_range.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # pairwise reversals
    pr = pd.read_csv(a / "pairwise_reversals.csv")
    rows = []
    for _, r in pr.iterrows():
        rows.append(f"{tex_escape(r.model_a)} vs {tex_escape(r.model_b)} & {r.mean_diff:+.3f} & "
                    f"[{r.min_diff:+.3f}, {r.max_diff:+.3f}] & {int(r.a_wins)}/{int(r.b_wins)}/{int(r.ties)} & "
                    f"{int(r.sig_a_wins)}/{int(r.sig_b_wins)} & {r.flip_rate:.2f} & "
                    f"{'\\checkmark' if r.sig_reversal else ''} \\\\")
    (tdir / "reversals.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # disclosure levels: raw, bias-corrected and noise-aware VDR/MCR side by side
    for src, dst in [("disclosure_levels", "disclosure"), ("ext_disclosure_levels", "ext_disclosure")]:
        dl = pd.read_csv(a / f"{src}.csv")
        dm = pd.read_csv(a / f"{src}_margin.csv")
        rows = []
        for (_, r), (_, m) in zip(dl.iterrows(), dm.iterrows()):
            lvl = r.level.split(" ")[0]
            rows.append(f"{lvl} & {r.VDR:.3f} & {r.VDR_bc:.3f} & {m.VDR:.3f} & "
                        f"{r.MCR:.3f} & {r.MCR_bc:.3f} & {m.MCR:.3f} & {r.GAP:.3f} \\\\")
        (tdir / f"{dst}.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # shapley: raw and noise-aware shares, for both factor sets
    for src, dst in [("disclosure_shapley", "shapley"), ("ext_disclosure_shapley", "ext_shapley")]:
        sh = pd.read_csv(a / f"{src}.csv").set_index("factor")
        shm = pd.read_csv(a / f"{src}_margin.csv").set_index("factor")
        rows = [f"{FACTOR_KO.get(f, tex_escape(f))} & {sh.loc[f, 'shapley_reduction']:.3f} & "
                f"{100 * sh.loc[f, 'share_of_total']:.1f}\\% & {shm.loc[f, 'shapley_reduction']:.3f} & "
                f"{100 * shm.loc[f, 'share_of_total']:.1f}\\% \\\\" for f in sh.index]
        (tdir / f"{dst}.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # anova
    fa = pd.read_csv(a / "factor_anova.csv", index_col=0)
    rows = []
    for term, r in fa.iterrows():
        name = term.replace("C(", "").replace(")", "").replace(":", r" $\times$ ")
        p = "" if pd.isna(r["PR(>F)"]) else (f"{r['PR(>F)']:.1e}" if r["PR(>F)"] < 1e-3 else f"{r['PR(>F)']:.3f}")
        F = "" if pd.isna(r.F) else f"{r.F:.1f}"
        rows.append(f"{tex_escape(name).replace('\\\\times', '\\times')} & {int(r.df)} & {F} & {p} & {100 * r.share_SS:.1f}\\% \\\\")
    (tdir / "anova.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    # distance
    dp = pd.read_csv(a / "distance_profile.csv")
    rows = [f"{int(r.distance)} & {int(r.n_pairs)} & {r.mean_abs_score_change:.3f} & {r.pair_flip_prob:.3f} \\\\"
            for _, r in dp.iterrows()]
    (tdir / "distance.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")

    v = summ["variance"]
    print(json.dumps({k: v[k] for k in ["share_MV", "share_HV", "share_MxH", "HVbar_over_MVbar",
                                        "partial_eta2_MxH", "F_MxH", "p_MxH"]}, indent=1))
    print("tables ->", tdir, "| figs ->", fdir)


if __name__ == "__main__":
    main()
