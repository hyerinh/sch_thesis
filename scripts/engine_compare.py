"""Serving stack as a harness factor: the same models, harnesses and questions run under
llama.cpp (Q8_0 GGUF, laptop) and vLLM (bf16, GPU server).

Joins two runs on (model, harness, qid) and reports
  * per-cell output agreement and score change between engines,
  * how often a model pair's order under one harness flips when only the engine changes,
  * variance decomposition and disclosure Shapley values with `engine` as a 7th factor.

usage: python scripts/engine_compare.py results/pilot_hotpotqa results/gpu_hotpotqa [out_dir [label_a label_b prefix]]
(also used for the same-engine re-run: ... results/gpu_hotpotqa results/gpu_noise out main rerun noise)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import analysis as A  # noqa: E402

SCORE = "tagged:acc"
NAMES = {0: "llama.cpp-Q8", 1: "vLLM-bf16"}


def main():
    ra, rb = Path(sys.argv[1]), Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else rb / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 5:
        NAMES[0], NAMES[1] = sys.argv[4], sys.argv[5]
    pre = sys.argv[6] if len(sys.argv) > 6 else "engine"
    a = pd.read_json(ra / "records.jsonl", lines=True, dtype={"qid": str})
    b = pd.read_json(rb / "records.jsonl", lines=True, dtype={"qid": str})
    models = sorted(set(a.model) & set(b.model))
    qids = sorted(set(a.qid) & set(b.qid))
    hids = sorted(set(a.harness) & set(b.harness))
    a = a[a.model.isin(models) & a.qid.isin(qids) & a.harness.isin(hids)].copy()
    b = b[b.model.isin(models) & b.qid.isin(qids) & b.harness.isin(hids)].copy()
    a["engine"], b["engine"] = NAMES[0], NAMES[1]
    key = ["model", "harness", "qid"]
    j = a[key + ["output", SCORE, "prompt"]].merge(b[key + ["output", SCORE]], on=key, suffixes=("_a", "_b"))
    j["same_out"] = j.output_a.str.strip() == j.output_b.str.strip()
    j["same_dec"] = j[SCORE + "_a"] == j[SCORE + "_b"]
    rep = [f"# Engine comparison: {ra.name} ({NAMES[0]}) vs {rb.name} ({NAMES[1]})",
           f"{len(models)} models x {len(hids)} harnesses x {len(qids)} questions; score {SCORE}", ""]

    agree = j.groupby(["model", "prompt"]).agg(same_output=("same_out", "mean"),
                                                same_decision=("same_dec", "mean")).reset_index()
    cell = j.groupby(["model", "harness", "prompt"]).agg(sa=(SCORE + "_a", "mean"),
                                                         sb=(SCORE + "_b", "mean")).reset_index()
    cell["d"] = cell.sb - cell.sa
    means = cell.groupby("model").agg(**{NAMES[0]: ("sa", "mean"), NAMES[1]: ("sb", "mean")})
    means["diff"] = means[NAMES[1]] - means[NAMES[0]]
    means["mean_abs_cell_change"] = cell.assign(ad=cell.d.abs()).groupby("model").ad.mean()
    means["max_abs_cell_change"] = cell.assign(ad=cell.d.abs()).groupby("model").ad.max()
    rep += ["## Model means per engine", means.round(3).to_markdown(), "",
            "## Output / decision agreement per model and prompt",
            agree.pivot(index="model", columns="prompt").round(3).to_markdown(), ""]

    # pair order under the same harness, engine A vs engine B
    pa = cell.pivot(index="harness", columns="model", values="sa")
    pb = cell.pivot(index="harness", columns="model", values="sb")
    rows = []
    for m1, m2 in itertools.combinations(models, 2):
        x, y = pa[m1] - pa[m2], pb[m1] - pb[m2]
        rows.append({"model_a": m1, "model_b": m2, "mean_diff_" + NAMES[0]: x.mean(),
                     "mean_diff_" + NAMES[1]: y.mean(), "flip_rate_same_harness": float(((x * y) < 0).mean()),
                     "overall_order_flip": bool(x.mean() * y.mean() < 0)})
    pairs = pd.DataFrame(rows)
    rep += ["## Pair order: same harness, engine swapped", pairs.round(3).to_markdown(index=False), "",
            f"mean flip rate {pairs.flip_rate_same_harness.mean():.3f}; pairs whose harness-averaged order "
            f"flips: {int(pairs.overall_order_flip.sum())}/{len(pairs)}", ""]

    # engine as a 7th harness factor
    d = pd.concat([a, b], ignore_index=True)
    d["harness"] = d.harness + "|" + d.engine
    X, ms, hs, _ = A.to_tensor(d, SCORE)
    facs = A.RUN_FACTORS + ["engine"]
    ht = A.harness_table(d, hs, facs)
    vd = A.variance_decomposition(X)
    nm = A.noise_margin(X, 300)
    S = X.mean(2)
    sh = A.disclosure_shapley(S, ht)
    shm = A.disclosure_shapley(S, ht, nm)
    pr = A.pairwise_reversals(X, ms, n_boot=500)
    fa = A.factor_anova(S, ms, ht)
    rep += ["## Engine as a harness factor (7 factors, 128 harnesses)",
            f"share MV {vd['share_MV']:.3f}, HV {vd['share_HV']:.3f}, MxH {vd['share_MxH']:.3f}, "
            f"HV/MV {vd['HVbar_over_MVbar']:.2f}, partial eta2 {vd['partial_eta2_MxH']:.3f}; "
            f"significant-reversal pairs {int(pr.sig_reversal.sum())}/{len(pr)}; margin {nm:.3f}", "",
            "Shapley (raw):", sh.round(3).to_markdown(index=False), "",
            "Shapley (noise-aware):", shm.round(3).to_markdown(index=False), "",
            "Factor ANOVA:", fa.round(4).to_markdown(), ""]
    summ = {"n_models": len(models), "n_harness": len(hids), "n_q": len(qids),
            "same_output": agree.groupby("prompt").same_output.mean().round(4).to_dict(),
            "same_decision": agree.groupby("prompt").same_decision.mean().round(4).to_dict(),
            "mean_abs_cell_change": float(cell.d.abs().mean()), "max_abs_cell_change": float(cell.d.abs().max()),
            "pair_flip_rate": float(pairs.flip_rate_same_harness.mean()),
            "overall_order_flips": int(pairs.overall_order_flip.sum()),
            "share_MV": vd["share_MV"], "share_HV": vd["share_HV"], "share_MxH": vd["share_MxH"],
            "HV_MV": vd["HVbar_over_MVbar"], "sig_rev": int(pr.sig_reversal.sum()), "margin": nm,
            "shapley_engine": float(sh.set_index("factor").share_of_total.get("engine", 0)),
            "shapley_m_engine": float(shm.set_index("factor").share_of_total.get("engine", 0))}
    means.to_csv(out / f"{pre}_means.csv")
    agree.to_csv(out / f"{pre}_agreement.csv", index=False)
    pairs.to_csv(out / f"{pre}_pairs.csv", index=False)
    sh.to_csv(out / f"{pre}_shapley.csv", index=False)
    shm.to_csv(out / f"{pre}_shapley_margin.csv", index=False)
    fa.to_csv(out / f"{pre}_anova.csv")
    pd.Series(summ).to_json(out / f"{pre}_summary.json", indent=1)
    (out / f"{pre}_compare.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
