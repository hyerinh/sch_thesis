"""Side-by-side summary of runs restricted to a common model set.

usage: python scripts/compare_runs.py results/a results/b [--score tagged:acc]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import analysis as A  # noqa: E402
from rhs.harness import DISCLOSURE_LEVELS  # noqa: E402


def summarise(df, score, n_boot=300):
    X, models, hids, _ = A.to_tensor(df, score)
    ht = A.harness_table(df, hids)
    S = X.mean(2)
    vd = A.variance_decomposition(X)
    pr = A.pairwise_reversals(X, models, n_boot=n_boot)
    nm = A.noise_margin(X, n_boot)
    dl = A.disclosure_levels(S, ht, DISCLOSURE_LEVELS, nm)
    sh = A.disclosure_shapley(S, ht, nm).set_index("factor").share_of_total
    long = A.expand_eval(df, [c for c in df.columns if ":" in c])
    Xe, me, he, _ = A.to_tensor(long, "score")
    hte = A.harness_table(long, he, A.RUN_FACTORS + A.EVAL_FACTORS)
    vde = A.variance_decomposition(Xe)
    pre = A.pairwise_reversals(Xe, me, n_boot=n_boot)
    nme = A.noise_margin(Xe, n_boot)
    she = A.disclosure_shapley(Xe.mean(2), hte, nme).set_index("factor").share_of_total
    return {
        "models": models,
        "range_mean": float((S.max(1) - S.min(1)).mean()),
        "share_MV": vd["share_MV"], "share_HV": vd["share_HV"], "share_MxH": vd["share_MxH"],
        "HV_MV": vd["HVbar_over_MVbar"], "eta2": vd["partial_eta2_MxH"],
        "sig_rev": int(pr.sig_reversal.sum()), "pairs": len(pr), "margin": nm,
        "VDRm": dict(zip([l.split(" ")[0] for l in dl.level], dl.VDR.round(4))),
        "GAP": dict(zip([l.split(" ")[0] for l in dl.level], dl.GAP.round(4))),
        "shapley_m_retrieval": float(sh.drop(labels=["prompt"], errors="ignore").sum()),
        "shapley_m_prompt": float(sh.get("prompt", 0.0)),
        "ext_HV_MV": vde["HVbar_over_MVbar"], "ext_sig_rev": int(pre.sig_reversal.sum()),
        "ext_shapley_m_iface": float(she[["metric", "parser", "prompt"]].sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--score", default="tagged:acc")
    a = ap.parse_args()
    dfs = {r: pd.read_json(Path(r) / "records.jsonl", lines=True) for r in a.runs}
    common = set.intersection(*(set(d.model.unique()) for d in dfs.values()))
    out = {}
    for r, d in dfs.items():
        out[Path(r).name] = summarise(d[d.model.isin(common)], a.score)
    print(json.dumps(out, indent=1, default=float, ensure_ascii=False))
    Path("results/compare_common_models.json").write_text(
        json.dumps(out, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
