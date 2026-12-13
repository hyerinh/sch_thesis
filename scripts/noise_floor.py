"""Serving-noise floor: compare a fresh re-run of some harnesses with the main run.

usage: python scripts/noise_floor.py results/pilot_hotpotqa results/noise_hotpotqa [--score tagged:acc]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("main")
    ap.add_argument("rerun")
    ap.add_argument("--score", default="tagged:acc")
    a = ap.parse_args()
    m = pd.read_json(Path(a.main) / "records.jsonl", lines=True)
    r = pd.read_json(Path(a.rerun) / "records.jsonl", lines=True)
    key = ["model", "harness", "qid"]
    j = m[key + ["output", a.score]].merge(r[key + ["output", a.score]], on=key, suffixes=("", "_re"))
    j["same_output"] = j.output == j.output_re
    cell = j.groupby(["model", "harness"]).agg(
        n=("qid", "size"), same_output=("same_output", "mean"),
        score=(a.score, "mean"), score_re=(a.score + "_re", "mean"))
    cell["abs_diff"] = (cell.score - cell.score_re).abs()
    print(cell.round(3).to_markdown())
    print(f"\nidentical outputs: {j.same_output.mean():.3f} of {len(j)} question-cells; "
          f"cell |Δ{a.score}|: mean {cell.abs_diff.mean():.4f}, max {cell.abs_diff.max():.4f}")
    out = Path(a.rerun) / "noise_floor.md"
    out.write_text(cell.round(4).to_markdown() + "\n\n" +
                   f"identical outputs: {j.same_output.mean():.4f}; mean |Δ| {cell.abs_diff.mean():.4f}; "
                   f"max |Δ| {cell.abs_diff.max():.4f}\n", encoding="utf-8")
    print(np.round(cell.abs_diff.describe(), 4).to_dict())
