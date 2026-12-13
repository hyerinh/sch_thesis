"""Repeat the core analysis on several model sets and summarise per-model harness sensitivity.

Merges the records of several runs on the same corpus/design (e.g. small and large models),
then reports, for each named model set, the variance decomposition, reversals and
disclosure numbers (via compare_runs.summarise), plus a per-model table of factor effects.

usage: python scripts/model_sets.py out_dir results/gpu_hotpotqa results/gpu_hotpotqa_large
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhs import analysis as A  # noqa: E402
from compare_runs import summarise  # noqa: E402

SCORE = "tagged:acc"
SMALL = ["Qwen2.5-1.5B", "Gemma-2-2B", "Granite-3.3-2B", "Qwen2.5-3B", "Llama-3.2-3B", "Phi-4-mini"]
LARGE = ["Qwen2.5-7B", "Llama-3.1-8B", "Granite-3.3-8B", "Gemma-2-9B"]
PARAMS = {"Qwen2.5-1.5B": 1.5, "Gemma-2-2B": 2.6, "Granite-3.3-2B": 2.5, "Qwen2.5-3B": 3.1,
          "Llama-3.2-3B": 3.2, "Phi-4-mini": 3.8, "Qwen2.5-7B": 7.6, "Llama-3.1-8B": 8.0,
          "Granite-3.3-8B": 8.2, "Gemma-2-9B": 9.2}
FAMILY = {m: m.split("-")[0].replace("2.5", "") for m in PARAMS}
FAMILY.update({"Qwen2.5-1.5B": "Qwen", "Qwen2.5-3B": "Qwen", "Qwen2.5-7B": "Qwen",
               "Phi-4-mini": "Phi"})


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_json(Path(r) / "records.jsonl", lines=True, dtype={"qid": str})
                    for r in sys.argv[2:]], ignore_index=True)
    present = set(df.model.unique())
    sets = {"small": [m for m in SMALL if m in present], "large": [m for m in LARGE if m in present],
            "all": [m for m in SMALL + LARGE if m in present]}
    sets = {k: v for k, v in sets.items() if len(v) >= 2}
    if len(sets.get("small", [])) > 4:
        # the four small models that also have a large sibling in the same family
        sets["small_matched"] = [m for m in ["Qwen2.5-3B", "Gemma-2-2B", "Granite-3.3-2B", "Llama-3.2-3B"]
                                 if m in present]
    summ = {k: summarise(df[df.model.isin(v)], SCORE) for k, v in sets.items()}

    # per-model sensitivity: harness range, factor effects, verbosity (strict vs tagged)
    X, models, hids, _ = A.to_tensor(df, SCORE)
    ht = A.harness_table(df, hids)
    S = X.mean(2)
    rows = []
    for i, m in enumerate(models):
        r = {"model": m, "family": FAMILY.get(m, m), "params_b": PARAMS.get(m, np.nan),
             "mean": S[i].mean(), "min": S[i].min(), "max": S[i].max(), "range": S[i].max() - S[i].min(),
             "sd": S[i].std()}
        for f in A.varying_factors(ht):
            lv = list(ht[f].unique())
            if len(lv) == 2:
                # effect = "more" level minus the other: larger chunk/top_k, dense, rerank, reasoning, decompose
                pref = {"retriever": "dense", "reranker": "cross-encoder", "prompt": "reasoning", "loop": "decompose"}
                hi = pref.get(f) if f in pref else max(lv, key=lambda x: float(x))
                lo = [x for x in lv if x != hi][0]
                r[f"eff_{f}"] = S[i, (ht[f] == hi).to_numpy()].mean() - S[i, (ht[f] == lo).to_numpy()].mean()
        sub = df[df.model == m]
        for k in ["strict:em", "tagged:em", "strict:acc", "tagged:f1"]:
            r[k] = sub[k].mean()
        rows.append(r)
    per = pd.DataFrame(rows).sort_values(["family", "params_b"])
    per.to_csv(out / "per_model_sensitivity.csv", index=False)
    (out / "model_sets.json").write_text(json.dumps({"sets": sets, "summary": summ}, indent=1, default=float,
                                                    ensure_ascii=False), encoding="utf-8")
    tab = pd.DataFrame({k: {kk: (vv if not isinstance(vv, (dict, list)) else json.dumps(vv, default=float))
                            for kk, vv in v.items() if kk != "models"} for k, v in summ.items()})
    rep = ["# Model sets", "", tab.to_markdown(), "", "## Per-model sensitivity",
           per.round(3).to_markdown(index=False)]
    (out / "model_sets.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
