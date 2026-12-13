import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import analysis as A  # noqa: E402
from rhs.harness import DEFAULTS, RUN_FACTORS  # noqa: E402


def _ht(space):
    rows = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    return pd.DataFrame([{**DEFAULTS, **r} for r in rows])[RUN_FACTORS]


SPACE = {"retriever": ["bm25", "dense"], "top_k": [3, 10], "prompt": ["minimal", "reasoning"]}


def test_additive_scores_never_mislead():
    ht = _ht(SPACE)
    model = np.array([0.30, 0.40, 0.50])
    harness = np.linspace(-0.1, 0.1, len(ht))
    S = model[:, None] + harness[None, :]
    full = A.misleading_rate(S, ht, list(SPACE))
    assert full["MCR"] == full["VDR"] == full["MCR_cond"] == 0.0
    # with nothing disclosed, a strong harness can hide a 0.1 model gap
    none = A.misleading_rate(S, ht, [])
    assert none["MCR"] > 0.0 and none["VDR"] > 0.0


def test_shapley_finds_the_interacting_factor():
    ht = _ht(SPACE)
    S = np.zeros((2, len(ht)))
    flip = np.where(ht.prompt == "reasoning", 1.0, -1.0)
    S[0] = 0.5 + 0.1 * flip       # model 0 benefits from reasoning prompts
    S[1] = 0.5 - 0.1 * flip
    S[0] += 0.01                  # tiny overall edge so the reference sign is defined
    sh = A.disclosure_shapley(S, ht)
    assert sh.factor.iloc[0] == "prompt"
    # genuine interaction: full disclosure removes ambiguity but not the disagreement
    # with the harness-averaged verdict
    full = A.misleading_rate(S, ht, list(SPACE))
    assert full["VDR"] == 0.0 and full["MCR"] == 0.5
    pr = A.ranking_stability(S)
    assert pr["n_distinct_winners"] == 2


def test_variance_decomposition_sums_to_total():
    rng = np.random.default_rng(0)
    X = rng.random((3, 8, 40))
    vd = A.variance_decomposition(X)
    assert abs(vd["share_MV"] + vd["share_HV"] + vd["share_MxH"] - 1) < 1e-9
    assert 0 <= vd["partial_eta2_MxH"] <= 1


def test_to_tensor_balances_design():
    rows = []
    for m in ["a", "b"]:
        for h in ["h1", "h2", "h3"]:
            if m == "b" and h == "h3":
                continue          # model b is still running -> b is left out
            for q in range(5):
                rows.append({"model": m, "harness": h, "qid": q, "s": float(q % 2)})
    X, models, hids, qids = A.to_tensor(pd.DataFrame(rows), "s")
    assert X.shape == (1, 3, 5) and models == ["a"] and hids == ["h1", "h2", "h3"]
