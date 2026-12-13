"""Statistics for harness-aware comparison of RAG agents.

Notation follows Zhang et al. (2026): B(M, H) is the benchmark score of model M under
harness H. ``X[m, h, q]`` holds per-question scores, ``S = X.mean(-1)`` the cell means.

Implemented analyses
--------------------
* ``variance_decomposition``  Eq. 1 of Zhang et al.: Var(B) = MV + HV + interaction,
  plus HV/MV ratio and a model x harness F-test with questions as the error stratum.
* ``pairwise_reversals``      per model pair: how often the winner flips across
  harnesses, with paired-bootstrap significance per harness.
* ``ranking_stability``       Kendall tau between model rankings of harness pairs.
* ``misleading_rate``         our disclosure metrics (VDR, MCR_cond, MCR, GAP). If a paper discloses D,
  two models may have been run with harnesses that agree on D but differ elsewhere.
  VDR(D) = chance that two such comparisons point opposite ways (ambiguity caused
  by non-disclosure); MCR(D) = share contradicting the harness-averaged verdict.
* ``disclosure_shapley``      exact Shapley value of each factor for reducing VDR.
* ``distance_profile``        reversal probability vs Hamming distance of harnesses
  (Zhang et al. list a notion of harness distance as an open question).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats

from .harness import RUN_FACTORS


# ---------------------------------------------------------------- tensor

def to_tensor(df: pd.DataFrame, score: str):
    """Return (X[m,h,q], models, harness_ids, harness_table). Harnesses missing for any
    model, and questions missing for any cell, are dropped so the design is balanced."""
    df = df[["model", "harness", "qid", score]].copy()
    # a model still in progress would shrink the common harness set; leave it out
    cover = df.groupby("model").harness.nunique()
    models = sorted(cover[cover == cover.max()].index)
    df = df[df.model.isin(models)]
    counts = df.groupby("harness").model.nunique()
    keep = counts[counts == len(models)].index
    df = df[df.harness.isin(keep)]
    qcount = df.groupby("qid").size()
    full = qcount[qcount == qcount.max()].index
    df = df[df.qid.isin(full)]
    piv = df.pivot_table(index=["model", "harness"], columns="qid", values=score)
    hids = sorted(keep)
    qids = list(piv.columns)
    X = np.stack([piv.loc[m].loc[hids].to_numpy() for m in models])
    return X.astype(float), models, hids, qids


def harness_table(df: pd.DataFrame, hids: list[str], factors: list[str] | None = None) -> pd.DataFrame:
    t = df.drop_duplicates("harness").set_index("harness")[factors or RUN_FACTORS]
    return t.loc[hids]


EVAL_FACTORS = ["parser", "metric"]


def expand_eval(df: pd.DataFrame, scores: list[str]) -> pd.DataFrame:
    """Treat the evaluation layer as part of the harness: one row per
    (model, run-harness, parser, metric, question) with a single ``score`` column and
    a harness id that includes the parser and metric."""
    long = df.melt(id_vars=["model", "harness", "qid"] + RUN_FACTORS, value_vars=scores,
                   var_name="pm", value_name="score")
    long[EVAL_FACTORS] = long.pm.str.split(":", expand=True)
    long["harness"] = long.harness + "|" + long.pm
    return long.drop(columns="pm")


def varying_factors(ht: pd.DataFrame) -> list[str]:
    facs = [f for f in ht.columns if ht[f].nunique() > 1]
    # max_steps is nested in loop (pinned for single-shot); keep it only if it varies
    # within a looping level, otherwise it is an alias of loop.
    if "max_steps" in facs:
        looping = ht[ht.loop != "single"]
        if looping.empty or looping.groupby("loop").max_steps.nunique().max() <= 1:
            facs.remove("max_steps")
    return facs


# ---------------------------------------------------------------- Eq. 1

def variance_decomposition(X: np.ndarray) -> dict:
    M, H, Q = X.shape
    S = X.mean(2)
    mu = S.mean()
    a = S.mean(1) - mu                      # model main effect
    b = S.mean(0) - mu                      # harness main effect
    ab = S - mu - a[:, None] - b[None, :]   # interaction
    mv, hv, inter = a.var(), b.var(), ab.var()
    total = S.var()

    # model x harness F-test; with questions as random blocks the error term is M x H x Q
    qe = X.mean((0, 1)) - mu
    am_q = X.mean(1) - X.mean((1, 2))[:, None] - X.mean((0, 1))[None, :] + mu   # M x Q
    bh_q = X.mean(0) - X.mean((0, 2))[:, None] - X.mean((0, 1))[None, :] + mu   # H x Q
    resid = (X - mu - a[:, None, None] - b[None, :, None] - qe[None, None, :]
             - ab[:, :, None] - am_q[:, None, :] - bh_q[None, :, :])
    ss_mh = Q * (ab ** 2).sum()
    ss_err = (resid ** 2).sum()
    df_mh, df_err = (M - 1) * (H - 1), (M - 1) * (H - 1) * (Q - 1)
    F = (ss_mh / df_mh) / (ss_err / df_err) if ss_err > 0 else float("inf")

    hv_bar = S.var(1).mean()      # mean over models of variance across harnesses
    mv_bar = S.var(0).mean()      # mean over harnesses of variance across models
    return {
        "n_models": M, "n_harnesses": H, "n_questions": Q,
        "total_var": total, "MV": mv, "HV": hv, "MxH": inter,
        "share_MV": mv / total, "share_HV": hv / total, "share_MxH": inter / total,
        "HVbar": hv_bar, "MVbar": mv_bar, "HVbar_over_MVbar": hv_bar / mv_bar if mv_bar else float("inf"),
        "partial_eta2_MxH": ss_mh / (ss_mh + ss_err) if ss_err + ss_mh > 0 else 0.0,
        "F_MxH": F, "p_MxH": float(stats.f.sf(F, df_mh, df_err)),
        "score_range_per_model": dict(zip(range(M), (S.max(1) - S.min(1)).tolist())),
    }


# ---------------------------------------------------------------- reversals

def paired_bootstrap_diff(X: np.ndarray, a: int, b: int, n_boot: int = 1000, seed: int = 0):
    """95% CI of S[a,h]-S[b,h] for every harness, resampling questions."""
    rng = np.random.default_rng(seed)
    Q = X.shape[2]
    d = X[a] - X[b]                                   # H x Q
    idx = rng.integers(0, Q, size=(n_boot, Q))
    boots = np.stack([d[:, i].mean(1) for i in idx])  # B x H
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return d.mean(1), lo, hi


def noise_margin(X: np.ndarray, n_boot: int = 500) -> float:
    """Median half-width of the 95% paired-bootstrap CI of a model-pair difference,
    over all pairs and harnesses: the smallest gap the question sample can resolve."""
    widths = []
    for a, b in itertools.combinations(range(X.shape[0]), 2):
        _, lo, hi = paired_bootstrap_diff(X, a, b, n_boot)
        widths.append((hi - lo) / 2)
    return float(np.median(np.concatenate(widths)))


def basic_ci(est: np.ndarray, boots: np.ndarray, lo: float = 0.0, hi: float = 1.0):
    """Basic (reverse-percentile) bootstrap interval. Flip-counting statistics are
    biased upwards under resampling, which the percentile interval would inherit."""
    q_lo, q_hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return np.clip(2 * est - q_hi, lo, hi), np.clip(2 * est - q_lo, lo, hi)


def pairwise_reversals(X: np.ndarray, models: list[str], n_boot: int = 1000) -> pd.DataFrame:
    rows = []
    H = X.shape[1]
    for a, b in itertools.combinations(range(len(models)), 2):
        d, lo, hi = paired_bootstrap_diff(X, a, b, n_boot)
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        spos, sneg = int((lo > 0).sum()), int((hi < 0).sum())
        rows.append({
            "model_a": models[a], "model_b": models[b],
            "mean_diff": d.mean(), "min_diff": d.min(), "max_diff": d.max(),
            "a_wins": pos, "b_wins": neg, "ties": H - pos - neg,
            "sig_a_wins": spos, "sig_b_wins": sneg,
            "flip_rate": pos * neg / math.comb(H, 2) if H > 1 else 0.0,
            "sig_reversal": bool(spos and sneg),
        })
    return pd.DataFrame(rows)


def ranking_stability(S: np.ndarray) -> dict:
    M, H = S.shape
    taus = []
    for h1, h2 in itertools.combinations(range(H), 2):
        t = stats.kendalltau(S[:, h1], S[:, h2]).statistic
        taus.append(0.0 if np.isnan(t) else t)
    winners = S.argmax(0)
    taus = np.array(taus) if taus else np.array([1.0])
    return {"kendall_tau_mean": float(taus.mean()), "kendall_tau_min": float(taus.min()),
            "share_pairs_tau_below_0.5": float((taus < 0.5).mean()),
            "winner_share": np.bincount(winners, minlength=M) / H,
            "n_distinct_winners": int(len(set(winners.tolist())))}


# ---------------------------------------------------------------- disclosure

def _groups(ht: pd.DataFrame, disclosed: list[str]) -> np.ndarray:
    if not disclosed:
        return np.zeros(len(ht), dtype=int)
    return ht[disclosed].astype(str).agg("|".join, axis=1).factorize()[0]


def _contradicts(vals: np.ndarray, ref: float, margin: float) -> np.ndarray:
    if ref == 0:
        return np.abs(vals) > margin
    return (np.sign(vals) == -ref) & (np.abs(vals) > margin)


def misleading_rate(S: np.ndarray, ht: pd.DataFrame, disclosed: list[str],
                    margin: float = 0.0) -> dict:
    """Comparison reliability when a paper discloses only ``disclosed``.

    An *admissible* comparison reports model A under harness h against model B under
    h', where h and h' agree on every disclosed factor (undisclosed ones may differ).

    * VDR  verdict disagreement rate: probability that two admissible comparisons of
           the same model pair point in opposite directions. Reference-free; 0 once
           everything is disclosed. This is the ambiguity *caused by non-disclosure*.
    * MCR_cond  share of admissible comparisons contradicting the verdict implied by
           the disclosed setting (A vs B averaged over the undisclosed factors).
    * MCR  share contradicting the harness-averaged verdict over the whole space.
           Does not go to 0 under full disclosure when models genuinely interact
           with the harness; its floor measures how poorly a fully specified
           comparison generalises to other harnesses.
    * GAP  mean range of reportable score differences (cherry-picking headroom).
    """
    g = _groups(ht, disclosed)
    keys = np.unique(g)
    M = S.shape[0]
    mcr = mcr_c = vdr = gap = 0.0
    n = 0
    for a, b in itertools.combinations(range(M), 2):
        ref = np.sign(S[a].mean() - S[b].mean())
        D = S[a][:, None] - S[b][None, :]
        w_mcr = w_mcrc = w_vdr = w_gap = 0.0
        for k in keys:
            sel = g == k
            dk = D[np.ix_(sel, sel)].ravel()
            ref_k = np.sign(S[a, sel].mean() - S[b, sel].mean())
            w = sel.sum() / len(g)
            w_mcr += w * _contradicts(dk, ref, margin).mean()
            w_mcrc += w * _contradicts(dk, ref_k, margin).mean()
            p = (dk > margin).mean()
            q = (dk < -margin).mean()
            w_vdr += w * 2 * p * q
            w_gap += w * np.ptp(dk)
        mcr += w_mcr
        mcr_c += w_mcrc
        vdr += w_vdr
        gap += w_gap
        n += 1
    return {"VDR": vdr / n, "MCR_cond": mcr_c / n, "MCR": mcr / n, "GAP": gap / n}


def disclosure_levels(S, ht, levels: dict[str, list[str]], margin: float = 0.0) -> pd.DataFrame:
    vf = set(varying_factors(ht))
    rows = []
    for name, facs in levels.items():
        facs = [f for f in facs if f in vf]
        rows.append({"level": name, "disclosed": ",".join(facs) or "-",
                     **misleading_rate(S, ht, facs, margin)})
    return pd.DataFrame(rows)


def disclosure_shapley(S, ht, margin: float = 0.0, key: str = "VDR") -> pd.DataFrame:
    """Exact Shapley value of each varying factor for the reduction in ``key`` (default VDR)."""
    facs = varying_factors(ht)
    n = len(facs)
    val = {}
    for r in range(n + 1):
        for sub in itertools.combinations(facs, r):
            val[frozenset(sub)] = misleading_rate(S, ht, list(sub), margin)[key]
    phi = {}
    for f in facs:
        rest = [x for x in facs if x != f]
        tot = 0.0
        for r in range(n):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for sub in itertools.combinations(rest, r):
                s = frozenset(sub)
                tot += w * (val[s] - val[s | {f}])
        phi[f] = tot
    base = val[frozenset()]
    single = {f: base - val[frozenset([f])] for f in facs}
    out = pd.DataFrame({"factor": facs, "shapley_reduction": [phi[f] for f in facs],
                        "alone_reduction": [single[f] for f in facs]})
    out["share_of_total"] = out.shapley_reduction / (base - val[frozenset(facs)] or 1)
    return out.sort_values("shapley_reduction", ascending=False).reset_index(drop=True)


def greedy_disclosure(S, ht, margin: float = 0.0, key: str = "VDR") -> pd.DataFrame:
    facs = varying_factors(ht)
    chosen, rows = [], [{"step": 0, "added": "-", key: misleading_rate(S, ht, [], margin)[key]}]
    while len(chosen) < len(facs):
        best = min((f for f in facs if f not in chosen),
                   key=lambda f: misleading_rate(S, ht, chosen + [f], margin)[key])
        chosen.append(best)
        rows.append({"step": len(chosen), "added": best,
                     key: misleading_rate(S, ht, chosen, margin)[key]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- factor effects

def factor_anova(S: np.ndarray, models: list[str], ht: pd.DataFrame) -> pd.DataFrame:
    """OLS on cell means: score ~ model + factors + model:factor (type II SS).
    Model x factor terms are the ones that can reorder models."""
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    facs = varying_factors(ht)
    long = pd.DataFrame([{"model": m, "score": S[i, j], **ht.iloc[j].to_dict()}
                         for i, m in enumerate(models) for j in range(S.shape[1])])
    terms = ["C(model)"] + [f"C({f})" for f in facs] + [f"C(model):C({f})" for f in facs]
    fit = smf.ols("score ~ " + " + ".join(terms), data=long).fit()
    if fit.df_resid <= 0:
        raise ValueError("factor ANOVA needs more cells than parameters")
    tab = anova_lm(fit, typ=2)
    tab["share_SS"] = tab.sum_sq / tab.sum_sq.sum()
    return tab.sort_values("sum_sq", ascending=False)


def factor_effects(S: np.ndarray, models: list[str], ht: pd.DataFrame) -> pd.DataFrame:
    """Per model and factor level: mean score, to see who benefits from what."""
    rows = []
    for f in varying_factors(ht):
        for lvl in sorted(ht[f].unique(), key=str):
            mask = (ht[f] == lvl).to_numpy()
            for i, m in enumerate(models):
                rows.append({"factor": f, "level": lvl, "model": m, "score": S[i, mask].mean()})
    return pd.DataFrame(rows)


def distance_profile(S: np.ndarray, ht: pd.DataFrame) -> pd.DataFrame:
    facs = varying_factors(ht)
    V = ht[facs].astype(str).to_numpy()
    H = len(ht)
    dist = (V[:, None, :] != V[None, :, :]).sum(-1)
    iu = np.triu_indices(H, 1)
    rows = []
    M = S.shape[0]
    for d in sorted(set(dist[iu].tolist())):
        sel = dist[iu] == d
        h1, h2 = iu[0][sel], iu[1][sel]
        flips = []
        for a, b in itertools.combinations(range(M), 2):
            d1 = S[a, h1] - S[b, h1]
            d2 = S[a, h2] - S[b, h2]
            flips.append((np.sign(d1) * np.sign(d2) < 0).mean())
        rows.append({"distance": d, "n_pairs": int(sel.sum()),
                     "mean_abs_score_change": float(np.abs(S[:, h1] - S[:, h2]).mean()),
                     "pair_flip_prob": float(np.mean(flips))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metric choice

def metric_sensitivity(df: pd.DataFrame, scores: list[str]) -> pd.DataFrame:
    """Kendall tau between harness-averaged model rankings under each parser:metric."""
    means = {s: df.groupby("model")[s].mean() for s in scores}
    rows = []
    for s1, s2 in itertools.combinations(scores, 2):
        t = stats.kendalltau(means[s1], means[s2]).statistic
        rows.append({"score_a": s1, "score_b": s2, "kendall_tau": t})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bootstrap

def bootstrap(X: np.ndarray, fn, n_boot: int = 200, seed: int = 0) -> np.ndarray:
    """Apply ``fn(S)`` to bootstrap resamples of questions; returns stacked results."""
    rng = np.random.default_rng(seed)
    Q = X.shape[2]
    return np.array([fn(X[:, :, rng.integers(0, Q, Q)].mean(2)) for _ in range(n_boot)])
