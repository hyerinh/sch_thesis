"""Answer parsers (Verification layer) and scoring functions (Evaluation layer).

Both are applied post hoc to stored outputs, so every (parser, metric) pair is
scored without regenerating anything.
"""
from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_ANSWER = re.compile(r"answer\s*:\s*(.+)", re.I)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


# ---------------------------------------------------------------- parsers

def parse_strict(out: str) -> str:
    """Take the output as-is (what a naive harness does)."""
    return " ".join(out.split())


def parse_tagged(out: str) -> str:
    """Text after the last 'Answer:' if present, else the last non-empty line;
    markdown emphasis and a trailing period are stripped."""
    hits = _ANSWER.findall(out)
    if hits:
        ans = hits[-1]
    else:
        lines = [l for l in out.splitlines() if l.strip()]
        ans = lines[-1] if lines else ""
    ans = ans.strip().rstrip(".").strip("*_`\"' ").rstrip(".")
    return ans


PARSERS = {"strict": parse_strict, "tagged": parse_tagged}


# ---------------------------------------------------------------- metrics

def em(pred: str, golds: list[str]) -> float:
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def f1(pred: str, golds: list[str]) -> float:
    best = 0.0
    pt = normalize(pred).split()
    for g in golds:
        gt = normalize(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def acc(pred: str, golds: list[str]) -> float:
    """Gold answer appears in the prediction (the 'accuracy' used by many RAG papers)."""
    # token-boundary match: a character substring would count "no" inside "not"/"know"
    p = f" {normalize(pred)} "
    return float(any(normalize(g) and f" {normalize(g)} " in p for g in golds))


METRICS = {"em": em, "f1": f1, "acc": acc}


def score_record(rec: dict, golds: list[str]) -> dict:
    out = {}
    for pn, parse in PARSERS.items():
        pred = parse(rec["output"])
        for mn, fn in METRICS.items():
            out[f"{pn}:{mn}"] = fn(pred, golds)
    return out
