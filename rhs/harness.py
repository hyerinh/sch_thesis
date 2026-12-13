"""Harness configuration space for RAG agents.

A *harness* is everything around the generator LLM that shapes what the model sees
and how its output is turned into a score. Each factor below is tagged with the
layer of the ETCSOVG taxonomy proposed by Zhang et al. (2026, arXiv:2605.23950)
so that results can be mapped back onto their disclosure standard.

Factors are split into two groups:

* ``RUN_FACTORS`` change the model input, so every level needs its own generation.
* ``POST_FACTORS`` (answer parser, metric) are applied to already generated
  outputs, so every level is free to evaluate once generations exist.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field

# name -> (ETCSOVG layer, pipeline stage, human description)
FACTOR_META = {
    "retriever":      ("Context",      "retrieval",      "first-stage retriever (bm25 / dense / hybrid RRF)"),
    "chunk_size":     ("Context",      "indexing",       "chunk length in words (no overlap)"),
    "top_k":          ("Context",      "retrieval",      "number of chunks passed to the generator"),
    "reranker":       ("Context",      "post-retrieval", "cross-encoder reranking of the first-stage pool"),
    "context_order":  ("Context",      "post-retrieval", "order of chunks in the prompt (desc = best first)"),
    "context_budget": ("Context",      "post-retrieval", "max words of retrieved text in the prompt"),
    "prompt":         ("Context",      "generation",     "prompt template (minimal / reasoning)"),
    "loop":           ("Scheduling",   "agent loop",     "single-shot, model-decided search loop (iterative) or forced query rounds (decompose)"),
    "max_steps":      ("Execution",    "agent loop",     "step budget for the iterative loop"),
    "parser":         ("Verification", "post-hoc",       "how the final answer is extracted from the output"),
    "metric":         ("Evaluation",   "post-hoc",       "scoring function"),
}

RUN_FACTORS = ["retriever", "chunk_size", "top_k", "reranker", "context_order",
               "context_budget", "prompt", "loop", "max_steps"]
POST_FACTORS = ["parser", "metric"]

# Defaults used for any factor a design leaves out (the "anchor" harness).
DEFAULTS = {
    "retriever": "bm25",
    "chunk_size": 128,
    "top_k": 5,
    "reranker": "none",
    "context_order": "desc",
    "context_budget": 2000,
    "prompt": "minimal",
    "loop": "single",
    "max_steps": 3,
}

# Cumulative disclosure levels. L0 = only the model is named; each level adds the
# factors a paper at that level would state. ``max_steps`` rides along with ``loop``.
DISCLOSURE_LEVELS = {
    "L0 model only": [],
    "L1 +retriever,top_k": ["retriever", "top_k"],
    "L2 +chunking,rerank,context": ["retriever", "top_k", "chunk_size", "reranker",
                                    "context_order", "context_budget"],
    "L3 +prompt,loop (full)": ["retriever", "top_k", "chunk_size", "reranker",
                               "context_order", "context_budget", "prompt", "loop",
                               "max_steps"],
}


@dataclass(frozen=True)
class Harness:
    retriever: str = DEFAULTS["retriever"]
    chunk_size: int = DEFAULTS["chunk_size"]
    top_k: int = DEFAULTS["top_k"]
    reranker: str = DEFAULTS["reranker"]
    context_order: str = DEFAULTS["context_order"]
    context_budget: int = DEFAULTS["context_budget"]
    prompt: str = DEFAULTS["prompt"]
    loop: str = DEFAULTS["loop"]
    max_steps: int = DEFAULTS["max_steps"]

    def as_dict(self) -> dict:
        return {f: getattr(self, f) for f in RUN_FACTORS}

    @property
    def id(self) -> str:
        blob = json.dumps(self.as_dict(), sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    @property
    def retrieval_key(self) -> tuple:
        """Everything that determines the ranked candidate list for a query."""
        return (self.retriever, self.chunk_size, self.reranker)

    def short(self) -> str:
        return ",".join(f"{k}={v}" for k, v in self.as_dict().items())


@dataclass
class Design:
    """Which harnesses to run. ``space`` maps factor -> list of levels."""
    kind: str                       # "factorial" | "oat" | "random"
    space: dict
    n_samples: int = 0              # for "random"
    seed: int = 0
    anchor: dict = field(default_factory=dict)

    def harnesses(self) -> list[Harness]:
        unknown = set(self.space) - set(RUN_FACTORS)
        if unknown:
            raise ValueError(f"unknown run factors: {sorted(unknown)}")
        base = {**DEFAULTS, **self.anchor}
        names = list(self.space)
        if self.kind == "factorial":
            combos = [dict(zip(names, vals))
                      for vals in itertools.product(*(self.space[n] for n in names))]
        elif self.kind == "oat":
            # anchor plus one factor changed at a time
            combos = [{}]
            for n in names:
                combos += [{n: v} for v in self.space[n] if v != base[n]]
        elif self.kind == "random":
            rng = random.Random(self.seed)
            combos = [{n: rng.choice(self.space[n]) for n in names}
                      for _ in range(self.n_samples)]
        else:
            raise ValueError(self.kind)
        out, seen = [], set()
        for c in combos:
            h = _canonical(Harness(**{**base, **c}))
            if h.id not in seen:
                seen.add(h.id)
                out.append(h)
        return out


def _canonical(h: Harness) -> Harness:
    # max_steps is meaningless for single-shot RAG; pin it so equal harnesses hash equal.
    if h.loop == "single" and h.max_steps != DEFAULTS["max_steps"]:
        return Harness(**{**h.as_dict(), "max_steps": DEFAULTS["max_steps"]})
    return h


def design_from_json(d: dict) -> Design:
    return Design(kind=d["kind"], space=d["space"], n_samples=d.get("n_samples", 0),
                  seed=d.get("seed", 0), anchor=d.get("anchor", {}))
