"""Turns (harness, questions, generator) into per-question records.

Single-shot RAG retrieves once and answers. The iterative loop lets the model either
answer or issue ``Search: <query>`` up to ``max_steps`` times; newly retrieved chunks
are appended to the context. All questions of a harness advance step-by-step together
so generation stays batched. The decompose loop forces ``max_steps - 1`` rounds in which
the model must write a follow-up search query (IRCoT-style), then answers once.
"""
from __future__ import annotations

import re

from .harness import Harness
from .retrieval import RetrievalStack

SYSTEM = "You are a careful question answering assistant."

_TASK = {
    "minimal": ("Answer the question based on the documents. "
                "Reply with the answer only (a short phrase), no explanation."),
    "reasoning": ("Answer the question based on the documents. Think step by step "
                  "in at most three sentences, then give the final answer on its own "
                  "last line as \"Answer: <short answer>\"."),
}
# Control variants that separate what differs between minimal and reasoning:
# minimal_alt changes only the wording (same intent, same 32-token cap);
# reasoning_long keeps the reasoning wording but doubles the generation cap.
_TASK["minimal_alt"] = ("Use the documents to respond to the question below. Give only the "
                        "final short answer, without any explanation.")
_TASK["reasoning_long"] = _TASK["reasoning"]
_LOOP = ("You can search the document collection again if the documents below are not "
         "enough. To search, reply with exactly one line \"Search: <query>\" and nothing "
         "else. Otherwise answer. ")
_FORCE = "No more searches are allowed. "
_DECOMPOSE = ("Do not answer yet. Write one search query for the piece of information that "
              "is still missing or needs checking to answer the question. Reply with exactly "
              "one line \"Search: <query>\" and nothing else.")

MAX_NEW = {"minimal": 32, "minimal_alt": 32, "reasoning": 160, "reasoning_long": 320}
MAX_QUERY = 40
_SEARCH = re.compile(r"^\s*search\s*:\s*(.+)$", re.I | re.M)


def build_context(chunk_ids: list[int], chunks: list[dict], budget: int, order: str) -> list[int]:
    kept, used = [], 0
    for i in chunk_ids:
        n = chunks[i]["n_words"]
        if kept and used + n > budget:
            break
        kept.append(i)
        used += n
    return kept[::-1] if order == "asc" else kept


def render(question: str, ctx: list[int], chunks: list[dict], h: Harness,
           can_search: bool, forced: bool, budget: int, must_search: bool = False) -> list[dict]:
    docs, used = [], 0
    for n, i in enumerate(ctx, 1):
        words = chunks[i]["text"].split()
        take = words[: max(0, budget - used)] if n == 1 else words
        used += len(take)
        docs.append(f"[{n}] {chunks[i]['title']}\n{' '.join(take)}")
    if must_search:
        head = _DECOMPOSE
    else:
        head = (_LOOP if can_search else "") + (_FORCE if forced else "") + _TASK[h.prompt]
    user = f"{head}\n\nDocuments:\n" + "\n\n".join(docs) + f"\n\nQuestion: {question}"
    # No system role: some chat templates (e.g. Gemma) reject it, and keeping one
    # message layout for every model keeps the prompt identical across models.
    return [{"role": "user", "content": f"{SYSTEM}\n\n{user}"}]


def run_harness(h: Harness, questions: list[dict], stack: RetrievalStack, gen) -> list[dict]:
    chunks = stack.chunks(h.chunk_size)
    steps = 1 if h.loop == "single" else h.max_steps
    # decompose: steps-1 forced query rounds, then one answer round
    st = [{"ctx": [], "queries": [q["question"]], "out": None, "steps": 0} for q in questions]

    for step in range(1, steps + 1):
        active = [i for i, s in enumerate(st) if s["out"] is None]
        if not active:
            break
        prompts = []
        for i in active:
            s = st[i]
            ranked = stack.search(s["queries"][-1], h.retriever, h.chunk_size, h.reranker)
            s["ctx"] += [c for c in ranked[: h.top_k] if c not in s["ctx"]]
            ctx = build_context(s["ctx"], chunks, h.context_budget, h.context_order)
            s["shown"] = ctx
            looping = h.loop == "iterative"
            prompts.append(render(questions[i]["question"], ctx, chunks, h,
                                  can_search=looping and step < steps,
                                  forced=looping and step == steps,
                                  budget=h.context_budget,
                                  must_search=h.loop == "decompose" and step < steps))
        query_step = h.loop == "decompose" and step < steps
        outs = gen.generate(prompts, MAX_QUERY if query_step else MAX_NEW[h.prompt])
        for i, out in zip(active, outs):
            s = st[i]
            s["steps"] = step
            m = _SEARCH.search(out)
            if query_step:
                # a model that ignores the format still gets its whole reply as the query
                q = (m.group(1) if m else out).strip()[:300]
                s["queries"].append(q or questions[i]["question"])
            elif h.loop == "iterative" and step < steps and m and "answer:" not in out.lower():
                s["queries"].append(m.group(1).strip()[:300])
            else:
                s["out"] = out

    recs = []
    for q, s in zip(questions, st):
        shown = s.get("shown", [])
        titles = {chunks[i]["title"] for i in shown}
        gold = q.get("gold_titles") or []
        recs.append({
            "qid": q["qid"],
            "output": s["out"] if s["out"] is not None else "",
            "steps": s["steps"],
            "queries": s["queries"][1:],
            "n_ctx_chunks": len(shown),
            "n_ctx_words": sum(chunks[i]["n_words"] for i in shown),
            "gold_recall": (sum(t in titles for t in gold) / len(gold)) if gold else None,
        })
    return recs
