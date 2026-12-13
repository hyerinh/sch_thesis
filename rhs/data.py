"""Benchmark loading and corpus preparation.

Every dataset is normalised to two JSONL files under ``data/<name>/``:

* ``corpus.jsonl``    {"doc_id", "title", "text"}
* ``questions.jsonl`` {"qid", "question", "answers": [...], "gold_titles": [...], "type"}

Retrieval always runs over a pooled corpus (never over per-question gold passages),
otherwise the retrieval-side harness factors would have nothing to act on.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(name: str, n_questions: int | None = None, seed: int = 0):
    d = DATA_DIR / name
    corpus = read_jsonl(d / "corpus.jsonl")
    questions = read_jsonl(d / "questions.jsonl")
    if n_questions and n_questions < len(questions):
        questions = random.Random(seed).sample(questions, n_questions)
        questions.sort(key=lambda q: q["qid"])
    return corpus, questions


# --------------------------------------------------------------------------- prepare

def prepare_hotpotqa(n_questions: int = 500, pool_factor: int = 4, seed: int = 0) -> Path:
    """HotpotQA (distractor, dev). Corpus = paragraphs pooled from the sampled
    questions plus ``pool_factor``x as many extra questions, deduplicated by title."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rng = random.Random(seed)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    q_idx = idx[:n_questions]
    pool_idx = idx[: n_questions * (1 + pool_factor)]

    docs: dict[str, dict] = {}
    for i in pool_idx:
        ex = ds[i]
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if title not in docs:
                docs[title] = {"doc_id": f"d{len(docs)}", "title": title,
                               "text": "".join(sents).strip()}

    questions = []
    for i in q_idx:
        ex = ds[i]
        questions.append({
            "qid": ex["id"], "question": ex["question"], "answers": [ex["answer"]],
            "gold_titles": sorted(set(ex["supporting_facts"]["title"])),
            "type": ex["type"],
        })
    out = DATA_DIR / "hotpotqa"
    _write_jsonl(out / "corpus.jsonl", docs.values())
    _write_jsonl(out / "questions.jsonl", questions)
    return out


def prepare_multihoprag(n_questions: int = 500, seed: int = 0,
                        include_null: bool = False) -> Path:
    """MultiHop-RAG (Tang & Yang, 2024): multi-hop questions over ~600 news articles.
    Articles are long, so chunking actually matters here."""
    from datasets import load_dataset

    corpus = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
    qs = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")

    docs = []
    for i, ex in enumerate(corpus):
        docs.append({"doc_id": f"d{i}", "title": ex["title"], "text": ex["body"]})

    rows = []
    for i, ex in enumerate(qs):
        if ex["question_type"] == "null_query" and not include_null:
            continue
        rows.append({
            "qid": f"mh{i}", "question": ex["query"], "answers": [ex["answer"]],
            "gold_titles": sorted({e["title"] for e in ex["evidence_list"]}),
            "type": ex["question_type"],
        })
    rng = random.Random(seed)
    if n_questions < len(rows):
        rows = rng.sample(rows, n_questions)
    out = DATA_DIR / "multihoprag"
    _write_jsonl(out / "corpus.jsonl", docs)
    _write_jsonl(out / "questions.jsonl", rows)
    return out


PREPARERS = {"hotpotqa": prepare_hotpotqa, "multihoprag": prepare_multihoprag}


# --------------------------------------------------------------------------- chunking

def chunk_corpus(corpus: list[dict], chunk_size: int) -> list[dict]:
    """Split each document into non-overlapping windows of ``chunk_size`` words.
    The title is prepended to every chunk so it stays attributable."""
    chunks = []
    for doc in corpus:
        words = doc["text"].split()
        if not words:
            continue
        for start in range(0, len(words), chunk_size):
            piece = " ".join(words[start:start + chunk_size])
            chunks.append({
                "chunk_id": f"{doc['doc_id']}#{start // chunk_size}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "text": piece,
                "n_words": min(chunk_size, len(words) - start),
            })
    return chunks
