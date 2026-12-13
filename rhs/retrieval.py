"""First-stage retrievers (BM25, dense, hybrid RRF) and an optional cross-encoder reranker.

``RetrievalStack`` owns one index per chunk size and returns a ranked list of chunk
indices for a (query, harness) pair. Ranked lists are cached on disk because the
same retrieval key is shared by many harnesses that differ only downstream.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .data import chunk_corpus

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the of and or to in on for with by at from as is are was were be been
being that this these those it its into than then there their what which who whom whose
when where why how do does did not no yes""".split())

POOL = 30          # first-stage candidates handed to the reranker / RRF
MAX_K = 10         # longest ranked list any harness may ask for

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 0.9, b: float = 0.4):
        from scipy.sparse import csr_matrix

        docs = [tokenize(t) for t in texts]
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.array([len(d) for d in docs], dtype=np.float32)
        avgdl = float(lengths.mean()) if len(docs) else 1.0
        df = Counter()
        for i, d in enumerate(docs):
            tf = Counter(d)
            for term, c in tf.items():
                j = vocab.setdefault(term, len(vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
                df[j] += 1
        n = len(docs)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for j, c in df.items():
            idf[j] = math.log(1 + (n - c + 0.5) / (c + 0.5))
        tf = np.array(vals, dtype=np.float32)
        norm = k1 * (1 - b + b * lengths[np.array(rows, dtype=np.int64)] / avgdl)
        weights = tf * (k1 + 1) / (tf + norm) * idf[np.array(cols, dtype=np.int64)]
        # stored term-major so a query is a sum of a few rows
        self.mat = csr_matrix((weights, (cols, rows)), shape=(len(vocab), n))
        self.vocab = vocab

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        ids = [self.vocab[t] for t in set(tokenize(query)) if t in self.vocab]
        if not ids:
            return []
        scores = np.asarray(self.mat[ids].sum(axis=0)).ravel()
        return _topk(scores, k)


def _topk(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return [(int(i), float(scores[i])) for i in idx]


class Dense:
    def __init__(self, texts: list[str], cache_file: Path, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(DENSE_MODEL, device=device)
        if cache_file.exists():
            self.emb = np.load(cache_file)
        else:
            self.emb = self.model.encode(texts, batch_size=128, normalize_embeddings=True,
                                         show_progress_bar=True, convert_to_numpy=True)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, self.emb)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = self.model.encode([DENSE_QUERY_PREFIX + query], normalize_embeddings=True,
                              convert_to_numpy=True)[0]
        return _topk(self.emb @ q, k)


def rrf(lists: list[list[tuple[int, float]]], k: int, c: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for lst in lists:
        for rank, (i, _) in enumerate(lst):
            fused[i] = fused.get(i, 0.0) + 1.0 / (c + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


class RetrievalStack:
    def __init__(self, corpus: list[dict], dataset: str, cache_dir: Path,
                 device: str | None = None):
        self.corpus = corpus
        self.dataset = dataset
        self.cache_dir = Path(cache_dir)
        self.device = device
        self._chunks: dict[int, list[dict]] = {}
        self._bm25: dict[int, BM25] = {}
        self._dense: dict[int, Dense] = {}
        self._reranker = None
        self._mem: dict[str, list] = {}
        self._disk_path = self.cache_dir / f"{dataset}_retrieval.jsonl"
        if self._disk_path.exists():
            with self._disk_path.open(encoding="utf-8") as f:
                for line in f:
                    k, v = json.loads(line)
                    self._mem[k] = v
        self._disk = None

    # -- indexes -------------------------------------------------------------
    def chunks(self, size: int) -> list[dict]:
        if size not in self._chunks:
            self._chunks[size] = chunk_corpus(self.corpus, size)
        return self._chunks[size]

    def _texts(self, size: int) -> list[str]:
        return [f"{c['title']}. {c['text']}" for c in self.chunks(size)]

    def bm25(self, size: int) -> BM25:
        if size not in self._bm25:
            self._bm25[size] = BM25(self._texts(size))
        return self._bm25[size]

    def dense(self, size: int) -> Dense:
        if size not in self._dense:
            f = self.cache_dir / f"{self.dataset}_dense_{size}.npy"
            self._dense[size] = Dense(self._texts(size), f, self.device)
        return self._dense[size]

    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(RERANK_MODEL, device=self.device)
        return self._reranker

    # -- search --------------------------------------------------------------
    def search(self, query: str, retriever: str, chunk_size: int, reranker: str) -> list[int]:
        """Return up to MAX_K chunk indices (into ``self.chunks(chunk_size)``), best first."""
        key = hashlib.sha1(json.dumps([query, retriever, chunk_size, reranker]).encode()).hexdigest()
        if key in self._mem:
            return self._mem[key]
        if retriever == "bm25":
            cand = self.bm25(chunk_size).search(query, POOL)
        elif retriever == "dense":
            cand = self.dense(chunk_size).search(query, POOL)
        elif retriever == "hybrid":
            cand = rrf([self.bm25(chunk_size).search(query, POOL),
                        self.dense(chunk_size).search(query, POOL)], POOL)
        else:
            raise ValueError(retriever)

        if reranker == "cross-encoder" and cand:
            texts = self._texts(chunk_size)
            scores = self.reranker().predict([(query, texts[i]) for i, _ in cand],
                                             batch_size=32, show_progress_bar=False)
            order = np.argsort(-np.asarray(scores), kind="stable")
            ranked = [cand[j][0] for j in order]
        elif reranker == "none":
            ranked = [i for i, _ in cand]
        else:
            raise ValueError(reranker)

        ranked = ranked[:MAX_K]
        self._mem[key] = ranked
        if self._disk is None:
            self._disk_path.parent.mkdir(parents=True, exist_ok=True)
            self._disk = self._disk_path.open("a", encoding="utf-8")
        self._disk.write(json.dumps([key, ranked]) + "\n")
        self._disk.flush()
        return ranked
