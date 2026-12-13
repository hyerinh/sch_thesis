"""usage: python scripts/prepare_data.py hotpotqa|multihoprag [--n 500]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs.data import PREPARERS, read_jsonl  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(PREPARERS))
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    out = PREPARERS[a.dataset](n_questions=a.n)
    corpus = read_jsonl(out / "corpus.jsonl")
    qs = read_jsonl(out / "questions.jsonl")
    words = [len(d["text"].split()) for d in corpus]
    print(f"{a.dataset}: {len(qs)} questions, {len(corpus)} docs, "
          f"{sum(words) / len(words):.0f} words/doc (max {max(words)}) -> {out}")
