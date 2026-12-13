import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs.generators import CachedGenerator, MockGenerator  # noqa: E402
from rhs.harness import Design, Harness  # noqa: E402
from rhs.metrics import parse_tagged, score_record  # noqa: E402
from rhs.pipeline import build_context, run_harness  # noqa: E402
from rhs.retrieval import RetrievalStack  # noqa: E402

CORPUS = [
    {"doc_id": "d0", "title": "Ada Lovelace", "text": "Ada Lovelace wrote the first program "
     "for the Analytical Engine designed by Charles Babbage in London. " * 5},
    {"doc_id": "d1", "title": "Alan Turing", "text": "Alan Turing proposed the Turing Test "
     "and worked at Bletchley Park during the war. " * 5},
    {"doc_id": "d2", "title": "Grace Hopper", "text": "Grace Hopper developed the first "
     "compiler and popularised the term debugging at Harvard University. " * 5},
]
QS = [
    {"qid": "q1", "question": "Who designed the Analytical Engine?", "answers": ["Charles Babbage"],
     "gold_titles": ["Ada Lovelace"]},
    {"qid": "q2", "question": "Where did the Turing Test author work during the war?",
     "answers": ["Bletchley Park"], "gold_titles": ["Alan Turing"]},
]


def test_design_dedups_and_counts():
    d = Design("factorial", {"top_k": [3, 5], "loop": ["single", "iterative"],
                             "max_steps": [2, 3]})
    hs = d.harnesses()
    # single-shot ignores max_steps: 2 (top_k) x (1 single + 2 iterative)
    assert len(hs) == 6
    assert len({h.id for h in hs}) == 6


def test_build_context_budget_and_order():
    chunks = [{"n_words": 10}] * 5
    assert build_context([0, 1, 2, 3], chunks, budget=25, order="desc") == [0, 1]
    assert build_context([0, 1, 2, 3], chunks, budget=25, order="asc") == [1, 0]
    assert build_context([0], [{"n_words": 99}], budget=10, order="desc") == [0]


def test_end_to_end_with_mock(tmp_path):
    stack = RetrievalStack(CORPUS, "toy", tmp_path)
    gen = CachedGenerator(MockGenerator("mock", skill=1), tmp_path)
    for h in [Harness(retriever="bm25", chunk_size=16, top_k=2),
              Harness(retriever="bm25", chunk_size=64, top_k=3, loop="iterative",
                      prompt="reasoning", context_order="asc")]:
        recs = run_harness(h, QS, stack, gen)
        assert len(recs) == 2
        for r, q in zip(recs, QS):
            s = score_record(r, q["answers"])
            assert set(s) >= {"strict:em", "tagged:acc"}
            assert r["n_ctx_chunks"] >= 1
    # second pass is served entirely from cache
    before = gen.misses
    run_harness(Harness(retriever="bm25", chunk_size=16, top_k=2), QS, stack, gen)
    assert gen.misses == before


def test_parser():
    assert parse_tagged("Because X.\nAnswer: **Charles Babbage**.") == "Charles Babbage"
    assert parse_tagged("Paris") == "Paris"
