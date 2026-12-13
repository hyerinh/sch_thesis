"""Runs an experiment config: every model x every harness x every question.

Output: ``results/<name>/records.jsonl`` with one row per (model, harness, question)
holding the harness factors, raw output, retrieval diagnostics and all
parser:metric scores. Re-running the same config resumes where it stopped.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

from . import data, generators
from .harness import RUN_FACTORS, design_from_json
from .metrics import score_record
from .pipeline import run_harness
from .power import keep_awake, wait_for_ac
from .retrieval import RetrievalStack

ROOT = Path(__file__).resolve().parent.parent


def run(config_path: str | Path, only_models: list[str] | None = None) -> Path:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    keep_awake()
    out_dir = ROOT / "results" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    corpus, questions = data.load(cfg["dataset"], cfg.get("n_questions"), cfg.get("seed", 0))
    golds = {q["qid"]: q["answers"] for q in questions}
    harnesses = design_from_json(cfg["design"]).harnesses()
    harnesses.sort(key=lambda h: (h.retrieval_key, h.id))
    (out_dir / "harnesses.json").write_text(
        json.dumps({h.id: h.as_dict() for h in harnesses}, indent=2), encoding="utf-8")
    print(f"[{cfg['name']}] {len(questions)} questions x {len(harnesses)} harnesses "
          f"x {len(cfg['models'])} models; corpus {len(corpus)} docs")

    cache = ROOT / "cache"
    stack = RetrievalStack(corpus, cfg["dataset"], cache, device=cfg.get("retrieval_device"))
    # A separate generation-cache namespace forces fresh generations, e.g. to re-run
    # harnesses and measure the serving noise floor.
    gen_cache = cache / cfg["cache_namespace"] if cfg.get("cache_namespace") else cache
    # Warm the first-stage retrieval cache before any generator takes the GPU.
    for key in sorted({h.retrieval_key for h in harnesses}):
        t = time.time()
        for q in questions:
            stack.search(q["question"], *key)
        print(f"  retrieval {key}: {time.time() - t:.1f}s")

    rec_path = out_dir / "records.jsonl"
    done = set()
    if rec_path.exists():
        with rec_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["model"], r["harness"]))

    names = [(s.get("name") or s.get("model_id") or s.get("model")).split("/")[-1]
             for s in cfg["models"]]
    total = len(names) * len(harnesses)
    run_t0 = time.time()
    done_at_start = len(done)
    prog = {"name": cfg["name"], "n_models": len(names), "n_harness": len(harnesses),
            "n_questions": len(questions), "total": total, "status": "running"}

    def write_progress(**kw):
        prog.update(kw)
        n_done = len(done)
        new = n_done - done_at_start
        elapsed = time.time() - run_t0
        rate = elapsed / new if new else None
        prog.update(done=n_done, elapsed_s=round(elapsed),
                    sec_per_harness=round(rate, 1) if rate else None,
                    eta_s=round(rate * (total - n_done)) if rate else None,
                    updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        tmp = out_dir / "progress.json.tmp"
        tmp.write_text(json.dumps(prog, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out_dir / "progress.json")

    write_progress(model="(retrieval ready)")
    with rec_path.open("a", encoding="utf-8") as fout:
        for mi, spec in enumerate(cfg["models"], 1):
            inner = None
            name = names[mi - 1]
            if only_models and name not in only_models:
                continue
            todo = [h for h in harnesses if (name, h.id) not in done]
            if not todo:
                print(f"== {name}: complete")
                continue
            print(f"== {name}: {len(todo)} harnesses to run")
            write_progress(model=name, model_index=mi, last="(loading model)")
            inner = generators.build({**spec, "name": name})
            gen = generators.CachedGenerator(inner, gen_cache)
            t0 = time.time()
            for n, h in enumerate(todo, 1):
                if cfg.get("pause_on_battery", True):
                    wait_for_ac()
                t = time.time()
                recs = run_harness(h, questions, stack, gen)
                for r in recs:
                    row = {"model": name, "harness": h.id, **h.as_dict(), **r,
                           **score_record(r, golds[r["qid"]])}
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done.add((name, h.id))
                write_progress(model=name, model_index=mi, last=h.short(),
                               last_s=round(time.time() - t, 1))
                print(f"   [{n}/{len(todo)}] {h.short()}  {time.time() - t:.1f}s "
                      f"(cache hit {gen.hits}/{gen.hits + gen.misses})", flush=True)
            print(f"== {name}: done in {(time.time() - t0) / 60:.1f} min")
            inner.close()
            del gen, inner
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
    write_progress(status="finished", model="-", last="-")
    return out_dir


def load_records(out_dir: str | Path):
    import pandas as pd

    return pd.read_json(Path(out_dir) / "records.jsonl", lines=True)


__all__ = ["run", "load_records", "RUN_FACTORS"]
