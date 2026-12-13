"""Re-apply the current parsers and metrics to stored outputs (no regeneration).

usage: python scripts/rescore.py results/<name>
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs import data  # noqa: E402
from rhs.metrics import score_record  # noqa: E402

if __name__ == "__main__":
    run = Path(sys.argv[1])
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    _, questions = data.load(cfg["dataset"])
    golds = {q["qid"]: q["answers"] for q in questions}
    src = run / "records.jsonl"
    backup = run / "records.before_rescore.jsonl"
    if not backup.exists():
        shutil.copy(src, backup)
    changed = n = 0
    out = []
    with backup.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            new = score_record(r, golds[r["qid"]])
            changed += any(r.get(k) != v for k, v in new.items())
            r.update(new)
            out.append(json.dumps(r, ensure_ascii=False))
            n += 1
    src.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"rescored {n} records, {changed} changed; backup at {backup.name}")
