"""Merge runs that share a corpus and design but differ in models into one results dir.

usage: python scripts/merge_runs.py results/gpu_hotpotqa_all results/gpu_hotpotqa results/gpu_hotpotqa_large
"""
import json
import shutil
import sys
from pathlib import Path

out = Path(sys.argv[1])
ins = [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((ins[0] / "config.json").read_text(encoding="utf-8"))
cfg["name"] = out.name
cfg["merged_from"] = [p.name for p in ins]
cfg["models"] = [m for p in ins for m in json.loads((p / "config.json").read_text(encoding="utf-8"))["models"]]
(out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
shutil.copy(ins[0] / "harnesses.json", out / "harnesses.json")
n = 0
with open(out / "records.jsonl", "w", encoding="utf-8") as f:
    for p in ins:
        with open(p / "records.jsonl", encoding="utf-8") as g:
            for line in g:
                if line.strip():
                    f.write(line if line.endswith("\n") else line + "\n")
                    n += 1
print(f"wrote {n} records from {len(ins)} runs to {out}")
