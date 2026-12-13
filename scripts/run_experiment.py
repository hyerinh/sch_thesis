"""usage: python scripts/run_experiment.py configs/<name>.json [--models name1 name2]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rhs.runner import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    print(run(a.config, a.models))
