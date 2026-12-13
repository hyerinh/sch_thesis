#!/bin/bash
# Run experiment configs one after another on the GPU server, detached from SSH.
# usage: nohup bash scripts/run_queue.sh gpu_hotpotqa gpu_multihoprag gpu_noise &
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TRANSFORMERS_VERBOSITY=error
printf "%s\n" "$@" > queue.txt
: > queue_status.txt
for c in "$@"; do
  mkdir -p "results/$c"
  echo "$c running $(date +%s)" >> queue_status.txt
  if .venv/bin/python -u scripts/run_experiment.py "configs/$c.json" > "results/$c/run.log" 2>&1; then
    echo "$c finished $(date +%s)" >> queue_status.txt
  else
    echo "$c failed $(date +%s)" >> queue_status.txt
  fi
done
