#!/bin/bash
# Append configs to the running queue: wait for run_queue.sh and the weight download to end,
# then run each config, logging to the same queue_status.txt that progress.py reads.
# usage: setsid nohup bash scripts/run_queue_append.sh cfgA cfgB ... &
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 TRANSFORMERS_VERBOSITY=error
printf "%s\n" "$@" >> queue.txt
echo "7~9B 모델 실험은 기존 큐가 끝나면 자동으로 이어서 시작합니다." > queue_wait.txt
while pgrep -f "scripts/run_queue.sh" > /dev/null || pgrep -f "dl_large.py" > /dev/null; do sleep 30; done
rm -f queue_wait.txt
for c in "$@"; do
  mkdir -p "results/$c"
  echo "$c running $(date +%s)" >> queue_status.txt
  if .venv/bin/python -u scripts/run_experiment.py "configs/$c.json" > "results/$c/run.log" 2>&1; then
    echo "$c finished $(date +%s)" >> queue_status.txt
  else
    echo "$c failed $(date +%s)" >> queue_status.txt
  fi
done
