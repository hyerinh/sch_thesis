#!/bin/bash
# final v2 analysis pipeline (laptop)
set -e
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
P=python
for k in hotpotqa prompt noise multihoprag; do $P scripts/merge_runs.py results/gpu_${k}_all results/gpu_${k} results/gpu_${k}_large; done
for n in gpu_hotpotqa_all gpu_multihoprag gpu_multihoprag_all gpu_hotpotqa_large; do $P scripts/analyze.py results/$n > results/$n/analysis_stdout.txt 2>&1; echo "analyzed $n"; done
$P scripts/prompt_controls.py results/gpu_hotpotqa_all results/gpu_prompt_all > results/gpu_hotpotqa_all/analysis/prompt_controls_stdout.txt 2>&1
$P scripts/engine_compare.py results/gpu_hotpotqa_all results/gpu_noise_all results/gpu_hotpotqa_all/analysis main rerun noise > /dev/null 2>&1
echo "prompt/noise done"
$P scripts/model_sets.py results/model_sets_hotpotqa results/gpu_hotpotqa results/gpu_hotpotqa_large > /dev/null 2>&1
$P scripts/model_sets.py results/model_sets_multihoprag results/gpu_multihoprag results/gpu_multihoprag_large > /dev/null 2>&1
echo "sets done"
$P scripts/make_tables.py results/gpu_multihoprag paper/v2/mh > /dev/null
$P scripts/make_tables.py results/gpu_hotpotqa_all paper/v2/all > /dev/null
$P scripts/paper_figures_v2.py main results/gpu_multihoprag --prefix mh_
$P scripts/paper_figures_v2.py main results/gpu_hotpotqa_all --prefix all_
$P scripts/paper_figures_v2.py prompt results/gpu_hotpotqa_all/analysis
$P scripts/paper_figures_v2.py scale results/model_sets_hotpotqa
$P scripts/paper_figures_v2.py recall results/gpu_hotpotqa results/gpu_multihoprag
echo "ALL DONE"
