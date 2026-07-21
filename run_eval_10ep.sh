#!/usr/bin/env bash
set -euo pipefail

# Stage 5 eval entrypoint for `sngpu ... -- "bash run_eval_10ep.sh"`.
# Evaluates the 10-epoch DSpark draft (step_1130) — NOT the 5ep step_565.
# eval.py only prints to stdout, so results live in the sngpu --output log.
# Full 9-benchmark eval is slow (arena-hard alone ~300K proposals); request a
# generous --time (>=6h) or it gets CANCELLED by the time limit mid-run.

cd /import/snvm-sc-podscratch4/reggiel/project/DeepSpec

CONDA_BASE=/import/snvm-sc-scratch1/bowenl/miniconda3/miniconda3
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
fi
conda activate /import/snvm-sc-podscratch4/reggiel/uv_env/dspark

# Hard-pin the 10-epoch checkpoint so it cannot fall back to step_565/step_latest.
export draft_name_or_path=/import/snvm-sc-podscratch4/reggiel/ckpt/deepspec_runs/checkpoints/deepspec/dspark_block7_qwen3_4b_10ep/step_1130

# eval.py only prints to stdout, so persist the full output to a results file in
# the repo (eval_results/), not just the transient sngpu --output log. Keep a
# timestamped copy so re-runs don't clobber earlier results.
RESULTS_DIR=/import/snvm-sc-podscratch4/reggiel/project/DeepSpec/eval_results
mkdir -p "${RESULTS_DIR}"
RESULTS_FILE="${RESULTS_DIR}/eval_10ep_step1130.log"

# stdbuf -oL keeps the tee'd file line-buffered so partial results survive a
# time-limit kill (the previous eval died mid-run and lost everything).
stdbuf -oL bash scripts/eval/eval.sh 2>&1 | tee "${RESULTS_FILE}"
echo "Eval output saved to: ${RESULTS_FILE}"
