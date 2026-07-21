#!/usr/bin/env bash
set -euo pipefail

# Stage 4 training entrypoint for `sngpu ... -- "bash run_10ep.sh"`.
# Trains the Qwen3-4B DSpark draft for 10 epochs on the local target cache.
#   - data.num_workers=0         : container /dev/shm is too small for DataLoader
#                                  workers (SIGBUS); load in the main process.
#   - train.num_train_epochs=10  : 10 epochs (~23h at ~1.22 min/step, 113 steps/ep = 1130 steps).
#   - exp_name=..._10ep          : fresh exp_name so this does NOT resume the 5-epoch
#                                  step_latest (dspark_block7_qwen3_4b/step_565).
# The final checkpoint is always saved (base_trainer calls save_and_eval_checkpoint()
# unconditionally after the epoch loop). Request >=25h wall time in sngpu --time.

cd /import/snvm-sc-podscratch4/reggiel/project/DeepSpec

# conda activate needs conda's shell function; source it first (works even when
# the base env is not pre-activated inside the sngpu container).
CONDA_BASE=/import/snvm-sc-scratch1/bowenl/miniconda3/miniconda3
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
fi
conda activate /import/snvm-sc-podscratch4/reggiel/uv_env/dspark

bash scripts/train_local.sh \
    --opts "data.num_workers=0" \
    --opts "train.num_train_epochs=10" \
    --opts "exp_name=dspark_block7_qwen3_4b_10ep"
