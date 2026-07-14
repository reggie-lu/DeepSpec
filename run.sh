#!/usr/bin/env bash
set -euo pipefail

# Stage 4 training entrypoint for `sngpu ... -- "bash run.sh"`.
# Trains the Qwen3-4B DSpark draft for 5 epochs on the local target cache.
#   - data.num_workers=0        : container /dev/shm is too small for DataLoader
#                                 workers (SIGBUS); load in the main process.
#   - train.num_train_epochs=5  : 5 epochs (~11.5h at ~1.22 min/step, 113 steps/ep).
# Only the final checkpoint is saved (checkpointing_steps default 3000 > 565 steps),
# which is what we want here. Request >=13h wall time in sngpu --time to be safe.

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
    --opts "train.num_train_epochs=5"
