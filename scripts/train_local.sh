#!/usr/bin/env bash
set -euo pipefail

# Stage 4: train the Qwen3-4B DSpark draft model on the local target cache.
#
# train.py spawns one process per visible GPU via torch.multiprocessing.spawn,
# but init_dist() still reads the multi-node env vars RANK/WORLD_SIZE/MASTER_*
# (RANK = node index, WORLD_SIZE = number of NODES). For a single node they are
# RANK=0, WORLD_SIZE=1; init_dist then derives the real world size as
# WORLD_SIZE * num_gpus. Launching train.py directly misses these -> KeyError:
# 'RANK'. This wrapper sets them.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PY=${PY:-/import/snvm-sc-podscratch4/reggiel/uv_env/dspark/bin/python}
config_path=${config_path:-config/dspark/dspark_qwen3_4b_local.py}
target_cache_path=${target_cache_path:-/import/snvm-sc-podscratch4/reggiel/ckpt/deepspec_runs/qwen3_4b_target_cache}

# deepspec lives at the repo root; train.py is run by path so add it to sys.path.
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME=${HF_HOME:-/import/snvm-sc-podscratch4/reggiel/huggingface}
unset TRANSFORMERS_CACHE

# 2-GPU box; one node.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export RANK=${RANK:-0}                 # node index
export WORLD_SIZE=${WORLD_SIZE:-1}     # number of nodes
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29500}

echo "Launching Stage 4 training:"
echo "  config=${config_path}"
echo "  target_cache=${target_cache_path}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}  RANK=${RANK} WORLD_SIZE=${WORLD_SIZE} MASTER=${MASTER_ADDR}:${MASTER_PORT}"

exec "${PY}" train.py \
    --config "${config_path}" \
    --opts "data.target_cache_path=${target_cache_path}" \
    "$@"
