# Local launch mirrors the repo's node launcher, not standard torchrun
# semantics. eval.py spawns one worker per visible GPU by itself.
# Here RANK/WORLD_SIZE mean node_rank/node_count, so WORLD_SIZE=1 is a
# single-node local run; total GPU workers come from CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES=0,1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29500
export RANK=0
export WORLD_SIZE=1

# eval.py imports the `deepspec` package at the repo root; running it by path
# puts scripts/eval/ (not the repo root) on sys.path, so add the repo root.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME=${HF_HOME:-/import/snvm-sc-podscratch4/reggiel/huggingface}
cd "${REPO_ROOT}"

# Match this to the target model used by the draft checkpoint.
target_name_or_path=/import/snvm-sc-podscratch4/reggiel/ckpt/Qwen3-4B

# Our locally-trained draft (5 epochs). step_latest -> step_565. To eval the
# released draft instead, point this at .../ckpt/deepspec/dspark_block7_qwen3_4b/step_latest.
draft_name_or_path=${draft_name_or_path:-/import/snvm-sc-podscratch4/reggiel/ckpt/deepspec_runs/checkpoints/deepspec/dspark_block7_qwen3_4b/step_latest}

# Use the dspark env's interpreter directly (mirrors scripts/train_local.sh) so
# eval does not depend on which conda env is active. Bare `python` picks up conda
# base, which lacks numpy/transformers -> ModuleNotFoundError.
PY=${PY:-/import/snvm-sc-podscratch4/reggiel/uv_env/dspark/bin/python}
"${PY}" eval.py \
    --target_name_or_path ${target_name_or_path} \
    --draft_name_or_path ${draft_name_or_path}
