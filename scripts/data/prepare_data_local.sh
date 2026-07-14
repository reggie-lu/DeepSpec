#!/usr/bin/env bash
set -euo pipefail

# Local, subset-limited data prep for the Qwen3-4B DSpark draft.
#   - target model: local download (no HF fetch)
#   - dataset capped via --sample-size so the Stage-3 target cache fits on disk
#   - all outputs live on podscratch4, not on the small home volume
#
# Full open-perfectblend is 1,420,909 rows -> ~38 TB target cache (5 layers,
# ~5.35 MB per row*layer). The podscratch4 quota is 6.65 TB hard with ~4.3 TB
# already used, so the cache must fit in ~1.8 TB.
# SAMPLE_SIZE=63000 (rows BEFORE the 95/5 split) -> ~60K train, 5 layers kept
# -> ~1.6 TB cache, leaving margin under the ~2.3 TB quota headroom.
#
# Run Stages 1 and 3 with this script; Stage 2 needs SGLang running separately
# (see launch_sglang_server.sh). Stages 2 and 3 REQUIRE GPUs.

CKPT_ROOT=/import/snvm-sc-podscratch4/reggiel/ckpt
model_path=${CKPT_ROOT}/Qwen3-4B
config_path=config/dspark/dspark_qwen3_4b_local.py

# Use the dspark uv env (has datasets/transformers/openai). Override with PY=...
PY=${PY:-/import/snvm-sc-podscratch4/reggiel/uv_env/dspark/bin/python}

SAMPLE_SIZE=${SAMPLE_SIZE:-63000}

dataset_name=mlabonne/open-perfectblend
test_size=0.05

DATA_ROOT=${CKPT_ROOT}/deepspec_runs/data
train_split_path=${DATA_ROOT}/train_datasets/perfectblend_train.jsonl
eval_data_dir=${DATA_ROOT}/eval_datasets
train_data_path=${DATA_ROOT}/train_datasets/qwen3_4b/perfectblend_train_regen.jsonl
cache_dir=${CKPT_ROOT}/deepspec_runs/qwen3_4b_target_cache

server_host=127.0.0.1
num_workers=2
start_port=30000
concurrency=32
temperature=0.7
top_p=0.8
top_k=20
min_p=0
max_tokens=4096

# Keep the HF datasets/hub cache on podscratch4; the home volume has a per-user
# quota that the ~38 GB open-perfectblend Arrow cache overruns.
export HF_HOME=${HF_HOME:-/import/snvm-sc-podscratch4/reggiel/huggingface}
unset TRANSFORMERS_CACHE

# The `deepspec` package lives at the repo root. Running scripts/data/*.py by path
# puts scripts/data/ (not the repo root) on sys.path, so add the repo root here.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# This box has 2 GPUs; default to both (was 0..7 upstream).
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29500}
export RANK=${RANK:-0}
export WORLD_SIZE=${WORLD_SIZE:-1}

server_addresses=()
for ((worker_id = 0; worker_id < num_workers; worker_id++)); do
    server_addresses+=("${server_host}:$((start_port + worker_id))")
done

STAGE=${1:-all}

mkdir -p "${DATA_ROOT}/train_datasets/qwen3_4b" "${eval_data_dir}"

run_stage1() {
    echo "Step 1/3: downloading + splitting ${dataset_name} (sample-size=${SAMPLE_SIZE}) [CPU]"
    "${PY}" scripts/data/download_and_split.py \
        --dataset-name "${dataset_name}" \
        --sample-size "${SAMPLE_SIZE}" \
        --test-size "${test_size}" \
        --train-output-path "${train_split_path}" \
        --test-output-dir "${eval_data_dir}" \
        --skip-existing
}

run_stage2() {
    echo "Step 2/3: regenerating answers with local Qwen3-4B -> ${train_data_path} [GPU]"
    echo "  Start the server first in another terminal: bash scripts/data/launch_vllm_server.sh"
    echo "  (SGLang fails on CUDA 11.8; vLLM ships prebuilt cu128 kernels. Wait for"
    echo "   'Application startup complete' in the worker logs before running this.)"
    "${PY}" scripts/data/generate_train_data.py \
        --model "${model_path}" \
        --server-address "${server_addresses[@]}" \
        --concurrency "${concurrency}" \
        --temperature "${temperature}" \
        --top-p "${top_p}" \
        --top-k "${top_k}" \
        --min-p "${min_p}" \
        --max-tokens "${max_tokens}" \
        --disable-thinking \
        --resume \
        --input-file-path "${train_split_path}" \
        --output-file-path "${train_data_path}"
}

run_stage3() {
    echo "Step 3/3: preparing target cache -> ${cache_dir} [GPU, ~1.6 TB for ~59K rows]"
    echo "  Stop the vLLM server first to free the GPUs (pkill -f vllm.entrypoints.openai.api_server)."
    "${PY}" scripts/data/prepare_target_cache.py \
        --config "${config_path}" \
        --train-data-path "${train_data_path}" \
        --output-dir "${cache_dir}" \
        --local-batch-size 16
}

case "${STAGE}" in
    1) run_stage1 ;;
    2) run_stage2 ;;
    3) run_stage3 ;;
    all) run_stage1; run_stage2; run_stage3 ;;
    *) echo "usage: $0 [1|2|3|all]"; exit 1 ;;
esac

echo "Done: stage=${STAGE}"
