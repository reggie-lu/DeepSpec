#!/usr/bin/env bash
set -uo pipefail

# vLLM replacement for launch_sglang_server.sh.
# SGLang 0.5.10 JIT-compiles CUDA kernels with -std=c++20, which needs nvcc>=12.0;
# this container only has CUDA 11.8, so every SGLang kernel fails. vLLM ships
# prebuilt cu128 kernels (no runtime nvcc), so it works here. The DeepSpec data
# client only needs an OpenAI-compatible /v1 endpoint, which vLLM provides.
#
# Serves Qwen3-4B on num_workers GPUs, one worker per GPU, ports 30000..N.

VLLM_PY=${VLLM_PY:-/import/snvm-sc-scratch1/bowenl/miniconda3/miniconda3/envs/reggie-vllm/bin/python}
model_path=/import/snvm-sc-podscratch4/reggiel/ckpt/Qwen3-4B
# Serve under the full model_path so the DeepSpec client's --model <path> (which
# it sends verbatim as the request "model" field) matches the served name.
served_name=${model_path}
num_workers=2
start_port=30000
host=0.0.0.0
dtype=bfloat16
gpu_mem_util=0.90
# vLLM enforces input_tokens + max_tokens <= max_model_len. The client requests
# --max-tokens 4096 (output), so max_model_len must exceed 4096 to leave room for
# the prompt. 8192 gives 4096 output + up to ~4096 prompt (data prompts are short).
max_model_len=8192
log_dir=logs/vllm_qwen3_4b
heartbeat_interval=300

# Keep HF cache off the quota-limited home volume.
export HF_HOME=${HF_HOME:-/import/snvm-sc-podscratch4/reggiel/huggingface}

mkdir -p "${log_dir}"

pids=()
ports=()

cleanup() {
    for pid in "${pids[@]:-}"; do
        kill -0 "${pid}" >/dev/null 2>&1 && kill "${pid}" >/dev/null 2>&1 || true
    done
    wait || true
}
trap cleanup INT TERM EXIT

for ((gpu_id = 0; gpu_id < num_workers; gpu_id++)); do
    port=$((start_port + gpu_id))
    log_file=${log_dir}/worker_gpu_${gpu_id}_port_${port}.log
    echo "Starting vllm worker gpu=${gpu_id} port=${port} log=${log_file}"
    CUDA_VISIBLE_DEVICES=${gpu_id} "${VLLM_PY}" -m vllm.entrypoints.openai.api_server \
        --model "${model_path}" \
        --served-model-name "${served_name}" \
        --host "${host}" \
        --port "${port}" \
        --dtype "${dtype}" \
        --gpu-memory-utilization "${gpu_mem_util}" \
        --max-model-len "${max_model_len}" \
        "$@" > "${log_file}" 2>&1 &
    pids+=("$!")
    ports+=("${port}")
done

echo "Workers launched:"
for ((gpu_id = 0; gpu_id < num_workers; gpu_id++)); do
    echo "  http://127.0.0.1:$((start_port + gpu_id))/v1  (ready when log shows 'Application startup complete')"
done
echo "Tail a log to watch readiness, e.g.:"
echo "  tail -n +1 -f ${log_dir}/worker_gpu_0_port_${start_port}.log"

# Simple liveness heartbeat until Ctrl-C.
while true; do
    sleep "${heartbeat_interval}"
    alive=0
    for pid in "${pids[@]}"; do kill -0 "${pid}" >/dev/null 2>&1 && alive=$((alive+1)); done
    echo "[heartbeat] alive_workers=${alive}/${#pids[@]}"
    [[ "${alive}" -eq 0 ]] && { echo "all workers died; see logs in ${log_dir}"; break; }
done
