#!/usr/bin/env bash
set -euo pipefail

# Requires SGLang to be installed separately (not in requirements.txt):
#   pip install "sglang[all]"
# See https://docs.sglang.ai/get_started/install.html for details.

model_path=/import/snvm-sc-podscratch4/reggiel/ckpt/Qwen3-4B
num_workers=2
start_port=30000
start_nccl_port=31000
host=0.0.0.0
dtype=bfloat16
mem_frac=0.9
log_dir=logs/sglang_qwen3_4b
heartbeat_interval=300

# SGLang 0.5.10 JIT-compiles CUDA kernels at runtime with -std=c++20, which
# needs an nvcc >= 12.0. The default /usr/local/cuda in this container is older
# and fails ("Value 'c++20' is not defined for option 'std'"). Point CUDA_HOME
# at a >=12.0 toolkit (matching torch's cuda 12.8 build) before launching, e.g.:
#   export CUDA_HOME=/usr/local/cuda-12.8   # whichever >=12.0 exists
# The block below auto-selects the newest /usr/local/cuda-12.* if present.
EXTRA_ARGS=${EXTRA_ARGS:-}

if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]] \
   || ! "${CUDA_HOME}/bin/nvcc" --version 2>/dev/null | grep -qE 'release 1[2-9]\.'; then
    for cand in $(ls -d /usr/local/cuda-1[2-9]* 2>/dev/null | sort -Vr); do
        if [[ -x "${cand}/bin/nvcc" ]]; then
            export CUDA_HOME="${cand}"
            break
        fi
    done
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    echo "Using CUDA_HOME=${CUDA_HOME} ($(${CUDA_HOME}/bin/nvcc --version 2>/dev/null | grep -oE 'release [0-9.]+'))"
else
    echo "WARNING: no CUDA >=12.0 toolkit found; SGLang JIT will fail on -std=c++20." >&2
fi

get_host_ip() {
    local host_ip=""

    if command -v hostname > /dev/null 2>&1; then
        host_ip=$(hostname -I 2> /dev/null | awk '{print $1}')
    fi

    if [[ -z "${host_ip}" ]] && command -v ip > /dev/null 2>&1; then
        host_ip=$(
            ip -4 route get 1.1.1.1 2> /dev/null | awk '
                /src/ {
                    for (i = 1; i <= NF; i++) {
                        if ($i == "src") {
                            print $(i + 1)
                            exit
                        }
                    }
                }
            '
        )
    fi

    if [[ -z "${host_ip}" ]]; then
        host_ip=127.0.0.1
    fi

    printf '%s\n' "${host_ip}"
}

mkdir -p "${log_dir}"

host_ip=$(get_host_ip)
pids=()
ports=()
nccl_ports=()
heartbeat_pid=""

print_heartbeat() {
    local timestamp alive_count status pid port nccl_port
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    alive_count=0

    echo "[${timestamp}] heartbeat"
    for ((idx = 0; idx < ${#pids[@]}; idx++)); do
        pid=${pids[$idx]}
        port=${ports[$idx]}
        nccl_port=${nccl_ports[$idx]}
        status=dead
        if kill -0 "${pid}" > /dev/null 2>&1; then
            status=alive
            alive_count=$((alive_count + 1))
        fi
        echo "  worker_index=${idx} pid=${pid} port=${port} nccl_port=${nccl_port} status=${status}"
    done
    echo "  alive_workers=${alive_count}/${#pids[@]}"
}

heartbeat_loop() {
    while true; do
        sleep "${heartbeat_interval}"
        print_heartbeat
    done
}

cleanup() {
    if [[ -n "${heartbeat_pid}" ]] && kill -0 "${heartbeat_pid}" > /dev/null 2>&1; then
        kill "${heartbeat_pid}" > /dev/null 2>&1 || true
    fi
    for pid in "${pids[@]:-}"; do
        if kill -0 "${pid}" > /dev/null 2>&1; then
            kill "${pid}" > /dev/null 2>&1 || true
        fi
    done
    wait || true
}

trap cleanup INT TERM EXIT

for ((gpu_id = 0; gpu_id < num_workers; gpu_id++)); do
    port=$((start_port + gpu_id))
    nccl_port=$((start_nccl_port + gpu_id))
    log_file=${log_dir}/worker_${host_ip}_gpu_${gpu_id}_port_${port}.log

    echo "Starting sglang worker ip=${host_ip} gpu=${gpu_id} port=${port} nccl_port=${nccl_port} log=${log_file}"
    CUDA_VISIBLE_DEVICES=${gpu_id} sglang serve \
        --model-path "${model_path}" \
        --host "${host}" \
        --port "${port}" \
        --nccl-port "${nccl_port}" \
        --dtype "${dtype}" \
        --mem-fraction-static "${mem_frac}" \
        ${EXTRA_ARGS} \
        "$@" > "${log_file}" 2>&1 &
    pids+=("$!")
    ports+=("${port}")
    nccl_ports+=("${nccl_port}")
done

echo "Workers launched:"
for ((gpu_id = 0; gpu_id < num_workers; gpu_id++)); do
    port=$((start_port + gpu_id))
    nccl_port=$((start_nccl_port + gpu_id))
    echo "  http://${host_ip}:${port} nccl_port=${nccl_port}"
done
echo "Heartbeat interval: ${heartbeat_interval}s"
print_heartbeat
heartbeat_loop &
heartbeat_pid=$!

wait "${pids[@]}"
