#!/usr/bin/env bash
# ==============================================================================
# World Tokens :: Standard LIBERO Evaluation Launcher
#
# Evaluates a World Tokens LIBERO checkpoint across the 4 standard LIBERO suites
# (or a custom subset via SUITES) with automatic policy-server lifecycle management
# and optional multi-GPU task sharding.
#
# Examples:
#   # Evaluate all 4 suites on GPUs 0..3 (seed 121, 50 trials/task = 500 episodes/suite):
#   CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
#   LIBERO_HOME=/path/to/LIBERO \
#   SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
#   bash examples/LIBERO/eval_libero.sh
#
#   # Fast single-suite LIBERO-Long (`libero_10`) reproduction across 5 GPUs:
#   SUITES="libero_10" SHARDS_PER_SUITE=5 GPUS="0 1 2 3 4" \
#   CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
#   LIBERO_HOME=/path/to/LIBERO \
#   SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
#   bash examples/LIBERO/eval_libero.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# ---- Configurable parameters (override via environment variables) ----
CKPT_PATH="${CKPT_PATH:-checkpoints/WorldTokens-2B-LIBERO}"
LIBERO_HOME="${LIBERO_HOME:-}"
SIM_PYTHON="${SIM_PYTHON:-python}"
SERVER_PYTHON="${SERVER_PYTHON:-python}"

SUITES_STR="${SUITES:-libero_spatial libero_object libero_goal libero_10}"
SEEDS_STR="${SEEDS:-121}"
NUM_TRIALS="${NUM_TRIALS:-50}"
SHARDS_PER_SUITE="${SHARDS_PER_SUITE:-1}"
SAVE_VIDEOS="${SAVE_VIDEOS:-true}"
SERVER_SEED="${SERVER_SEED:-42}"
BASE_PORT="${BASE_PORT:-15100}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/libero}"
RENDER_GPUS_STR="${RENDER_GPUS:-}"   # Optional separate GPU list for MuJoCo EGL rendering (e.g. RENDER_GPUS="4 5 6 7")
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

if [[ -z "${LIBERO_HOME}" || ! -d "${LIBERO_HOME}" ]]; then
    echo "ERROR: Please set LIBERO_HOME to your local LIBERO repository directory." >&2
    exit 1
fi
if [[ ! -e "${CKPT_PATH}" ]]; then
    echo "ERROR: Checkpoint not found at CKPT_PATH=${CKPT_PATH}" >&2
    exit 1
fi

if [[ ! "${SHARDS_PER_SUITE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: SHARDS_PER_SUITE must be a positive integer." >&2
    exit 1
fi

export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export PYTHONPATH="${REPO_ROOT}:${LIBERO_HOME}${PYTHONPATH:+:${PYTHONPATH}}"

# Auto-generate LIBERO's path config if absent so first-time headless runs never
# block or fail with EOFError on LIBERO's interactive first-import prompt.
if [[ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]]; then
    mkdir -p "${LIBERO_CONFIG_PATH}"
    cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${LIBERO_HOME}/libero/libero
bddl_files: ${LIBERO_HOME}/libero/libero/bddl_files
init_states: ${LIBERO_HOME}/libero/libero/init_files
datasets: ${LIBERO_HOME}/libero/datasets
assets: ${LIBERO_HOME}/libero/libero/assets
EOF
fi

# Auto-detect available GPUs if GPUS is not explicitly set.
if [[ -n "${GPUS:-}" ]]; then
    read -r -a GPU_LIST <<< "${GPUS}"
elif [[ -v CUDA_VISIBLE_DEVICES ]]; then
    read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES//,/ }"
    [[ "${GPU_LIST[0]:-}" != -1 ]] || GPU_LIST=()
else
    mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi
NUM_GPUS="${#GPU_LIST[@]}"
if (( NUM_GPUS == 0 )); then
    echo "ERROR: No CUDA GPUs detected." >&2
    exit 1
fi

if [[ -n "${RENDER_GPUS_STR}" ]]; then
    read -r -a RENDER_GPU_LIST <<< "${RENDER_GPUS_STR}"
else
    RENDER_GPU_LIST=("${GPU_LIST[@]}")
fi
NUM_RENDER_GPUS="${#RENDER_GPU_LIST[@]}"

read -r -a SUITE_LIST <<< "${SUITES_STR}"
read -r -a SEED_LIST <<< "${SEEDS_STR}"

SERVER_PIDS=()
CLIENT_PIDS=()
cleanup() {
    for pid in "${CLIENT_PIDS[@]:-}" "${SERVER_PIDS[@]:-}"; do
        [[ -n "${pid}" ]] && kill -TERM "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

wait_for_server() {
    local port="$1" pid="$2" log_file="$3"
    local elapsed=0
    while (( elapsed < 600 )); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "ERROR: Policy server on port ${port} exited prematurely. Tail of ${log_file}:" >&2
            tail -n 30 "${log_file}" >&2 || true
            return 1
        fi
        if grep -q "server listening" "${log_file}" 2>/dev/null; then
            return 0
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    echo "ERROR: Timed out waiting for policy server on port ${port} (${log_file})." >&2
    return 1
}

# Build list of (seed, suite, shard_id) jobs and run in waves of NUM_GPUS.
JOBS=()
declare -A seen=()
for seed in "${SEED_LIST[@]}"; do
    for suite in "${SUITE_LIST[@]}"; do
        if [[ -n "${seen[${seed}:${suite}]:-}" ]]; then
            echo "ERROR: Duplicate suite/seed pair ${suite}/${seed}." >&2
            exit 1
        fi
        seen[${seed}:${suite}]=1
        for (( shard=0; shard<SHARDS_PER_SUITE; shard++ )); do
            JOBS+=("${seed}:${suite}:${shard}")
        done
    done
done

TOTAL_JOBS="${#JOBS[@]}"
if (( TOTAL_JOBS == 0 )); then
    echo "ERROR: No evaluation jobs selected." >&2
    exit 1
fi
echo "==== Launching LIBERO evaluation: ${TOTAL_JOBS} job(s) across ${NUM_GPUS} GPU(s) [${GPU_LIST[*]}] ===="
mkdir -p "${OUTPUT_ROOT}"

job_idx=0
port_cursor="${BASE_PORT}"

while (( job_idx < TOTAL_JOBS )); do
    wave_end=$(( job_idx + NUM_GPUS ))
    (( wave_end > TOTAL_JOBS )) && wave_end="${TOTAL_JOBS}"

    SERVER_PIDS=()
    CLIENT_PIDS=()
    WAVE_PORTS=()
    WAVE_LOGS=()
    WAVE_JOBS=()

    for (( k=job_idx; k<wave_end; k++ )); do
        slot=$((k - job_idx))
        gpu="${GPU_LIST[$slot]}"
        render_gpu="${RENDER_GPU_LIST[$((slot % NUM_RENDER_GPUS))]}"
        port="${port_cursor}"
        port_cursor=$((port_cursor + 1))

        IFS=':' read -r seed suite shard <<< "${JOBS[$k]}"
        if (( SHARDS_PER_SUITE > 1 )); then
            job_dir="${OUTPUT_ROOT}/${suite}/seed_${seed}/shard_${shard}"
        else
            job_dir="${OUTPUT_ROOT}/${suite}/seed_${seed}"
        fi
        mkdir -p "${job_dir}"

        CUDA_VISIBLE_DEVICES="${gpu}" "${SERVER_PYTHON}" ./deployment/model_server/server_policy.py \
            --ckpt_path "${CKPT_PATH}" \
            --host 127.0.0.1 \
            --port "${port}" \
            --use_bf16 \
            --cuda 0 \
            --seed "${SERVER_SEED}" > "${job_dir}/server.log" 2>&1 &
        SERVER_PIDS+=("$!")
        WAVE_PORTS+=("${port}")
        WAVE_LOGS+=("${job_dir}/server.log")
        WAVE_JOBS+=("${gpu}:${render_gpu}:${port}:${seed}:${suite}:${shard}:${job_dir}")
    done

    for i in "${!SERVER_PIDS[@]}"; do
        wait_for_server "${WAVE_PORTS[$i]}" "${SERVER_PIDS[$i]}" "${WAVE_LOGS[$i]}"
    done

    for entry in "${WAVE_JOBS[@]}"; do
        IFS=':' read -r gpu render_gpu port seed suite shard job_dir <<< "${entry}"
        video_flag="--args.save-videos"
        [[ "${SAVE_VIDEOS}" == "false" || "${SAVE_VIDEOS}" == "0" ]] && video_flag="--args.no-save-videos"
        echo "[eval] suite=${suite} seed=${seed} shard=$((shard+1))/${SHARDS_PER_SUITE} server_gpu=${gpu} render_gpu=${render_gpu} port=${port}"
        (
            ulimit -c 0
            for attempt in 1 2 3 4 5; do
                CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID="${render_gpu}" "${SIM_PYTHON}" ./examples/LIBERO/eval_libero.py \
                    --args.pretrained-path "${CKPT_PATH}" \
                    --args.server-seed "${SERVER_SEED}" \
                    --args.host 127.0.0.1 \
                    --args.port "${port}" \
                    --args.task-suite-name "${suite}" \
                    --args.num-trials-per-task "${NUM_TRIALS}" \
                    --args.num-shards "${SHARDS_PER_SUITE}" \
                    --args.shard-id "${shard}" \
                    --args.video-out-path "${job_dir}" \
                    "${video_flag}" \
                    --args.seed "${seed}" >> "${job_dir}/eval.log" 2>&1 && exit 0
                if (( $? == 2 )); then
                    tail -n 10 "${job_dir}/eval.log" >&2
                    exit 2
                fi
                echo "[eval retry] suite=${suite} shard=${shard} attempt=${attempt} exited non-zero; resuming from progress.jsonl..." >&2
                sleep 2
            done
            exit 1
        ) &
        CLIENT_PIDS+=("$!")
    done

    wave_failed=0
    for pid in "${CLIENT_PIDS[@]}"; do
        wait "${pid}" || wave_failed=1
    done
    CLIENT_PIDS=()

    for pid in "${SERVER_PIDS[@]}"; do
        kill -TERM "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    SERVER_PIDS=()

    if (( wave_failed != 0 )); then
        echo "ERROR: One or more evaluation shards failed. Check eval.log under ${OUTPUT_ROOT}." >&2
        exit 1
    fi

    job_idx="${wave_end}"
done

"${SERVER_PYTHON}" - "${OUTPUT_ROOT}" "${SUITES_STR}" "${SEEDS_STR}" "${SHARDS_PER_SUITE}" <<'PY'
import sys
from pathlib import Path

from examples.LIBERO.eval_results import shard_totals

root = Path(sys.argv[1])
suites = sys.argv[2].split()
seeds = sys.argv[3].split()
num_shards = int(sys.argv[4])

lines = ["\n==== LIBERO Evaluation Summary ===="]
suite_rates = []
for suite in suites:
    succ, tot = 0, 0
    for seed in seeds:
        seed_dir = root / suite / f"seed_{seed}"
        seed_succ, seed_tot = shard_totals(seed_dir, num_shards)
        succ += seed_succ
        tot += seed_tot
    rate = 100.0 * succ / tot
    suite_rates.append(rate)
    lines.append(f"  {suite:<16s} | {succ:4d}/{tot:4d} ({rate:6.2f}%)")

if len(suite_rates) > 1:
    lines.append(f"  {'Suite Mean':<16s} | {sum(suite_rates)/len(suite_rates):6.2f}%")

report = "\n".join(lines) + "\n"
(root / "summary.txt").write_text(report, encoding="utf-8")
print(report)
PY
