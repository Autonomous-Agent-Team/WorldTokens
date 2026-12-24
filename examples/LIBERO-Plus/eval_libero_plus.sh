#!/usr/bin/env bash
# ==============================================================================
# World Tokens :: LIBERO-Plus Zero-Shot Evaluation Launcher
#
# Evaluates a World Tokens LIBERO checkpoint zero-shot across the 7 perturbation
# dimensions of LIBERO-Plus (10,026 tasks total, or a subset via CATEGORIES).
# Supports multi-GPU sharding per category for fast parallel evaluation.
#
# Examples:
#   # Fast single-category reproduction (e.g., Camera Viewpoints, 1,599 tasks) on 8 GPUs:
#   CATEGORIES="Camera Viewpoints" SHARDS_PER_CATEGORY=8 \
#   CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
#   LIBERO_PLUS_HOME=/path/to/LIBERO-plus \
#   SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
#   bash examples/LIBERO-Plus/eval_libero_plus.sh
#
#   # Full 7-category zero-shot evaluation:
#   CKPT_PATH=checkpoints/WorldTokens-2B-LIBERO \
#   LIBERO_PLUS_HOME=/path/to/LIBERO-plus \
#   SIM_PYTHON=/path/to/conda/envs/libero/bin/python \
#   bash examples/LIBERO-Plus/eval_libero_plus.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

CKPT_PATH="${CKPT_PATH:-checkpoints/WorldTokens-2B-LIBERO}"
LIBERO_PLUS_HOME="${LIBERO_PLUS_HOME:-}"
SIM_PYTHON="${SIM_PYTHON:-python}"
SERVER_PYTHON="${SERVER_PYTHON:-python}"

SHARDS_PER_CATEGORY="${SHARDS_PER_CATEGORY:-1}"
SAVE_VIDEOS="${SAVE_VIDEOS:-true}"
EVAL_SEED="${EVAL_SEED:-7}"
SERVER_SEED="${SERVER_SEED:-42}"
BASE_PORT="${BASE_PORT:-15200}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/libero_plus}"
RENDER_GPUS_STR="${RENDER_GPUS:-}"   # Optional separate GPU list for MuJoCo EGL rendering
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

if [[ -z "${LIBERO_PLUS_HOME}" || ! -d "${LIBERO_PLUS_HOME}" ]]; then
    echo "ERROR: Please set LIBERO_PLUS_HOME to your local LIBERO-plus repository directory." >&2
    exit 1
fi
if [[ ! -e "${CKPT_PATH}" ]]; then
    echo "ERROR: Checkpoint not found at CKPT_PATH=${CKPT_PATH}" >&2
    exit 1
fi

if [[ ! "${SHARDS_PER_CATEGORY}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: SHARDS_PER_CATEGORY must be a positive integer." >&2
    exit 1
fi
# Validate names before using them as output directories or launching servers.
ALL_CATEGORIES="Background Textures|Camera Viewpoints|Language Instructions|Light Conditions|Objects Layout|Robot Initial States|Sensor Noise"
requested="${CATEGORIES:-${ALL_CATEGORIES}}"
IFS='|,' read -r -a CATEGORY_LIST <<< "${requested}"
seen="|"
for i in "${!CATEGORY_LIST[@]}"; do
    read -r category <<< "${CATEGORY_LIST[$i]}"  # Trim surrounding whitespace.
    if [[ "|${ALL_CATEGORIES}|" != *"|${category}|"* ]]; then
        echo "ERROR: Invalid LIBERO-Plus category '${category}'. Expected one of: ${ALL_CATEGORIES}" >&2
        exit 1
    fi
    if [[ "${seen}" == *"|${category}|"* ]]; then
        echo "ERROR: Duplicate LIBERO-Plus category '${category}'." >&2
        exit 1
    fi
    seen+="${category}|"
    CATEGORY_LIST[$i]="${category}"
done

export LIBERO_HOME="${LIBERO_PLUS_HOME}"
export LIBERO_CONFIG_PATH="${LIBERO_PLUS_HOME}/libero"
# Place LIBERO_PLUS_HOME ahead of any installed standard `libero` package, and include
# the lightweight scipy-backed skimage stub in case scikit-image is absent in the sim env.
export PYTHONPATH="${REPO_ROOT}:${LIBERO_PLUS_HOME}:${REPO_ROOT}/examples/LIBERO-Plus/stubs${PYTHONPATH:+:${PYTHONPATH}}"

# Ensure LIBERO-Plus path config and portable benchmark/__init__.py patch are in place.
if [[ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]]; then
    cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${LIBERO_PLUS_HOME}/libero/libero
bddl_files: ${LIBERO_PLUS_HOME}/libero/libero/bddl_files
init_states: ${LIBERO_PLUS_HOME}/libero/libero/init_files
datasets: ${LIBERO_PLUS_HOME}/libero/datasets
assets: ${LIBERO_PLUS_HOME}/libero/libero/assets
EOF
fi

BENCH_INIT="${LIBERO_PLUS_HOME}/libero/libero/benchmark/__init__.py"
if [[ -f "${BENCH_INIT}" ]] && ! grep -q "LIBERO_PLUS_TASK_CLASSIFICATION" "${BENCH_INIT}" 2>/dev/null; then
    cp "${BENCH_INIT}" "${BENCH_INIT}.bak"
    cp "${REPO_ROOT}/examples/LIBERO-Plus/libero_plus_init.py" "${BENCH_INIT}"
    echo "Patched ${BENCH_INIT} for portable task_classification.json resolution (backup at ${BENCH_INIT}.bak)."
fi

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

JOBS=()
for cat_name in "${CATEGORY_LIST[@]}"; do
    for (( shard=0; shard<SHARDS_PER_CATEGORY; shard++ )); do
        JOBS+=("${cat_name}|${shard}")
    done
done

TOTAL_JOBS="${#JOBS[@]}"
if (( TOTAL_JOBS == 0 )); then
    echo "ERROR: No evaluation jobs selected." >&2
    exit 1
fi
echo "==== Launching LIBERO-Plus evaluation: ${TOTAL_JOBS} job(s) across ${NUM_GPUS} GPU(s) [${GPU_LIST[*]}] ===="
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

        IFS='|' read -r category shard <<< "${JOBS[$k]}"
        cat_slug="${category// /_}"
        if (( SHARDS_PER_CATEGORY > 1 )); then
            job_dir="${OUTPUT_ROOT}/${cat_slug}/shard_${shard}"
        else
            job_dir="${OUTPUT_ROOT}/${cat_slug}"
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
        WAVE_JOBS+=("${gpu}|${render_gpu}|${port}|${category}|${shard}|${job_dir}")
    done

    for i in "${!SERVER_PIDS[@]}"; do
        wait_for_server "${WAVE_PORTS[$i]}" "${SERVER_PIDS[$i]}" "${WAVE_LOGS[$i]}"
    done

    for entry in "${WAVE_JOBS[@]}"; do
        IFS='|' read -r gpu render_gpu port category shard job_dir <<< "${entry}"
        video_flag="--args.save-videos"
        [[ "${SAVE_VIDEOS}" == "false" || "${SAVE_VIDEOS}" == "0" ]] && video_flag="--args.no-save-videos"
        echo "[eval-plus] category='${category}' shard=$((shard+1))/${SHARDS_PER_CATEGORY} server_gpu=${gpu} render_gpu=${render_gpu} port=${port}"
        (
            ulimit -c 0
            for attempt in 1 2 3 4 5 6 7 8 9 10; do
                CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID="${render_gpu}" "${SIM_PYTHON}" ./examples/LIBERO/eval_libero.py \
                    --args.pretrained-path "${CKPT_PATH}" \
                    --args.server-seed "${SERVER_SEED}" \
                    --args.host 127.0.0.1 \
                    --args.port "${port}" \
                    --args.task-suite-name libero_mix \
                    --args.category-value "${category}" \
                    --args.num-trials-per-task 1 \
                    --args.num-shards "${SHARDS_PER_CATEGORY}" \
                    --args.shard-id "${shard}" \
                    --args.video-out-path "${job_dir}" \
                    "${video_flag}" \
                    --args.seed "${EVAL_SEED}" >> "${job_dir}/eval.log" 2>&1 && exit 0
                if (( $? == 2 )); then
                    tail -n 10 "${job_dir}/eval.log" >&2
                    exit 2
                fi
                echo "[eval-plus retry] category='${category}' shard=${shard} attempt=${attempt} exited non-zero; resuming from progress.jsonl..." >&2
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
        echo "ERROR: One or more LIBERO-Plus shards failed. Check logs under ${OUTPUT_ROOT}." >&2
        exit 1
    fi

    job_idx="${wave_end}"
done

"${SERVER_PYTHON}" - "${OUTPUT_ROOT}" "${SHARDS_PER_CATEGORY}" "${CATEGORY_LIST[@]}" <<'PY'
import sys
from pathlib import Path

from examples.LIBERO.eval_results import shard_totals

root = Path(sys.argv[1])
num_shards = int(sys.argv[2])
categories = sys.argv[3:]

lines = ["\n==== LIBERO-Plus Zero-Shot Evaluation Summary ===="]
pooled_succ, pooled_tot = 0, 0
cat_rates = []
for category in categories:
    cat_dir = root / category.replace(" ", "_")
    succ, tot = shard_totals(cat_dir, num_shards)
    rate = 100.0 * succ / tot
    pooled_succ += succ
    pooled_tot += tot
    cat_rates.append(rate)
    lines.append(f"  {category:<22s} | {succ:4d}/{tot:4d} ({rate:6.2f}%)")

if len(cat_rates) > 1:
    pooled_rate = 100.0 * pooled_succ / pooled_tot
    macro_rate = sum(cat_rates) / len(cat_rates)
    lines.append(f"  {'Total (Weighted)':<22s} | {pooled_succ:4d}/{pooled_tot:4d} ({pooled_rate:6.2f}%)")
    mean_label = f"{len(cat_rates)}-Dim Unweighted Mean"
    lines.append(f"  {mean_label:<22s} | {macro_rate:6.2f}%")

report = "\n".join(lines) + "\n"
(root / "summary.txt").write_text(report, encoding="utf-8")
print(report)
PY
