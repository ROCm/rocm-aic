#!/bin/bash
# No partition is pinned here: submit with --partition="${AIC_SPUR_PARTITION}".
#SBATCH --constraint=
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --job-name=aic-ext-hit-test

# -E inherit ERR trap in functions and subshells,
# -e exit the script upon commands failing,
# -u to error if the script ever references a variable that is unset,
# -o pipefail to error if any stage of a pipeline fails.
set -Eeuo pipefail
# errexit exits without saying where; report it.  Only the line number and
# function call stack are printed, never the command text, which can carry
# secret values.
_on_err() {
    # set -E carries this trap into $(...), where errexit is off.
    [[ $- == *e* ]] || return 0
    # || : so a failed write cannot replace the exit status.
    printf '%s: command failed (exit %s, pipeline status %s) at line %s%s\n' \
        'ext-hit-test.sbatch' "$1" "$2" "$3" "${4:+ in ${4// / <- }}" >&2 || :
}
trap '_on_err "$?" "${PIPESTATUS[*]}" "$LINENO" "${FUNCNAME[*]-}"' ERR
export PATH="/usr/local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

LOGDIR="${REPO}/logs/ext-hit-test-${SLURM_JOB_ID:-manual}"
mkdir -p "${LOGDIR}"
exec > >(tee -a "${LOGDIR}/sbatch.log") 2>&1

NODE=$(hostname)
echo "=== ext-hit diagnostic job ${SLURM_JOB_ID:-manual} on ${NODE} ==="
date

# --- Config ---
AIC_SHARED_NFS="${AIC_SHARED_NFS:-/shared_nfs}"
_aic_tag="$(bash "${REPO}/docker/scripts/aic-image-tag.sh" 2>/dev/null || true)"
AIC_IMAGE="${AIC_IMAGE:-${AIC_IMAGE_NAME:-rocm-aic}:${_aic_tag:-latest}}"
AIC_IMAGE_DIR="${AIC_IMAGE_DIR:-${AIC_SHARED_NFS}/rocm-aic/images}"
HF_HOME="${HF_HOME:-${AIC_SHARED_NFS}/huggingface}"
NVME_DATA="${NVME_DATA:-/mnt/m2m_nobackup/aic-cliff-exthit/nvme}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LMCACHE_PORT="${LMCACHE_PORT:-6555}"
VLLM_PORT="${VLLM_PORT:-8000}"
_slot="${LMCACHE_NIXL_POSIX_SLOT_SIZE:-$(bash "${REPO}/docker/scripts/aic-compose-default.sh" LMCACHE_NIXL_POSIX_SLOT_SIZE)}"

# --- GPU visibility ---
export AIC_SPUR_CLUSTER="${AIC_SPUR_CLUSTER:-1}"
# shellcheck source=monitoring/monitoring-lib.sh
source "${REPO}/monitoring/monitoring-lib.sh"
aic_resolve_gpu_visibility \
    || { echo "ERROR: could not resolve the GPU allocation (refusing to default to GPU 0)" >&2; exit 1; }

# --- Load image ---
echo "--- Loading image ---"
# Fetch the build's image even when its tag is already here: the tag comes from
# the version pins, not the commit, so it can name an older build on this node.
# An image already here is used as is only when there is no build artifact.
# shellcheck source=.slurm/image-dist-lib.sh
source "${REPO}/.slurm/image-dist-lib.sh"
if _img_art="$(aic_image_artifact "${AIC_IMAGE_DIR}" "$(aic_image_stem "${AIC_IMAGE}")-*")"; then
    echo "Fetching from ${_img_art}..."
    aic_image_fetch ext-hit-test "${AIC_IMAGE}" "${_img_art}"
elif ! docker image inspect "${AIC_IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: ${AIC_IMAGE} is not on this node and ${AIC_IMAGE_DIR} has no build artifact for it"
    exit 1
fi
echo "Image ready: ${AIC_IMAGE}"

# --- Prep dirs ---
mkdir -p "${NVME_DATA}/lmcache" "${LOGDIR}"

# Named like the compose stack's, under this job's AIC_STACK.
LMCACHE_C="${AIC_STACK}-lmcache"
VLLM_C="${AIC_STACK}-vllm-gpu0"

# --- Cleanup stale containers ---
docker rm -f "${LMCACHE_C}" "${VLLM_C}" 2>/dev/null || true

# --- aic bridge ---
# The stack's network, which compose creates when the stack runs; create it
# here if not.
docker network inspect "${AIC_STACK}" >/dev/null 2>&1 || docker network create "${AIC_STACK}" >/dev/null

# --- Start lmcache ---
# vLLM joins this netns below (the @hsa<pid> IPC socket is per network namespace),
# so it answers on lmcache's aic-vllm alias.  Nothing is published to the host.
echo "--- Starting lmcache (L1=1GB, pool=4096, POSIX) ---"
docker run -d --name "${LMCACHE_C}" \
    --network "${AIC_STACK}" --network-alias aic-lmcache --network-alias aic-vllm \
    --ipc shareable \
    --device /dev/kfd --device /dev/dri \
    --ulimit nofile=1048576:1048576 \
    -v "${NVME_DATA}:/data/nvme" \
    -e ROCR_VISIBLE_DEVICES="${AIC_ROCR_VISIBLE}" \
    -e HIP_VISIBLE_DEVICES="${AIC_HIP_VISIBLE}" \
    -e CUDA_VISIBLE_DEVICES="${AIC_HIP_VISIBLE}" \
    -e PYTHONUNBUFFERED=1 \
    --entrypoint /bin/bash \
    "${AIC_IMAGE}" \
    -c "exec lmcache server \
        --transport grpc \
        --host 0.0.0.0 \
        --port ${LMCACHE_PORT} \
        --l1-size-gb 1 \
        --eviction-policy LRU \
        --max-gpu-workers 1 \
        --worker-reap-timeout-seconds 3600 \
        --l2-prefetch-max-in-flight 32 \
        --l2-adapter '{\"type\":\"nixl_store\",\"backend\":\"POSIX\",\"backend_params\":{\"file_path\":\"/data/nvme/lmcache\",\"use_direct_io\":\"false\",\"file_size\":\"${_slot}\"},\"pool_size\":4096}'"

# Stream lmcache logs immediately
docker logs -f --timestamps "${LMCACHE_C}" > "${LOGDIR}/lmcache.log" 2>&1 &
LMCACHE_LOG_PID=$!
echo "lmcache log streaming -> ${LOGDIR}/lmcache.log"

# Wait for lmcache ready
# LMCache gRPC on LMCACHE_PORT, HTTP metrics on 8080 (probed from inside the
# container, which is how the rest of the repo probes readiness)
LMCACHE_HTTP_PORT=8080
echo "Waiting for lmcache HTTP on :${LMCACHE_HTTP_PORT}..."
for i in $(seq 1 120); do
    if aic_probe "${LMCACHE_C}" "${LMCACHE_HTTP_PORT}" /metrics; then
        echo "lmcache ready (${i}s)"; break
    fi
    [[ $i -eq 120 ]] && { echo "ERROR: lmcache never ready"; tail -30 "${LOGDIR}/lmcache.log"; exit 1; }
    sleep 1
done

# --- Start vLLM with DEBUG logging ---
echo "--- Starting vLLM (VLLM_LOGGING_LEVEL=DEBUG) ---"
KV_TRANSFER="{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.server_urls\":[\"grpc://localhost:${LMCACHE_PORT}\"],\"lmcache.mp.use_vmm_api\":false}}"

# In lmcache's namespaces for HIP IPC, as compose's vllm service is; so it is on
# the aic bridge too, as aic-vllm, and reaches lmcache on localhost.
docker run -d --name "${VLLM_C}" \
    --network "container:${LMCACHE_C}" \
    --pid "container:${LMCACHE_C}" \
    --ipc "container:${LMCACHE_C}" \
    --device /dev/kfd --device /dev/dri \
    -v "${HF_HOME}:/hf" \
    -e ROCR_VISIBLE_DEVICES="${AIC_ROCR_VISIBLE}" \
    -e HIP_VISIBLE_DEVICES="${AIC_HIP_VISIBLE}" \
    -e CUDA_VISIBLE_DEVICES="${AIC_HIP_VISIBLE}" \
    -e HF_HOME=/hf \
    -e HF_HUB_CACHE=/hf/hub \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_LOGGING_LEVEL=DEBUG \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False \
    -e PYTORCH_ALLOC_CONF=expandable_segments:False \
    -e VLLM_TARGET_DEVICE=rocm \
    -e AMDGCN_USE_BUFFER_OPS=0 \
    "${AIC_IMAGE}" \
    --model "${VLLM_MODEL}" \
    --host 0.0.0.0 --port ${VLLM_PORT} \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.40 \
    --max-model-len 32768 \
    --max-num-batched-tokens 4096 \
    --kv-transfer-config "${KV_TRANSFER}"

# Stream vLLM logs IMMEDIATELY
docker logs -f --timestamps "${VLLM_C}" > "${LOGDIR}/vllm.log" 2>&1 &
VLLM_LOG_PID=$!
echo "vLLM log streaming -> ${LOGDIR}/vllm.log"

# --- Wait for vLLM, print log tail every 60s ---
echo "Waiting for vLLM on :${VLLM_PORT} (up to 1200s)..."
VLLM_READY=0
for i in $(seq 1 240); do
    if aic_probe "${VLLM_C}" "${VLLM_PORT}" /health; then
        VLLM_READY=1
        echo "vLLM READY after $((i*5))s"
        break
    fi
    if (( i % 12 == 0 )); then
        echo "--- vLLM log tail at $((i*5))s ---"
        tail -5 "${LOGDIR}/vllm.log" 2>/dev/null || true
        echo "---"
    fi
    sleep 5
done

if [[ ${VLLM_READY} -eq 0 ]]; then
    echo "ERROR: vLLM never became ready after 1200s"
    echo "=== Last 100 lines of vllm.log ==="
    tail -100 "${LOGDIR}/vllm.log"
    echo "=== Last 30 lines of lmcache.log ==="
    tail -30 "${LOGDIR}/lmcache.log"
    kill ${LMCACHE_LOG_PID} ${VLLM_LOG_PID} 2>/dev/null || true
    docker rm -f "${LMCACHE_C}" "${VLLM_C}" 2>/dev/null || true
    aic_release_network
    exit 1
fi

echo "=== Stack ready — running cliff: warmup-at-each-c + 1 timed iter ==="
# --warmup-at-each-c: warms c=1 first, then runs 1 timed iter at c=1
# This is the standard per_client flow — same as the real cliff run
# The client is not the server: it joins the bridge, where vLLM (inside
# lmcache's netns, above) answers to lmcache's aic-vllm alias.
docker run --rm --network "${AIC_STACK}" \
    -v "${REPO}:/work" -w /work \
    -v "${HF_HOME}:/hf" \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    --entrypoint python3 "${AIC_IMAGE}" \
    benchmarks/run_cliff.py \
        --endpoint "http://aic-vllm:${VLLM_PORT}" \
        --model "${VLLM_MODEL}" \
        --arm kvd_v2 --isl 20000 --shared-prefix-tokens 18000 \
        --concurrencies 1 --iters 1 --warmup-at-each-c \
        --post-warmup-sleep-s 10 \
        --prefix-mode per_client --out "${LOGDIR}/results.csv" 2>&1 | tee "${LOGDIR}/cliff.log"

echo "--- Metrics snapshot AFTER timed iter ---"
# From the bridge, as the cliff client above reached it.
AIC_FETCH_IMAGE="${AIC_IMAGE}" aic_fetch "http://aic-vllm:${VLLM_PORT}/metrics" \
    | grep -E "external_prefix_cache|prefix_cache|connector" \
    | tee "${LOGDIR}/metrics_after.txt"

echo "=== KEY RESULTS ==="
echo "--- ext_hit counters (final values) ---"
python3 -c "
import re
r = {}
try:
    for l in open('${LOGDIR}/metrics_after.txt'):
        m = re.match(r'^([^\s{]+)[^\s]* ([\d.e+\-]+)', l.strip())
        if m: r[m.group(1)] = float(m.group(2))
except: pass
for k in sorted(r):
    print(f'  {k}: {r[k]:.0f}')
"

echo "--- \"vLLM hit is\" log lines (from DEBUG connector) ---"
grep -i "vLLM hit is\|Need to load" "${LOGDIR}/vllm.log" | tail -20 \
    || echo "  (none found — check ${LOGDIR}/vllm.log)"

echo "--- lmcache L2 prefetch lines ---"
grep -i "prefetch\|l2_hit\|lookup.*found\|LOOKUP" "${LOGDIR}/lmcache.log" | tail -10 \
    || echo "  (none found)"

echo "=== Cleanup ==="
kill ${LMCACHE_LOG_PID} ${VLLM_LOG_PID} 2>/dev/null || true
docker rm -f "${LMCACHE_C}" "${VLLM_C}" 2>/dev/null || true
aic_release_network
echo "Logs: ${LOGDIR}/"
