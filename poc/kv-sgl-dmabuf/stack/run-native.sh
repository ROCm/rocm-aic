#!/bin/bash
# Inside the guest, as root: run LMCache's MP server and vLLM from the wheels
# in a virtualenv, with a small real model on the emulated GPU, then the KV
# round-trip test against them.  No containers: the processes are started the
# way docker/docker-compose.yml starts them.
#
#   sudo ./run-native.sh MODE [NAME]
#
# MODE picks LMCache's L1 and how chunks move between it and vLLM's KV cache:
#   dram     DRAM L1: the stack as it ships, for comparison
#   staged   NVMe slab L1 on the iouring_dmabuf backend, through a staging
#            buffer and the block transfer kernel
#   direct   the same slab, chunks moved straight to and from the KV blocks
#            by NVMe commands (LMCACHE_NVME_DIRECT_KV=1)
#
# vLLM always registers its KV cache through the VMM API, so the handle that
# crosses to LMCache is a dma-buf fd (lmcache.mp.use_vmm_api=true).
#
# Logs go to /var/log/kvsgl-stack/NAME (NAME defaults to MODE).
set -euo pipefail

mode=${1:?usage: run-native.sh dram|staged|direct [NAME]}
name=${2:-$mode}
here=$(cd "$(dirname "$0")" && pwd)
venv=${AIC_VENV:-/opt/aic-venv}
model=${AIC_MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}
hf_home=${AIC_HF_HOME:-/home/ubuntu/hf-home}
slab_mount=${AIC_SLAB_MOUNT:-/mnt/slab}
logs=/var/log/kvsgl-stack/$name
ready_s=${AIC_READY_S:-3000}
mkdir -p "$logs"

export PATH=$venv/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
export HF_HOME=$hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# rocjitsu runs kernels in software; do not let the watchdog end a slow one.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

lmcache_args=(--no-separate-object-groups --host 0.0.0.0 --http-host 0.0.0.0 --http-port 8080 --port 6555
    --l1-size-gb "${AIC_L1_SIZE_GB:-1}" --eviction-policy LRU --max-gpu-workers 4
    --worker-reap-timeout-seconds 3600 --prometheus-port 9091)
case "$mode" in
dram) ;;
staged | direct)
    # The slab is a file on XFS on the emulated NVMe.
    if ! mountpoint -q "$slab_mount"; then
        dev=/dev/$(lsblk -d -n -o NAME,MODEL | awk '/QEMU NVMe/ { print $1; exit }')
        mkfs.xfs -f -q "$dev"
        mkdir -p "$slab_mount"
        mount "$dev" "$slab_mount"
    fi
    lmcache_args+=(--gds-l1-path "$slab_mount" --gds-l1-backend iouring_dmabuf)
    [ "$mode" = direct ] && export LMCACHE_NVME_DIRECT_KV=1
    ;;
*) echo "unknown mode $mode" >&2; exit 2 ;;
esac

pids=()
# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2> /dev/null || true; done
    wait 2> /dev/null || true
}
trap cleanup EXIT

wait_http() { # URL SECONDS PID
    for _ in $(seq "$2"); do
        curl -fsS -m 2 -o /dev/null "$1" 2> /dev/null && return 0
        kill -0 "$3" 2> /dev/null || { echo "process $3 exited before $1 answered" >&2; return 1; }
        sleep 1
    done
    echo "$1 did not answer within $2 s" >&2
    return 1
}

echo "[$name] lmcache server ${lmcache_args[*]}"
lmcache server "${lmcache_args[@]}" > "$logs/lmcache.log" 2>&1 &
pids+=($!)
wait_http http://127.0.0.1:8080/healthcheck 300 "${pids[0]}" || { tail -30 "$logs/lmcache.log"; exit 1; }

kv_config='{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{'
kv_config+='"lmcache.mp.host":"tcp://localhost","lmcache.mp.port":6555,"lmcache.mp.use_vmm_api":true,'
kv_config+='"lmcache.mp.lazy_offload":false,"lmcache.mp.save_decode_cache":true}}'
kernel_config='{"enable_jit_warmup":false,"enable_cutedsl_warmup":false,"enable_flashinfer_autotune":false}'

echo "[$name] vllm serve $model (use_vmm_api=true)"
VLLM_TARGET_DEVICE=rocm CUDA_VISIBLE_DEVICES='' VLLM_SERVER_DEV_MODE=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_HIP_ALLOC_CONF=expandable_segments:False \
    python3 -m vllm.entrypoints.openai.api_server \
    --model "$model" --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-batched-tokens 256 \
    --load-format auto --block-size 64 --enable-prefix-caching --kv-cache-dtype auto \
    --attention-backend TRITON_ATTN --async-scheduling --enforce-eager \
    --num-gpu-blocks-override "${AIC_GPU_BLOCKS:-50}" --kernel-config "$kernel_config" \
    --kv-transfer-config "$kv_config" > "$logs/vllm.log" 2>&1 &
pids+=($!)
wait_http http://127.0.0.1:8000/health "$ready_s" "${pids[1]}" || { tail -40 "$logs/vllm.log"; exit 1; }
grep -m1 -i "extensible\|vmm" "$logs/vllm.log" || true

expect=()
[ "$mode" = direct ] && expect=(--expect-direct)
[ "$mode" = staged ] && expect=(--expect-staged)
rc=0
python3 "$here/kv_direct_test.py" --model "$model" "${expect[@]}" | tee "$logs/test.log" || rc=$?
curl -fsS -m 5 http://127.0.0.1:8080/status > "$logs/lmcache-status.json" 2> /dev/null || true
echo "[$name] rc=$rc, logs in $logs"
exit "$rc"
