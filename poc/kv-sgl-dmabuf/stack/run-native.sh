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
#   classic  DRAM L1 that keeps nothing, over an L2 of files on the same
#            NVMe read with O_DIRECT: every chunk comes back NVMe to host
#            memory to VRAM
#
# vLLM always registers its KV cache through the VMM API, so the handle that
# crosses to LMCache is a dma-buf fd (lmcache.mp.use_vmm_api=true).
#
# AIC_MODEL names the model (a Hub id in AIC_HF_HOME, or a directory such as
# truncate_model.py writes), AIC_TEST_ARGS adds arguments to kv_direct_test.py.
#
# VLLM_KV_CACHE_LAYOUT=BLNHC, read by vLLM itself, puts the KV cache in one
# allocation, which lets the direct mode move a chunk in one request.
#
# AIC_BENCH=1 runs kv_path_bench.py with AIC_BENCH_ARGS in place of the
# round-trip test.
#
# Logs go to /var/log/kvsgl-stack/NAME (NAME defaults to MODE).
set -euo pipefail

mode=${1:?usage: run-native.sh dram|staged|direct|classic [NAME]}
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
# vLLM finds its ROCm platform through amdsmi, which ships with the runtime.
export PYTHONPATH=/opt/rocm/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
export HF_HOME=$hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# AIC_GPU=real is a GPU passed through to the guest: none of the emulator's
# workarounds, and vLLM's own sizes.
gpu=${AIC_GPU:-emulated}
if [ "$gpu" = emulated ]; then
    # rocjitsu runs kernels in software; do not let the watchdog end a slow one.
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
    # hipBLASLt has no usable heuristic for the emulated gfx1250 (matmul fails
    # with HIPBLAS_STATUS_INVALID_VALUE); rocBLAS runs every kernel of
    # docker/scripts/rocjitsu-gpu-probe.py.
    export TORCH_BLAS_PREFER_HIPBLASLT=0
    # See guest-install-wheels.sh: no NCCL process group, top-k/top-p in torch
    # and not the Triton kernel, and a KV cache margin that fits 1 GiB of VRAM.
    export AIC_DIST_BACKEND=gloo AIC_TORCH_TOPK_TOPP=1
    export AIC_KV_MARGIN_BYTES=${AIC_KV_MARGIN_BYTES:-67108864}
    # vLLM's start-up profiling run is sized by these, and a kernel launch
    # costs about two seconds here whatever its size.
    max_seqs=${AIC_MAX_NUM_SEQS:-2} batched=${AIC_MAX_BATCHED_TOKENS:-64}
else
    max_seqs=${AIC_MAX_NUM_SEQS:-8} batched=${AIC_MAX_BATCHED_TOKENS:-2048}
fi

lmcache_args=(--no-separate-object-groups --host 0.0.0.0 --http-host 0.0.0.0 --http-port 8080 --port 6555
    --l1-size-gb "${AIC_L1_SIZE_GB:-1}" --eviction-policy LRU --max-gpu-workers 4
    --worker-reap-timeout-seconds 3600 --prometheus-port 9091)
slab() { # mount the emulated NVMe, as XFS, at $slab_mount
    mountpoint -q "$slab_mount" && return
    local dev
    dev=/dev/$(lsblk -d -n -o NAME,MODEL | awk '/QEMU NVMe/ { print $1; exit }')
    mkfs.xfs -f -q "$dev"
    mkdir -p "$slab_mount"
    mount "$dev" "$slab_mount"
}
case "$mode" in
dram) ;;
staged | direct)
    slab
    lmcache_args+=(--gds-l1-path "$slab_mount" --gds-l1-backend iouring_dmabuf)
    [ "$mode" = direct ] && export LMCACHE_NVME_DIRECT_KV=1
    ;;
classic)
    slab
    mkdir -p "$slab_mount/l2"
    lmcache_args+=(--l2-adapter "{\"type\":\"fs_native\",\"base_path\":\"$slab_mount/l2\",\"use_odirect\":true}"
        --l2-store-policy skip_l1 --l2-prefetch-policy skip_l1)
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
kv_config+='"lmcache.mp.host":"tcp://localhost","lmcache.mp.port":6555,'
kv_config+="\"lmcache.mp.use_vmm_api\":${AIC_USE_VMM_API:-true},"
kv_config+='"lmcache.mp.lazy_offload":false,"lmcache.mp.save_decode_cache":true}}'
kernel_config='{"enable_jit_warmup":false,"enable_cutedsl_warmup":false,"enable_flashinfer_autotune":false}'

# No --num-gpu-blocks-override, which the repository's rocjitsu test passes:
# the VMM KV cache is sized from measured memory and vLLM refuses the two
# together.
echo "[$name] vllm serve $model on the $gpu GPU (use_vmm_api=${AIC_USE_VMM_API:-true})"
VLLM_TARGET_DEVICE=rocm CUDA_VISIBLE_DEVICES='' VLLM_SERVER_DEV_MODE=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_HIP_ALLOC_CONF=expandable_segments:False \
    python3 -m vllm.entrypoints.openai.api_server \
    --model "$model" --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-batched-tokens "$batched" \
    --load-format auto --block-size 64 --enable-prefix-caching --kv-cache-dtype auto \
    --attention-backend TRITON_ATTN --async-scheduling --enforce-eager \
    --max-num-seqs "$max_seqs" --kernel-config "$kernel_config" \
    --kv-transfer-config "$kv_config" > "$logs/vllm.log" 2>&1 &
pids+=($!)
wait_http http://127.0.0.1:8000/health "$ready_s" "${pids[1]}" || { tail -40 "$logs/vllm.log"; exit 1; }
grep -m1 -i "extensible\|vmm" "$logs/vllm.log" || true

rc=0
if [ "${AIC_BENCH:-0}" = 1 ]; then
    # shellcheck disable=SC2086  # AIC_BENCH_ARGS is a list of arguments
    python3 "$here/kv_path_bench.py" --model "$model" --label "$name" --save "$logs/bench.json" \
        ${AIC_BENCH_ARGS:-} | tee "$logs/test.log" || rc=$?
else
    expect=()
    [ "$mode" = direct ] && expect=(--expect-direct)
    [ "$mode" = staged ] && expect=(--expect-staged)
    # shellcheck disable=SC2086  # AIC_TEST_ARGS is a list of arguments
    python3 "$here/kv_direct_test.py" --model "$model" "${expect[@]}" --save "$logs/warm.json" \
        ${AIC_TEST_ARGS:-} | tee "$logs/test.log" || rc=$?
fi
curl -fsS -m 5 http://127.0.0.1:8080/status > "$logs/lmcache-status.json" 2> /dev/null || true
echo "[$name] rc=$rc, logs in $logs"
exit "$rc"
