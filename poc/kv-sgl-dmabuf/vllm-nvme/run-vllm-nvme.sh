#!/bin/bash
# Inside the guest, as root: run vLLM alone, with its OffloadingConnector
# offloading KV blocks to one medium, then the round-trip test.  No LMCache.
#
#   sudo ./run-vllm-nvme.sh MEDIUM [NAME]
#
# MEDIUM:
#   nvme   kv_nvme_offload.spec: VRAM to the NVMe device and back, by dma-buf
#   cpu    vLLM's CPUOffloadingSpec: VRAM to pinned host memory and back
#
# With vLLM's extensible KV cache, its default, the nvme medium needs the
# connector subclass that makes the cache exportable; AIC_EXPORTABLE_KV=0
# takes the stock connector, for --no-enable-extensible-kv-cache.
#
# AIC_VECTORED=false sends every contiguous run of blocks as its own request.
# AIC_VERIFY=true has the worker compare the device with VRAM after every
# transfer.
#
# AIC_NVME_PATH is the device or file (default: the QEMU NVMe, raw; its
# start is overwritten), AIC_OFFLOAD_BYTES the space to use, AIC_CHUNK_TOKENS
# the offloaded chunk.  VLLM_KV_CACHE_LAYOUT is vLLM's.  The rest is as in
# ../stack/run-native.sh, for a passed-through GPU.
#
# Logs go to /var/log/kvsgl-stack/NAME (NAME defaults to vllm-MEDIUM).
set -euo pipefail

medium=${1:?usage: run-vllm-nvme.sh nvme|cpu [NAME]}
name=${2:-vllm-$medium}
here=$(cd "$(dirname "$0")" && pwd)
venv=${AIC_VENV:-/opt/aic-venv}
model=${AIC_MODEL:-HuggingFaceTB/SmolLM2-135M-Instruct}
logs=/var/log/kvsgl-stack/$name
bytes=${AIC_OFFLOAD_BYTES:-4294967296}
chunk=${AIC_CHUNK_TOKENS:-256}
mkdir -p "$logs"

export PATH=$venv/bin:$PATH
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$here:/opt/rocm/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
export HF_HOME=${AIC_HF_HOME:-/home/ubuntu/hf-home} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

extra="\"block_size\":$chunk"
case "$medium" in
nvme)
    path=${AIC_NVME_PATH:-/dev/$(lsblk -d -n -o NAME,MODEL | awk '/QEMU NVMe/ { print $1; exit }')}
    mountpoint -q /mnt/slab && umount /mnt/slab
    extra+=",\"spec_name\":\"NvmeDmabufOffloadingSpec\",\"spec_module_path\":\"kv_nvme_offload.spec\""
    extra+=",\"nvme_path\":\"$path\",\"nvme_bytes_to_use\":$bytes"
    [ -n "${AIC_VECTORED:-}" ] && extra+=",\"vectored\":$AIC_VECTORED"
    [ -n "${AIC_VERIFY:-}" ] && extra+=",\"verify\":$AIC_VERIFY"
    ;;
cpu) extra+=",\"spec_name\":\"CPUOffloadingSpec\",\"cpu_bytes_to_use\":$bytes" ;;
*) echo "unknown medium $medium" >&2; exit 2 ;;
esac
# The stock connector, unless the extensible KV cache has to be exportable.
connector='"kv_connector":"OffloadingConnector"'
if [ "$medium" = nvme ] && [ "${AIC_EXPORTABLE_KV:-1}" = 1 ]; then
    connector='"kv_connector":"NvmeOffloadingConnector","kv_connector_module_path":"kv_nvme_offload.connector"'
fi
kv_config="{$connector,\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{$extra}}"
kernel_config='{"enable_jit_warmup":false,"enable_cutedsl_warmup":false,"enable_flashinfer_autotune":false}'

# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup() { kill "$pid" 2> /dev/null || true; wait 2> /dev/null || true; }
trap cleanup EXIT

echo "[$name] vllm serve $model, offloading to $medium: $kv_config"
# shellcheck disable=SC2086  # AIC_VLLM_ARGS is a list of arguments
VLLM_TARGET_DEVICE=rocm CUDA_VISIBLE_DEVICES='' VLLM_SERVER_DEV_MODE=1 \
    python3 -m vllm.entrypoints.openai.api_server \
    --model "$model" --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 --max-model-len 4096 --max-num-batched-tokens 2048 \
    --block-size 64 --enable-prefix-caching --attention-backend TRITON_ATTN \
    --async-scheduling --enforce-eager --max-num-seqs 8 --kernel-config "$kernel_config" \
    --kv-transfer-config "$kv_config" ${AIC_VLLM_ARGS:-} > "$logs/vllm.log" 2>&1 &
pid=$!
for _ in $(seq "${AIC_READY_S:-900}"); do
    curl -fsS -m 2 -o /dev/null http://127.0.0.1:8000/health 2> /dev/null && break
    kill -0 "$pid" 2> /dev/null || { echo "vLLM exited" >&2; tail -40 "$logs/vllm.log"; exit 1; }
    sleep 1
done

rc=0
# shellcheck disable=SC2086  # AIC_TEST_ARGS is a list of arguments
python3 "$here/kv_offload_test.py" --model "$model" --save "$logs/offload.json" ${AIC_TEST_ARGS:-} |
    tee "$logs/test.log" || rc=$?
grep -h "NVMe KV\|dma-buf slot\|KV cache layout" "$logs/vllm.log" | tail -8 || true
echo "[$name] rc=$rc, logs in $logs"
exit "$rc"
