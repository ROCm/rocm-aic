#!/bin/bash
# Inside the guest, as the login user: run the repository's vllm-reset-test on
# the emulated GPU, the way `make test-rocjitsu-local` does, against the
# images already loaded in the guest.
#
#   run-reset-test.sh NAME [VAR=value ...]
#
# NAME labels the run's logs under /tmp/aic-logs-NAME.  Anything after it is
# passed to make, after the defaults below, so it can override them:
#   run-reset-test.sh dram
#   run-reset-test.sh gds GDS_MODE=1 GDS_SLAB_DATA=/mnt/slab
set -euo pipefail

name=${1:?usage: run-reset-test.sh NAME [VAR=value ...]}
shift
# A copy on the guest's own disk: the stack bind-mounts directories under the
# checkout, and docker cannot create or chown them on the 9p share.
repo=${AIC_REPO:-$HOME/aic-repo}
mkdir -p "$repo"
rsync -a --delete --exclude=logs/ /mnt/host/repo/ "$repo/"
mkdir -p "$repo/logs"
tag=${AIC_IMAGE_TAG:-0.1.0-rocm10.2.0-pytorch2.15-vllm0.34.0-aiter0.1.29.post1-lmcache0.5.8-nixl1.5.2-gfx1250}
vllm_image=${AIC_VLLM_IMAGE:-aic-vllm:$tag}
lmcache_image=${AIC_LMCACHE_IMAGE:-aic-lmcache:$tag}
logs=/tmp/aic-logs-$name

# shellcheck disable=SC1090
. ~/.hf_env
mkdir -p "$HOME/hf-home" "$logs"/{lmcache,vllm,kvbench,manual/results,manual/plots} /tmp/lmcache-nfs /tmp/lmcache-nvme \
    /tmp/aic-metrics

export IMAGE_TAG=$tag VLLM_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
# The containers do not have the proxy's CA: the model is fetched once on the
# guest, which does (see stack/README.md), and served from that cache.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLM_LOAD_FORMAT=auto VLM_MAX_MODEL_LEN=4096 VLM_GPU_MEMORY_UTILIZATION=0.85
export VLM_MAX_NUM_BATCHED_TOKENS=256
export AIC_TEST_ANCHORS=2 AIC_TEST_FLOOD=6 AIC_TEST_ANCHOR_REPS=6 AIC_TEST_MAX_TOKENS=4
export AIC_TEST_TIMEOUT=1800 AIC_TEST_MODEL=$VLLM_MODEL
# The quotes are escaped because the value passes through the service's shell
# command line on its way to vLLM.
kernel_config='{\"enable_jit_warmup\":false,\"enable_cutedsl_warmup\":false,\"enable_flashinfer_autotune\":false}'
export VLLM_EXTRA_ARGS="--num-gpu-blocks-override 50 --kernel-config $kernel_config"
export ROCM_ARCH=gfx1250 LMCACHE_L1_SIZE_GB=0.03
export AIC_L2_BACKEND=none NVME_DATA=/tmp/lmcache-nvme NFS_DATA=/tmp/lmcache-nfs
export AIC_METRICS_DIR=/tmp/aic-metrics AIC_EXPORTERS=0 HF_HOME=$HOME/hf-home
export LOG=$logs BENCH_LOGDIR=$logs/manual
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600

rc=0
make -C "$repo" vllm-reset-test AIC_STACK=aic-kvsgl VLM_READY_RETRIES=600 \
    VLLM_IMAGE_REF="$vllm_image" LMCACHE_IMAGE_REF="$lmcache_image" \
    AIC_CLIENT_IMAGE=aic-client:0.1.0 "$@" || rc=$?
echo "vllm_reset_test_rc=$rc"
exit "$rc"
