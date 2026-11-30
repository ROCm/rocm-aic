#!/bin/bash
# Inside the guest, as root: install the stack from this repository's wheels
# into a virtualenv, the way docker/wheels-test/Dockerfile reconstitutes the
# images from them.  The guest already has what the wheels expect of their
# host: ROCm 10.2 under /opt/rocm and Python 3.14.
#
#   sudo ./guest-install-wheels.sh WHEELS_DIR [EVENT_IPC_PATCH]
#
# WHEELS_DIR holds the output of `make wheels ROCM_ARCH=gfx1250`.
# EVENT_IPC_PATCH is the repository's docker/lmcache/rocm_event_ipc_patch.py,
# which the images apply to the installed LMCache; default: next to WHEELS_DIR.
set -euo pipefail

wheels=${1:?usage: guest-install-wheels.sh WHEELS_DIR [EVENT_IPC_PATCH]}
event_patch=${2:-$(dirname "$wheels")/rocm_event_ipc_patch.py}
venv=${AIC_VENV:-/opt/aic-venv}
cupy_version=${CUPY_VERSION:-14.2.0}

one() { # exactly one wheel matching the pattern
    # shellcheck disable=SC2206  # $1 is a glob, and is meant to expand
    local hits=("$wheels"/$1)
    [ "${#hits[@]}" -eq 1 ] && [ -e "${hits[0]}" ] || { echo "expected one $1 in $wheels" >&2; exit 1; }
    echo "${hits[0]}"
}

# torch loads the ROCm runtime's libraries by name, and vLLM recognises a ROCm
# platform through the amdsmi module, which ships with the runtime as source.
export LD_LIBRARY_PATH=/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/opt/rocm/share/amd_smi${PYTHONPATH:+:$PYTHONPATH}

python3 -m venv "$venv"
pip() { "$venv/bin/pip" --disable-pip-version-check "$@"; }

# In the order the images install them: torch, then vLLM, then LMCache held
# to what is already there.  A requirement that would replace the ROCm torch
# must stop the install, not succeed quietly.  NIXL is left out: nothing here
# uses an L2.
pip install -q "$(one 'torch-*.whl')" "$(one 'torchvision-*.whl')" "$(one 'triton-*.whl')"
torch_version=$("$venv/bin/python" -c 'import torch; print(torch.__version__)')
constraints=$(mktemp)
printf 'torch==%s\n' "$torch_version" > "$constraints"
pip install -q --constraint "$constraints" "$(one 'vllm-*.whl')" "$(one 'amd_aiter-*.whl')"
"$venv/bin/python" -c 'import importlib.metadata as m
print(*(f"{n}=={m.version(n)}" for n in ("numpy", "setuptools", "torch")), sep="\n")' > "$constraints"
printf 'cupy-rocm-7-0==%s\n' "$cupy_version" >> "$constraints"
pip install -q --constraint "$constraints" "$(one 'lmcache-*.whl')"
rm -f "$constraints"
# Requirements of the wheels that only make sense on CUDA.
pip uninstall -q -y nixl nixl-cu12 nixl-cu13 cupy-cuda12x cupy-cuda13x cufile-python cuda-pathfinder \
    2> /dev/null || true

# vLLM imports tensorizer if it is there, and 2.10.1 fails to import against
# this guest's libsodium (KeyError: crypto_stream_salsa20_NONCEBYTES), which
# takes the model registry down with it.  Nothing here loads tensorized models.
pip uninstall -q -y tensorizer 2> /dev/null || true

# vLLM always creates an NCCL process group, even for one rank.  On the
# emulated GPU that loads RCCL's device code, which rocjitsu's in-guest code
# translator (libhsa_hotswap_rocjitsu) expands without bound until the engine
# is OOM-killed.  One rank needs no collectives, so let the runner pick gloo.
worker="$venv/lib/python3.14/site-packages/vllm/v1/worker/gpu_worker.py"
grep -q 'AIC_DIST_BACKEND' "$worker" ||
    sed -i 's/^                current_platform.dist_backend,$/                __import__("os").environ.get("AIC_DIST_BACKEND", current_platform.dist_backend),/' "$worker"
grep -q 'AIC_DIST_BACKEND' "$worker" || { echo "could not patch $worker" >&2; exit 1; }

# vLLM's start-up profiling run samples with top-k/top-p through a Triton
# kernel that the emulated GPU does not finish (still in it after 25 minutes
# with two rows).  AIC_TORCH_TOPK_TOPP=1 takes the torch implementation.
sampler="$venv/lib/python3.14/site-packages/vllm/v1/sample/ops/topk_topp_sampler.py"
grep -q 'AIC_TORCH_TOPK_TOPP' "$sampler" ||
    sed -i 's/^    if HAS_TRITON:$/    if HAS_TRITON and not __import__("os").environ.get("AIC_TORCH_TOPK_TOPP"):/' "$sampler"
grep -q 'AIC_TORCH_TOPK_TOPP' "$sampler" || { echo "could not patch $sampler" >&2; exit 1; }

# The extensible KV cache keeps a 3 GiB margin and a 1 GiB reserve free on
# ROCm; the emulated GPU has 1 GiB in all, so no KV block ever fits.
# AIC_KV_MARGIN_BYTES replaces both.
ext="$venv/lib/python3.14/site-packages/vllm/v1/worker/extensible_kv_cache.py"
grep -q 'AIC_KV_MARGIN_BYTES' "$ext" ||
    sed -i -E 's/^(KV_CACHE_(MARGIN_FLOOR|NON_TORCH_RESERVE)_BYTES) = (.*)$/\1 = int(__import__("os").environ.get("AIC_KV_MARGIN_BYTES", \3))/' "$ext"
[ "$(grep -c 'AIC_KV_MARGIN_BYTES' "$ext")" -eq 2 ] || { echo "could not patch $ext" >&2; exit 1; }

after=$("$venv/bin/python" -c 'import torch; print(torch.__version__)')
[ "$after" = "$torch_version" ] || { echo "torch changed from $torch_version to $after" >&2; exit 1; }

site=$("$venv/bin/python" -c 'import lmcache, os; print(os.path.dirname(os.path.dirname(lmcache.__file__)))')
AIC_LMCACHE_SRC=$site "$venv/bin/python" "$event_patch"

"$venv/bin/python" - <<'EOF'
import torch, vllm, lmcache
import lmcache.lmcache_native, lmcache.cuda_ops
from lmcache.v1.gpu_connector._gds_backends import available_backends
print("torch", torch.__version__, "hip", torch.version.hip, "cuda available", torch.cuda.is_available())
print("vllm", vllm.__version__, "lmcache", lmcache.__file__)
print("gds backends", available_backends())
from vllm.platforms import current_platform
print("vllm platform", type(current_platform).__name__)
assert current_platform.is_rocm(), "vLLM does not see a ROCm platform"
assert "iouring_dmabuf" in available_backends(), "the LMCache wheel lacks patches/lmcache/18"
EOF
echo "installed into $venv"
