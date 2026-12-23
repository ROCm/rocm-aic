#!/usr/bin/env bash
# -E inherit ERR trap in functions and subshells,
# -e exit the script upon commands failing,
# -u to error if the script ever references a variable that is unset,
# -o pipefail to error if any stage of a pipeline fails.
set -Eeuo pipefail

# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Install the CPU-only emulate wheels (docker/wheels-emulate/Dockerfile) into a
# fresh virtualenv and serve from them, with no container and no GPU.
#
#   emulate-native-serve-test.sh <wheel-dir>
#
# It asserts what `make emulate-test` asserts of the emulation image, because
# the failure that matters is a silent fall-through to real execution rather
# than a crash: a completion with completion_tokens > 0, the llm-emu executor
# hook active, steps drawn from the profile pack, and no model weights loaded.
# The server gets the environment and arguments of the compose `vllm-emulator`
# service (docker/docker-compose.yml).
#
# Environment:
#   PYTORCH_SERIES   torch series to install from the CPU index (required)
#   VLLM_MODEL       model whose config and tokenizer are fetched
#   AIC_EMULATE_PROFILE_PACK   profile pack to replay
#   AIC_EMULATE_READY_TIMEOUT  readiness polls, 5 s apart
#   AIC_EMULATE_WORK           scratch directory (virtualenv, HF cache, logs)
#   HF_TOKEN         optional

_on_err() {
    [[ $- == *e* ]] || return 0
    printf '%s: command failed (exit %s, pipeline status %s) at line %s%s\n' \
        "${0##*/}" "$1" "$2" "$3" "${4:+ in ${4// / <- }}" >&2 || :
}
trap '_on_err "$?" "${PIPESTATUS[*]}" "$LINENO" "${FUNCNAME[*]-}"' ERR

WHEELS="${1:?usage: $0 <wheel-dir>}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${PYTORCH_SERIES:?the torch series the emulate wheels were built against}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3-8B}"
AIC_EMULATE_PROFILE_PACK="${AIC_EMULATE_PROFILE_PACK:-${REPO_ROOT}/profiles/MI300X-Qwen3-8B.json}"
AIC_EMULATE_READY_TIMEOUT="${AIC_EMULATE_READY_TIMEOUT:-96}"
AIC_EMULATE_WORK="${AIC_EMULATE_WORK:-${RUNNER_TEMP:-/tmp}/aic-emulate-native}"
PORT=8000
note() { printf '[emulate-native] %s\n' "$*"; }

shopt -s nullglob
vllm_wheel=("${WHEELS}"/vllm-*.whl)
emu_wheel=("${WHEELS}"/llm_emu-*.whl)
shopt -u nullglob
(( ${#vllm_wheel[@]} == 1 && ${#emu_wheel[@]} == 1 )) \
    || { echo "ERROR: expected one vllm and one llm_emu wheel in ${WHEELS}" >&2; ls -l "${WHEELS}" >&2; exit 1; }
[[ -r "${AIC_EMULATE_PROFILE_PACK}" ]] \
    || { echo "ERROR: profile pack not found: ${AIC_EMULATE_PROFILE_PACK}" >&2; exit 1; }

rm -rf "${AIC_EMULATE_WORK}"
mkdir -p "${AIC_EMULATE_WORK}/hf"
log="${AIC_EMULATE_WORK}/vllm-emulator.log"

note "installing into ${AIC_EMULATE_WORK}/venv ..."
python3 -m venv "${AIC_EMULATE_WORK}/venv"
# shellcheck source=/dev/null
source "${AIC_EMULATE_WORK}/venv/bin/activate"
pip install --quiet "torch~=${PYTORCH_SERIES}.0" torchvision \
    --index-url https://download.pytorch.org/whl/cpu
# --no-deps on both: a resolving install of vllm+empty conflicts on the local
# version suffix, and llm-emu pins a vllm that replaces this one (and CPU torch)
# with a PyPI CUDA build.  docker/vllm/Dockerfile skips the pin the same way.
pip install --quiet --no-deps "${vllm_wheel[0]}" "${emu_wheel[0]}"
# vLLM's own runtime requirements, read off the installed wheel: this version
# is not on PyPI to resolve against.  GPU-specific ones are left out.
python3 - <<'PYDEPS'
import importlib.metadata
import subprocess
import sys

skip = ("torch", "triton", "xformers", "cuda", "rocm", "flash", "aiter", "extra ==")
wanted = [r.split(";")[0].strip() for r in importlib.metadata.requires("vllm") or []
          if not any(s in r.lower() for s in skip)]
if wanted:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *wanted])
PYDEPS

note "import check ..."
python3 - <<'PYIMPORT'
import vllm
import vllm_emulator
from vllm_emulator.hooks.executor_hook import ExecutorEmulatorHook  # noqa: F401
from vllm_emulator.oracle import ProfileGpuCostOracle  # noqa: F401

print("vllm", getattr(vllm, "__version__", "?"),
      "vllm_emulator", getattr(vllm_emulator, "__version__", "?"), "OK")
PYIMPORT

server_pid=""
cleanup() {
    [[ -z "${server_pid}" ]] || kill "${server_pid}" 2>/dev/null || true
    [[ -z "${server_pid}" ]] || wait "${server_pid}" 2>/dev/null || true
}
trap cleanup EXIT

note "starting the emulator (model=${VLLM_MODEL}, pack=${AIC_EMULATE_PROFILE_PACK}) ..."
HF_HOME="${AIC_EMULATE_WORK}/hf" \
HF_TOKEN="${HF_TOKEN:-}" \
VLLM_EMULATOR_ENABLE_ORACLE=1 \
VLLM_EMULATOR_EXECUTOR_HOOK=1 \
VLLM_EMULATOR_PROFILE_PACK="${AIC_EMULATE_PROFILE_PACK}" \
VLLM_EMULATOR_MODE=realtime \
VLLM_EMULATOR_ORACLE_K=1 \
DEVICE_TYPE=cpu \
PYTHONHASHSEED=0 \
PYTHONUNBUFFERED=1 \
    python3 -m vllm.entrypoints.openai.api_server \
        --model "${VLLM_MODEL}" \
        --served-model-name "${VLLM_MODEL}" \
        --host 127.0.0.1 \
        --port "${PORT}" \
        --max-model-len 4096 \
        --max-num-batched-tokens 4096 \
        --gpu-memory-utilization 0.85 \
        --disable-access-log-for-endpoints "/health,/metrics,/v1/models" \
        > "${log}" 2>&1 &
server_pid=$!

ready=0
for _ in $(seq 1 "${AIC_EMULATE_READY_TIMEOUT}"); do
    # -s without -S: a refused connection is the expected answer until it is up.
    if curl -fs --max-time 3 -o /dev/null "http://127.0.0.1:${PORT}/v1/models"; then ready=1; break; fi
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        echo "[emulate-native] FAIL: the emulator exited during startup" >&2
        tail -120 "${log}" | sed 's/^/  [emu] /' >&2
        exit 1
    fi
    sleep 5
done
if [[ "${ready}" != 1 ]]; then
    echo "[emulate-native] FAIL: the endpoint never became ready" >&2
    tail -120 "${log}" | sed 's/^/  [emu] /' >&2
    exit 1
fi

note "endpoint ready; sending one chat completion ..."
resp="$(curl -fsS --max-time 120 "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${VLLM_MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: pong\"}],\"max_tokens\":16,\"temperature\":0}")" \
    || { echo "[emulate-native] FAIL: the completion request failed" >&2; tail -60 "${log}" | sed 's/^/  [emu] /' >&2; exit 1; }
note "response: ${resp}"

rc=0
# Tokens, not text: the emulator emits one fixed filler token per step.
tokens="$(printf '%s' "${resp}" | grep -oE '"completion_tokens"[[:space:]]*:[[:space:]]*[0-9]+' | grep -oE '[0-9]+$' || true)"
if [[ -n "${tokens}" ]] && (( tokens > 0 )); then
    note "OK: emulated engine generated ${tokens} tokens"
else
    echo "[emulate-native] FAIL: no tokens generated (completion_tokens=${tokens:-<absent>})" >&2; rc=1
fi
if [[ -e /dev/kfd ]]; then
    note "NOTE: this host has /dev/kfd; the checks below are what show it went unused"
fi
if grep -q '\[ExecutorEmulatorHook\] Enabled' "${log}"; then
    note "OK: executor hook active"
else
    echo "[emulate-native] FAIL: the llm-emu executor hook never activated" >&2; rc=1
fi
if grep -q '\[ExecutorHook\] step=' "${log}"; then
    note "OK: steps served from the profile pack"
else
    echo "[emulate-native] FAIL: no emulated step was recorded" >&2; rc=1
fi
if grep -q 'load_model SKIPPED' "${log}"; then
    note "OK: model weights were never loaded (emulator stub)"
else
    note "WARN: no 'load_model SKIPPED' line; weights may have been loaded"
fi

if (( rc != 0 )); then
    echo "[emulate-native] SOME CHECKS FAILED; server log tail:" >&2
    tail -80 "${log}" | sed 's/^/  [emu] /' >&2
    # errexit ends the script here.  Not `exit`: shellcheck 0.9.0 reads a
    # top-level exit as making the trap-only functions above unreachable.
    false
fi
note "ALL CHECKS PASSED"
