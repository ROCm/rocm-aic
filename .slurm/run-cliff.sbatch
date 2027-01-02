#!/bin/bash
#
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Job shape (partition, GPU request, node selection, time) is NOT set here: this
# script is run as the job body by `run-build-distribute.sh cliff`, which submits
# it through _sbatch_run -- see cmd_cliff there, and the AIC_CLIFF_* knobs it
# documents.  Reach it with `make cliff-submit` (or cliff-short, cliff-kvd, ...);
# to target another GFX arch use `make cliff-submit AIC_CLIFF_GFX=gfx950`.  The
# model is auto-selected from the node's GPU arch (big CDNA gfx942/gfx950 ->
# gpt-oss-120b, else a small model; see select_default_model below) unless
# VLLM_MODEL is set.  The default image already carries kernels for every arch
# (`make dist-build` is multi-arch by default), so no rebuild is needed.
# Non-gfx942 nodes have no local NVMe, so the nvme/gds arms drop to /tmp
# (AIC_NVME_AUTO case 4).
#
# Run the KV-cache cliff benchmark (benchmarks/run_cliff.py) end-to-end on ONE
# MI300X + local-NVMe node, sweeping all three arms sequentially:
#
#   1. vram_only        plain vLLM, VRAM prefix cache only (the "cliff" baseline)
#   2. kvd_v2 (nvme)    LMCache MP: DRAM L1 + NIXL POSIX -> local NVMe L2
#   3. kvd_v2 (gds)     LMCache MP: hipFile GDS NVMe slab as L1
#
# ALL arms drive the SAME docker/docker-compose.yml (docker compose v2, installed
# by ensure_compose if the node lacks it).  The kvd arms run LMCache MP mode: a
# standalone lmcache server + a vLLM that connects to it with LMCacheMPConnector
# over gRPC (identical to `make up`); the vram baseline starts vLLM alone via the
# compose `cache` profile toggle.  Each arm waits for the endpoint, runs the sweep
# in a bench container, then `compose down`s the stack.  The two kvd_v2 arms are
# plotted separately against the shared vram_only baseline so the NVMe-L2 and
# GDS-L1 backends can be compared.
#
# Submit from the aic-day-release/ tree root (blocks until the job ends):
#
#   make cliff-submit
#   # pin a node:
#   make cliff-submit AIC_CLIFF_NODE=<node-name>
#   # override the sweep / model:
#   BENCH_CONCUR=1,8,32,64,128,250 VLLM_MODEL=openai/gpt-oss-120b \
#       make cliff-submit
#
# Storage note: MI300X nodes typically expose 4x 3.5T Samsung NVMe -- nvme0 is
# the OS root, and the spares (nvme1-3) are typically RAW and UNMOUNTED.  To keep the LMCache NVMe tier off
# the busy root disk, AIC_NVME_AUTO=1 (default) auto-detects a dedicated local
# NVMe (needs passwordless sudo on the node), in priority order:
#   1) reuse an aic-lmcache volume already mounted at AIC_NVME_MOUNT (no format),
#   2) format + mount a raw, unmounted, non-root NVMe spare at AIC_NVME_MOUNT,
#   3) use a non-root NVMe filesystem that is already mounted somewhere, else
#   4) fall back to node-local /tmp on the root disk (the original behavior).
# Formatting (case 2) only ever touches a disk that is non-root, unmounted, has
# NO filesystem, is not swap, and is >=100G.  Set AIC_NVME_AUTO=0 to force (4);
# set NVME_DATA / AIC_LOCAL_ROOT explicitly to pin a path (auto-detect skipped).
# A provisioned mount is left mounted for reuse by later jobs on the same node.
#
set -uo pipefail
export PATH="/usr/local/bin:${PATH}"

# --- Config (all overridable via environment) --------------------------------
# Under sbatch, Slurm copies this script to the node's spool dir and runs it from
# there, so ${BASH_SOURCE[0]} points at /var/spool/slurmd/... -- deriving REPO
# from it lands logs/<job-id> (and the /work bind-mount of benchmarks/) in an
# unwritable, wrong place.  Prefer SLURM_SUBMIT_DIR (the dir sbatch was invoked
# from; `make cliff-submit` cds to aic-day-release first), and fall back to
# BASH_SOURCE for a direct, non-sbatch invocation.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${SLURM_SUBMIT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# Everything this job produces -- cliff.out, container logs, the Prometheus TSDB,
# the generated LMCache config, and the benchmark CSVs + plots -- lives under one
# per-job dir, so the tree root stays clean (no stray results/ or plots/).
# `run-build-distribute.sh cliff` (via _sbatch_run) has already created it and
# pointed this script's stdout/stderr at logs/<job-id>/cliff.out; it also records
# our exit status in logs/<job-id>/cliff.exit, which callers gate on rather than
# on sacct (SPUR can account a failed job as `COMPLETED` with ExitCode `-1:0`).
# LOGDIR_REL is the same path relative to REPO: containers bind-mount REPO at /work
# and write via this relative path (see run_bench / plot_pair).
LOGDIR_REL="logs/${SLURM_JOB_ID:-manual}"
LOGDIR="${REPO}/${LOGDIR_REL}"
mkdir -p "${LOGDIR}" 2>/dev/null || true

_aic_tag="$(bash "${REPO}/docker/scripts/aic-image-tag.sh" 2>/dev/null || true)"
# The stack is two images, aic-vllm (served) and aic-lmcache (the standalone
# LMCache server); dist-build saves one artifact for each.  Same defaults as
# run-build-distribute.sh, so a caller can override either name the same way.
AIC_VLLM_IMAGE="${AIC_VLLM_IMAGE:-aic-vllm:${_aic_tag:-latest}}"
AIC_LMCACHE_IMAGE="${AIC_LMCACHE_IMAGE:-aic-lmcache:${_aic_tag:-latest}}"
# Image the host-side clients run from: the bench and plot containers and
# monitoring-lib.sh's Prometheus query.  aic-client (docker/client) owns what
# they import (transformers, httpx, matplotlib) and curl; the stack images do
# not carry them.  Tagged by AIC_VERSION, as run-build-distribute.sh names it.
AIC_CLIENT_IMAGE="${AIC_CLIENT_IMAGE:-aic-client:$(<"${REPO}/VERSION")}"
AIC_IMAGE="${AIC_CLIENT_IMAGE}"
AIC_IMAGE_DIR="${AIC_IMAGE_DIR:-/scratch/${USER}/images}"
# Model selection.  Leave VLLM_MODEL empty to auto-pick a default from the node's
# detected GPU arch (select_default_model(), below): gpt-oss-120b (~60 GB MXFP4)
# fits the big-VRAM CDNA parts (MI300X gfx942 / MI350X gfx950) but NOT the
# smaller-VRAM arches (MI210 gfx90a 64 GB, MI100 gfx908, and all RDNA gfx11xx/
# gfx12xx), which get a small model instead.  A caller-set VLLM_MODEL is always
# honored as-is (no arch check).  Both tier defaults are overridable and MUST be
# pre-staged in HF_HOME (offline): AIC_MODEL_BIG / AIC_MODEL_SMALL.
VLLM_MODEL="${VLLM_MODEL:-}"
AIC_MODEL_BIG="${AIC_MODEL_BIG:-openai/gpt-oss-120b}"          # >=128 GB HBM CDNA (gfx942/gfx950)
AIC_MODEL_SMALL="${AIC_MODEL_SMALL:-Qwen/Qwen2.5-3B-Instruct}" # small-VRAM parts (staged in the shared HF cache)
# Shared HF cache that already holds gpt-oss-120b + Qwen2.5-3B; offline so no token.
HF_HOME="${HF_HOME:-/scratch/${USER}/vllm-lmcache-hipfile/hf}"

# Storage for the LMCache tiers (see the storage note above).  With
# AIC_NVME_AUTO=1 (default) the tiers are pointed at a dedicated local NVMe;
# provision_storage() (below, once log() exists) finalizes the paths.  An
# explicit NVME_DATA / AIC_LOCAL_ROOT is always honored as-is.
AIC_NVME_AUTO="${AIC_NVME_AUTO:-1}"
AIC_NVME_MOUNT="${AIC_NVME_MOUNT:-/mnt/aic-lmcache}" # where a provisioned spare is mounted
AIC_NVME_LABEL="${AIC_NVME_LABEL:-aic-lmcache}"      # ext4 label to recognize/reuse our fs
_AIC_NVME_DATA_PINNED="${NVME_DATA:+1}"
_AIC_LOCAL_ROOT_PINNED="${AIC_LOCAL_ROOT:+1}"

# Benchmark sweep knobs.  benchmarks/run_cliff.py owns the defaults of the
# sweep shape (ISL, shared prefix, concurrency ladder, iters): each is passed
# on only when set.  The prefix mode is a cliff preset over its `shared`.
BENCH_ISL="${BENCH_ISL:-}"
BENCH_SHARED_TOK="${BENCH_SHARED_TOK:-}"
BENCH_CONCUR="${BENCH_CONCUR:-}"
BENCH_ITERS="${BENCH_ITERS:-}"
BENCH_PREFIX_MODE="${BENCH_PREFIX_MODE:-per_client}" # per_client => a real cliff

# Arm selector: comma list of arms to run (vram, nvme, gds).  Default all three;
# narrow it for a quick check, e.g. `make cliff-submit AIC_CLIFF_ARMS=nvme`.
AIC_CLIFF_ARMS="${AIC_CLIFF_ARMS:-vram,nvme,gds}"

# vLLM and LMCache knobs.  docker/docker-compose.yml owns the defaults of the
# ones this script only passes through (TENSOR_PARALLEL_SIZE,
# VLM_GPU_MEMORY_UTILIZATION, VLM_MAX_NUM_BATCHED_TOKENS, AIC_NIXL_USE_DIRECT_IO,
# LMCACHE_NVME_SLOT_SIZE, LMCACHE_NIXL_POSIX_SLOT_SIZE, LMCACHE_MAX_GPU_WORKERS,
# LMCACHE_WORKER_REAP_TIMEOUT): a value in the environment reaches compose as is.  The
# defaults kept below are for values the script itself reads.
VLM_MAX_MODEL_LEN="${VLM_MAX_MODEL_LEN:-32768}"
# Optional RoPE context extension (YaRN etc.) for long-ISL runs.  Only RoPE-based
# models support this; ALiBi/absolute-position models will error or ignore it.
# Two ways to set it (applied to ALL arms via vLLM --hf-overrides):
#   1. VLM_ROPE_SCALING = raw JSON for the HF rope_scaling dict, e.g.
#        VLM_ROPE_SCALING='{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'
#   2. VLM_YARN_FACTOR (+ optional VLM_YARN_ORIG_LEN) = convenience shortcut that
#      builds the YaRN dict for you; VLM_YARN_ORIG_LEN defaults to 32768 (Qwen2.5).
# You MUST also raise VLM_MAX_MODEL_LEN to the extended length (e.g. factor 4.0 on a
# 32768 native window => set VLM_MAX_MODEL_LEN=131072).  Empty => no scaling.
VLM_ROPE_SCALING="${VLM_ROPE_SCALING:-}"
VLM_YARN_FACTOR="${VLM_YARN_FACTOR:-}"
VLM_YARN_ORIG_LEN="${VLM_YARN_ORIG_LEN:-32768}"
# Build the optional --hf-overrides arg once (empty array when no scaling asked).
if [[ -z "${VLM_ROPE_SCALING}" && -n "${VLM_YARN_FACTOR}" ]]; then
  VLM_ROPE_SCALING="{\"rope_type\":\"yarn\",\"factor\":${VLM_YARN_FACTOR},\"original_max_position_embeddings\":${VLM_YARN_ORIG_LEN}}"
fi
# The RoPE override is passed to every arm through the compose ${VLLM_EXTRA_ARGS}
# knob (built in the compose-stack setup block below).  Empty => no scaling.
LMCACHE_L1_SIZE_GB="${LMCACHE_L1_SIZE_GB:-20}"
LMCACHE_NVME_POOL="${LMCACHE_NVME_POOL:-4096}"
# POSIX-specific pool (separate from AIS's 256 MiB staging buffer).  L2
# capacity is pool x compose's 16 MiB LMCACHE_NIXL_POSIX_SLOT_SIZE = 512 GiB;
# the c=250 sweep stores 250×71=17,750 chunks of ~18 MiB (gpt-oss-120b at the
# default kv-cache-dtype auto = bf16, chunk_size=256), about 320 GiB; half
# that with VLM_KV_CACHE_DTYPE=fp8.
# Post-warmup drain sleep: time in seconds to wait after the per-c warmup wave
# before starting timed iters.  Must be long enough for async POSIX writes to
# land on disk so iter 0 sees a warm, unsaturated cache.  Default 300 s is sized
# for c=32 per-client with workers=1; reduce for shared prefix or more workers.
# Post-warmup drain: time (s) for async POSIX writes to land on disk before
# measuring.  With buffered L2 I/O dirty pages flush in seconds; O_DIRECT
# writes are on disk when they complete.  10s is ample; 300s was a
# conservative over-estimate.
POST_WARMUP_SLEEP_S="${POST_WARMUP_SLEEP_S:-10}"
# Warmup waves per concurrency level, every arm.  gpt-oss's sliding-window
# layers make a client's prefix hit in full only on its third request, so one
# wave left iter 0 mostly missing VRAM (job 279409: 0% hits at c=16).
AIC_CLIFF_WARMUP_WAVES="${AIC_CLIFF_WARMUP_WAVES:-2}"
# 1 = empty vLLM's GPU prefix cache before every timed iter of the kvd arms.
AIC_CLIFF_RESET_PREFIX_CACHE="${AIC_CLIFF_RESET_PREFIX_CACHE:-1}"
LMCACHE_NIXL_POSIX_POOL="${LMCACHE_NIXL_POSIX_POOL:-32768}"
# For the tier logs only; compose owns both defaults.
if [[ -n "${LMCACHE_NIXL_POSIX_SLOT_SIZE:-}" ]]; then
  _posix_knobs_log="slot_size=$((LMCACHE_NIXL_POSIX_SLOT_SIZE / 1048576))MiB"
else
  _posix_knobs_log="slot_size=compose default"
fi
_posix_knobs_log+=" workers=${LMCACHE_MAX_GPU_WORKERS:-<compose default>}"
# Cliff preset, deliberately above compose's default of 4 concurrent NIXL POSIX
# load tasks.  With _xfer_handle_lock (patch 09) the NIXL descriptor pool is
# protected, so more concurrent reads are safe.  At 4 in-flight and c=32 it
# takes ~200s to prefetch all chunks; at 32 in-flight it should take ~25s.
LMCACHE_L2_PREFETCH_MAX_IN_FLIGHT="${LMCACHE_L2_PREFETCH_MAX_IN_FLIGHT:-32}"
# CPU DRAM (L1) tier for the nvme arm.  Default 'false' = KV flows GPU VRAM
# staging -> NVMe (no host DRAM tier).  Set AIC_LOCAL_CPU=true to add an LMCache
# DRAM L1 in front of the NIXL NVMe L2 (a proper DRAM->NVMe tiered cache);
# LMCACHE_MAX_LOCAL_CPU_SIZE is that DRAM L1 size in GB.
AIC_LOCAL_CPU="${AIC_LOCAL_CPU:-false}"
LMCACHE_MAX_LOCAL_CPU_SIZE="${LMCACHE_MAX_LOCAL_CPU_SIZE:-40}"
# vLLM KVTransferConfig.kv_load_failure_policy for the kvd arms.  Default 'fail'
# (a KV-load failure -> HTTP 500).  Set AIC_KV_LOAD_FAILURE_POLICY=recompute to
# gracefully recompute the prefill when the connector can't return the KV (e.g.
# DRAM L1 / NIXL staging pressure at high concurrency) instead of erroring.
# Empty -> omit the field entirely (vLLM's own default applies).
AIC_KV_LOAD_FAILURE_POLICY="${AIC_KV_LOAD_FAILURE_POLICY:-}"
# nvme-arm L2 backend selector: 'nixl_posix' (default) -> NIXL's POSIX plugin on a
# static pool, what `make` passes on SPUR.  'nixl' -> NIXL AIS (+ POSIX L2b), which
# does not start on ROCm 10.2: LMCache registers host memory and hipFile takes
# GPU memory only.  'local_disk' -> LMCache's NATIVE POSIX LocalDiskBackend
# (one .pt file per chunk, no NIXL) -- a real indexed persistent tier that coexists
# with the DRAM L1.  Lets us A/B native-POSIX-disk vs NIXL for the L2.
AIC_L2_BACKEND="${AIC_L2_BACKEND:-nixl_posix}"
# When AIC_L2_BACKEND=nixl(_posix): which NIXL plugin.  AIS = hipFile.
# POSIX = NIXL's FIRST-CLASS POSIX plugin.  AIC_L2_BACKEND=nixl_posix forces
# POSIX below.
AIC_NIXL_BACKEND="${AIC_NIXL_BACKEND:-AIS}"
# local_disk L2 knobs (only used when AIC_L2_BACKEND=local_disk):
AIC_LOCAL_DISK_SIZE_GB="${AIC_LOCAL_DISK_SIZE_GB:-320}" # max_local_disk_size (GB)
# use_odirect=false -> buffered I/O through the PAGE CACHE (page cache acts as a fast
# second tier); true -> O_DIRECT (bypass page cache, needs block-aligned chunks).
AIC_L2_ODIRECT="${AIC_L2_ODIRECT:-true}"
# nixl_posix is shorthand for the NIXL first-class POSIX plugin: normalize it here (at
# top level) to POSIX so the tiers log and the config writer agree.
if [[ "${AIC_L2_BACKEND}" == nixl_posix ]]; then
  AIC_NIXL_BACKEND=POSIX
fi
# Attention backend for all arms.  On vLLM 0.25 the ROCm backends (ROCM_ATTN,
# ROCM_AITER_UNIFIED_ATTN) report supports_kv_connector()=False, so the kvd arms
# (LMCache connector) MUST use TRITON_ATTN, which supports connectors.  It also
# requires a full-attention model (VLLM_MODEL): a sliding-window/hybrid model like
# gpt-oss can't unify its KV-cache specs under a connector on 0.25.  Same backend
# on all arms keeps baseline (vram) and kvd comparable.
# docker/docker-compose.yml owns the default (TRITON_ATTN); AIC_ATTENTION_BACKEND
# is the deprecated name.
VLM_ATTENTION_BACKEND="${VLM_ATTENTION_BACKEND:-${AIC_ATTENTION_BACKEND:-}}"
# fp8 KV cache + AITER are MI300/MI350 (CDNA3+) features: both fail vLLM engine
# init on MI100/MI210 (no native fp8); on RDNA AITER fails and fp8 gave
# repeated-token glitches (Qwen2.5-3B, gfx1201).  Defaults are the release
# config (compose's kv-cache-dtype auto, + aiter) for gfx942/gfx950; for
# older/consumer arches pass AIC_ROCM_USE_AITER=0.  VLM_KV_CACHE_DTYPE=fp8
# roughly doubles the KV cache (cliff results before the default moved from
# fp8 to auto were measured with it).  AIC_KV_CACHE_DTYPE is the deprecated name.
VLM_KV_CACHE_DTYPE="${VLM_KV_CACHE_DTYPE:-${AIC_KV_CACHE_DTYPE:-}}"
AIC_ROCM_USE_AITER="${AIC_ROCM_USE_AITER:-1}"
# How long wait_ready() polls a vLLM endpoint before giving up.  Large models
# (e.g. Qwen2.5-72B, ~145 GB) can spend >18 min just loading weights off a busy
# NFS HF cache, exceeding the 1200 s default -> spurious "never became ready".
# Raise for big models / slow shared storage.
AIC_VLLM_READY_TIMEOUT="${AIC_VLLM_READY_TIMEOUT:-1200}"

# Every arm serves vLLM on container port 8000 (arms run sequentially, each stack
# torn down before the next), so one endpoint port suffices.  wait_ready probes it
# from inside the container; the bench container reaches it from the aic bridge.
VLLM_ENDPOINT_PORT=8000
LMCACHE_PORT="${LMCACHE_PORT:-6555}"
STAMP="$(date +%Y%m%d-%H%M%S)"
# CSVs and plots go under the per-job logs dir so the run is self-contained and
# the tree root needs no results/ or plots/ dirs.
RESULTS="${LOGDIR}/results"
PLOTS="${LOGDIR}/plots"

# --- Metrics capture (Prometheus sidecar) ------------------------------------
# Auto-on; set AIC_MONITORING=0 to skip.  AIC_METRICS_DIR is the Prometheus TSDB
# location -- defaults to logs/<job-id>/prometheus (job-id is the SLURM job, or
# "manual" off-Slurm); override with an NFS path to explore the run afterward.
# AIC_EXPORTERS=1 also launches the containerized node + AMD GPU exporters (for
# nodes without the host services); set 0 to rely on host-installed exporters
# and avoid :9100/:5000 clashes.  monitoring/monitoring-lib.sh owns its default
# and that of AIC_HSA_SNOOP_PID_MODE: 'host' off SPUR, and on SPUR, whose authz
# blocks --pid=host, this stack's lmcache namespace; vllm uses
# pid:service:lmcache, so both are visible there.
AIC_MONITORING="${AIC_MONITORING:-1}"
AIC_METRICS_DIR="${AIC_METRICS_DIR:-${REPO}/logs/${SLURM_JOB_ID:-manual}/prometheus}"
MON_COMPOSE="${REPO}/docker/docker-compose.yml"
MON_DIR="${REPO}/monitoring"

log() { printf '[cliff-job] %s\n' "$*" >&2; }
die() {
  printf '[cliff-job] ERROR: %s\n' "$*" >&2
  exit 1
}

# --- Dedicated-NVMe auto-detection (see the storage note near the top) --------
# The disk backing / (e.g. nvme0n1); used to exclude the root disk everywhere.
_root_disk() {
  local src
  src="$(findmnt -no SOURCE / 2>/dev/null)"
  [[ -n "${src}" ]] || return 0
  local pk
  pk="$(lsblk -no PKNAME "${src}" 2>/dev/null | head -1)"
  printf '%s\n' "${pk:-$(basename "${src}")}"
}

# Echo a base directory on a dedicated local NVMe (or nothing -> caller uses
# /tmp).  Logs go to stderr so stdout carries only the chosen path.
_detect_or_provision_nvme() {
  command -v lsblk >/dev/null 2>&1 || {
    log "  nvme-auto: lsblk missing; using /tmp" >&2
    return 0
  }
  command -v findmnt >/dev/null 2>&1 || {
    log "  nvme-auto: findmnt missing; using /tmp" >&2
    return 0
  }
  local rootdev
  rootdev="$(_root_disk)"
  log "  nvme-auto: root disk = ${rootdev:-unknown}" >&2

  # (1) Reuse an aic-lmcache volume already mounted at AIC_NVME_MOUNT.
  if mountpoint -q "${AIC_NVME_MOUNT}" 2>/dev/null; then
    log "  nvme-auto: reusing already-mounted ${AIC_NVME_MOUNT}" >&2
    printf '%s\n' "${AIC_NVME_MOUNT}"
    return 0
  fi

  # (2) Format + mount a raw, unmounted, non-root NVMe spare.
  local name fstype mnt cand="" szb
  while read -r name fstype mnt; do
    [[ "${name}" =~ ^nvme[0-9]+n[0-9]+$ ]] || continue
    [[ "${name}" == "${rootdev}" ]] && continue
    [[ -n "${fstype}" ]] && continue                                                # whole-disk has a fs -> not raw
    [[ -n "${mnt}" ]] && continue                                                   # disk itself mounted
    [[ "$(lsblk -rno NAME "/dev/${name}" 2>/dev/null | wc -l)" -eq 1 ]] || continue # has partitions
    grep -q "^/dev/${name}[[:space:]]" /proc/swaps 2>/dev/null && continue          # in swap
    szb="$(lsblk -brndo SIZE "/dev/${name}" 2>/dev/null | head -1)"
    [[ -n "${szb}" && "${szb}" -ge 100000000000 ]] || continue # >= ~100G
    cand="/dev/${name}"
    break
  done < <(lsblk -rndo NAME,FSTYPE,MOUNTPOINT 2>/dev/null)

  if [[ -n "${cand}" ]]; then
    log "  nvme-auto: raw spare ${cand} -> mkfs.ext4 (label ${AIC_NVME_LABEL}) + mount ${AIC_NVME_MOUNT}" >&2
    if sudo -n mkfs.ext4 -q -F -L "${AIC_NVME_LABEL}" "${cand}" >/dev/null 2>&1 &&
      sudo -n mkdir -p "${AIC_NVME_MOUNT}" >/dev/null 2>&1 &&
      sudo -n mount -o noatime "${cand}" "${AIC_NVME_MOUNT}" >/dev/null 2>&1; then
      sudo -n chown "$(id -u):$(id -g)" "${AIC_NVME_MOUNT}" >/dev/null 2>&1 ||
        sudo -n chmod 1777 "${AIC_NVME_MOUNT}" >/dev/null 2>&1 || true
      log "  nvme-auto: mounted ${cand} at ${AIC_NVME_MOUNT} (left mounted for reuse; 'sudo umount ${AIC_NVME_MOUNT}' to release)" >&2
      printf '%s\n' "${AIC_NVME_MOUNT}"
      return 0
    fi
    log "  nvme-auto: provisioning ${cand} failed (passwordless sudo required?); trying already-mounted NVMe" >&2
  fi

  # (3) Use a non-root NVMe filesystem that is already mounted somewhere.
  local target source fstype2 pk base=""
  while read -r target source fstype2; do
    case "${fstype2}" in ext4 | xfs) ;; *) continue ;; esac
    case "${target}" in / | /boot | /boot/* | /usr | /usr/* | /var | /var/* | /etc | /etc/* | /run | /run/* | /home) continue ;; esac
    pk="$(lsblk -no PKNAME "${source}" 2>/dev/null | head -1)"
    pk="${pk:-$(basename "${source}")}"
    [[ "${pk}" == nvme* ]] || continue
    [[ "${pk}" == "${rootdev}" ]] && continue
    [[ -w "${target}" ]] || continue
    base="${target}"
    break
  done < <(findmnt -rno TARGET,SOURCE,FSTYPE 2>/dev/null)
  if [[ -n "${base}" ]]; then
    log "  nvme-auto: using non-root mounted NVMe fs ${base}" >&2
    printf '%s\n' "${base}"
    return 0
  fi

  log "  nvme-auto: no dedicated NVMe found; falling back to node-local /tmp" >&2
  return 0
}

# Remove this user's aic-cliff.<job-id> dirs under $1 whose job is gone.  The
# EXIT trap removes a job's own, but SPUR SIGKILLs a scancel'd job ~4 s after
# its SIGTERM, which can cut that short and strand a 256 GB slab.  A dir is kept
# whenever the scheduler cannot be asked: squeue exits 0 and prints nothing only
# for a job that no longer exists.
_reap_stale_job_dirs() {
  local d id state
  for d in "$1"/aic-cliff.*; do
    [[ -d "${d}" && -O "${d}" ]] || continue
    id="${d##*.}"
    [[ "${id}" =~ ^[0-9]+$ && "${id}" != "${SLURM_JOB_ID:-}" ]] || continue
    state="$(squeue -h -j "${id}" -o %T 2>/dev/null)" || continue
    [[ -z "${state}" ]] || continue
    log "storage: removing ${d} (job ${id} is gone)"
    rm -rf "${d}" || log "storage: WARN: could not remove ${d}"
  done
}

# Finalize AIC_LOCAL_ROOT and the NVME/NFS/slab tier paths.
provision_storage() {
  if [[ -n "${_AIC_LOCAL_ROOT_PINNED}" || -n "${_AIC_NVME_DATA_PINNED}" ]]; then
    log "storage: honoring caller-pinned NVME_DATA/AIC_LOCAL_ROOT (auto-detect skipped)"
  elif [[ "${AIC_NVME_AUTO}" == "1" ]]; then
    log "storage: AIC_NVME_AUTO=1 -- detecting a dedicated local NVMe"
    local base
    base="$(_detect_or_provision_nvme)"
    if [[ -n "${base}" ]]; then
      _reap_stale_job_dirs "${base}"
      AIC_LOCAL_ROOT="${base}/aic-cliff.${SLURM_JOB_ID:-manual}"
    fi
  else
    log "storage: AIC_NVME_AUTO=0 -- using node-local /tmp on the root disk"
  fi
  AIC_LOCAL_ROOT="${AIC_LOCAL_ROOT:-/tmp/aic-cliff.${SLURM_JOB_ID:-manual}}"
  NVME_DATA="${NVME_DATA:-${AIC_LOCAL_ROOT}/nvme}"         # L2a AIS pool
  NFS_DATA="${NFS_DATA:-${AIC_LOCAL_ROOT}/nfs}"            # L2b POSIX pool (local stand-in)
  GDS_SLAB_DATA="${GDS_SLAB_DATA:-${AIC_LOCAL_ROOT}/slab}" # GDS L1 slab
}

# Detect the node's GPU arch (gfxNNNN) for default-model selection.  Prefer the
# host ROCm tools; if neither is on the host PATH, peek at KFD sysfs
# (gfx_target_version, e.g. 90402 -> gfx942, 110000 -> gfx1100).  Echoes the arch
# or nothing.
detect_gpu_arch() {
  local a v maj min stp
  a="$(rocm_agent_enumerator 2>/dev/null | grep -m1 -E '^gfx[0-9a-f]+')" &&
    [[ -n "${a}" ]] && {
    printf '%s' "${a}"
    return
  }
  a="$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-f]+')" &&
    [[ -n "${a}" ]] && {
    printf '%s' "${a}"
    return
  }
  for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    v="$(grep -m1 '^gfx_target_version ' "${f}" 2>/dev/null | awk '{print $2}')"
    [[ "${v}" =~ ^[0-9]+$ && "${v}" -gt 0 ]] || continue
    maj=$((v / 10000))
    min=$(((v / 100) % 100))
    stp=$((v % 100))
    printf 'gfx%d%x%x' "${maj}" "${min}" "${stp}"
    return
  done
}

# Choose VLLM_MODEL from the detected arch unless the caller pinned it.  Big-VRAM
# CDNA -> AIC_MODEL_BIG; everything else (incl. unknown/undetectable, played
# safe) -> AIC_MODEL_SMALL, except detection failure defaults to BIG to preserve
# the historical gfx942 behavior.
select_default_model() {
  if [[ -n "${VLLM_MODEL}" ]]; then
    log "model       : ${VLLM_MODEL} (pinned by caller)"
    return
  fi
  local arch
  arch="$(detect_gpu_arch)"
  case "${arch}" in
  gfx942 | gfx950)
    VLLM_MODEL="${AIC_MODEL_BIG}"
    log "model       : auto (${arch}, big-VRAM CDNA) -> ${VLLM_MODEL}"
    ;;
  gfx90a | gfx908 | gfx906 | gfx11?? | gfx12??)
    VLLM_MODEL="${AIC_MODEL_SMALL}"
    log "model       : auto (${arch}, small-VRAM) -> ${VLLM_MODEL}"
    ;;
  "")
    VLLM_MODEL="${AIC_MODEL_BIG}"
    log "model       : WARN could not detect GPU arch; defaulting to ${VLLM_MODEL} (set VLLM_MODEL to override)"
    ;;
  *)
    VLLM_MODEL="${AIC_MODEL_SMALL}"
    log "model       : auto (unrecognized arch ${arch}) -> conservative ${VLLM_MODEL}"
    ;;
  esac
}

log "host        : $(hostname)  job=${SLURM_JOB_ID:-manual}"
log "images      : vllm=${AIC_VLLM_IMAGE} lmcache=${AIC_LMCACHE_IMAGE}"
select_default_model
log "model HF_HOME: ${HF_HOME} (offline)"
provision_storage
log "local NVMe  : ${NVME_DATA}"
log "results     : ${RESULTS}"
command -v docker >/dev/null 2>&1 || die "docker not found on $(hostname)"
# REPO must be the aic-day-release tree (it is bind-mounted at /work so the
# benchmark can run benchmarks/run_cliff.py); fail early and clearly otherwise.
[[ -f "${REPO}/benchmarks/run_cliff.py" ]] ||
  die "benchmarks/run_cliff.py not found under REPO=${REPO}; submit from the aic-day-release/ dir (SLURM_SUBMIT_DIR)"

# Pre-create the compose log-mount dirs too, so docker doesn't auto-create them
# as root under the per-job logs tree (the lmcache/vllm services bind-mount these).
# The tier dirs are created here, as this user, for the same reason: lmcache runs
# as AIC_CONTAINER_USER, and a bind source docker creates is root's.  Under
# AIC_NVME_MOUNT they are this job's own; a caller-pinned path must already be
# writable by this user, which is checked here rather than at lmcache's EACCES.
_mkdir_tiers() {
    local d
    for d in "$@"; do
        mkdir -p "${d}" || die "cannot create ${d} as $(id -un)"
        [[ -w "${d}" ]] || die "${d} is not writable by $(id -un) (owner $(stat -c %U:%G "${d}")); lmcache runs as this user"
    done
}
# Removes the per-job tiers on any exit; the EXIT trap set once the stack exists
# calls it after removing the containers.
_rm_local_root() {
    rm -rf "${AIC_LOCAL_ROOT}" || log "WARN: could not remove ${AIC_LOCAL_ROOT}"
}
trap _rm_local_root EXIT
mkdir -p "${RESULTS}" "${PLOTS}" "${LOGDIR}/lmcache" "${LOGDIR}/vllm"
_mkdir_tiers "${NVME_DATA}" "${NVME_DATA}/lmcache" "${NFS_DATA}" "${GDS_SLAB_DATA}"
# Clean up leftover NIXL POSIX slot files from previous runs.  The NIXL POSIX
# backend scans the directory on create_backend(); with tens of thousands of
# stale .bin files from prior jobs the backend enters a bad state and
# prep_xfer_dlist fails with NIXL_ERR_NOT_FOUND even though the directory exists.
if [[ -d "${NVME_DATA}/lmcache" ]]; then
    _slot_count=$(ls "${NVME_DATA}/lmcache" 2>/dev/null | wc -l)
    if [[ "${_slot_count}" -gt 0 ]]; then
        log "cleaning ${_slot_count} leftover NIXL slot files from ${NVME_DATA}/lmcache"
        find "${NVME_DATA}/lmcache" -maxdepth 1 -name "*.bin" -delete \
            || log "WARN: could not clean slot files from ${NVME_DATA}/lmcache"
    fi
fi
[[ -d "${HF_HOME}/hub" ]] || die "HF cache not found at ${HF_HOME}/hub"

# --- Fetch images from shared storage when needed ----------------------------
# The build leaves a tarball or a .ref to its registry copy (see
# .slurm/image-dist-lib.sh).  aic_image_fetch pulls a .ref by digest, and reloads
# a tarball only when the node's image is absent, when the tarball is newer than
# what this node last loaded, or when AIC_FORCE_LOAD=1 -- so a rebuild is picked
# up automatically instead of a stale cached image being reused.
#
#   $1=image name:tag  $2=what follows the image's name in its artifact's: "-*"
#   for an arch-tagged build, "" for an exporter  $3=mode ("required" -> die if
#   no artifact; otherwise best-effort).  Returns 0 iff the image is present
#   afterward.
# shellcheck source=.slurm/image-dist-lib.sh
source "${REPO}/.slurm/image-dist-lib.sh"
load_image_if_needed() {
  local image="$1" stem mode="${3:-optional}" art
  stem="$(aic_image_stem "${image}")$2"
  if ! art="$(aic_image_artifact "${AIC_IMAGE_DIR}" "${stem}")"; then
    # No artifact, but the image is already here: use it, unless a required
    # image was asked to be reloaded.
    if docker image inspect "${image}" >/dev/null 2>&1 \
      && [[ "${mode}" != "required" || "${AIC_FORCE_LOAD:-0}" != "1" ]]; then
      return 0
    fi
    [[ "${mode}" == "required" ]] && die "image ${image} absent and no build artifact ${AIC_IMAGE_DIR}/${stem} (run the build first)"
    log "  ${image}: absent and no build artifact (${AIC_IMAGE_DIR}/${stem}); skipping"
    return 1
  fi
  aic_image_fetch cliff "${image}" "${art}" && return 0
  [[ "${mode}" == "required" ]] && die "could not load ${image} from ${art}"
  return 1
}

# Inference images (both required -- every arm runs vllm, and the kvd arms add the
# lmcache server).  `run-build-distribute.sh cliff` resolves the exact artifacts
# (<name>-<tag>-<arch>.ref or .tar.zst) and passes them as AIC_VLLM_ARTIFACT /
# AIC_LMCACHE_ARTIFACT, as accuracy-test does.  A manual run without them falls
# back to the newest <name>-* artifact, which cannot be made arch-aware.
_load_stack_image() { # $1=image name:tag  $2=exact artifact, or empty
  if [[ -n "$2" ]]; then
    aic_image_fetch cliff "$1" "$2" || die "could not load $1 from $2"
  else
    load_image_if_needed "$1" "-*" required
  fi
}
_load_stack_image "${AIC_VLLM_IMAGE}" "${AIC_VLLM_ARTIFACT:-}"
_load_stack_image "${AIC_LMCACHE_IMAGE}" "${AIC_LMCACHE_ARTIFACT:-}"
# The client is required too (every arm runs the bench).  Its artifact is
# arch-less, so the manual-run fallback looks for exactly <name>-<tag>.
if [[ -n "${AIC_CLIENT_ARTIFACT:-}" ]]; then
  aic_image_fetch cliff "${AIC_CLIENT_IMAGE}" "${AIC_CLIENT_ARTIFACT}" \
    || die "could not load ${AIC_CLIENT_IMAGE} from ${AIC_CLIENT_ARTIFACT}"
else
  load_image_if_needed "${AIC_CLIENT_IMAGE}" "" required
fi

# Monitoring sidecar images.  Load from the shared NFS tarball when present so
# compose never needs Docker Hub egress on a cold node.  Applies for all non-zero
# AIC_EXPORTERS modes (safe and 1).  load_image_if_needed finds each by its
# name:tag, the way dist-build names the files it saves.
# On a node with the batesste host service the fabric containers are port-skipped
# anyway; with neither, node-exporter's nvme/infiniband collectors still cover it
# -- see _monitoring_run_up.
if [[ "${AIC_EXPORTERS:-}" != "0" ]]; then
  # nvme/rdma fabric exporters (built by run-build-distribute.sh build-exporters)
  if [[ -z "${AIC_NVME_EXPORTER_IMAGE:-}" ]]; then
    _t="aic-nvme-exporter:latest"
    load_image_if_needed "${_t}" "" && export AIC_NVME_EXPORTER_IMAGE="${_t}"
  fi
  if [[ -z "${AIC_RDMA_EXPORTER_IMAGE:-}" ]]; then
    _t="aic-rdma-exporter:latest"
    load_image_if_needed "${_t}" "" && export AIC_RDMA_EXPORTER_IMAGE="${_t}"
  fi
  # AMD GPU device-metrics-exporter, at the tag compose pins (the one `make
  # dist-build-monitoring` saves).  Tarball saved to AIC_IMAGE_DIR by
  # dist-build-monitoring or manually.
  if [[ -z "${AIC_AMDGPU_EXPORTER_IMAGE:-}" ]]; then
    _t="$(bash "${REPO}/docker/scripts/aic-compose-default.sh" AIC_AMDGPU_EXPORTER_IMAGE)" \
      && load_image_if_needed "${_t}" "" && export AIC_AMDGPU_EXPORTER_IMAGE="${_t}"
  fi
  # hsa-snoop is part of the exporters-safe profile.  build-exporters saves it as
  # AIC_HSA_SNOOP_IMAGE (default aic-hsa-snoop:latest), whereas make exports
  # HSA_SNOOP_IMAGE=aic-hsa-snoop:<tag>, an image no build step produces here.
  # Advertise the loaded one only when it is actually present, as the smoke-test does.
  _t="${AIC_HSA_SNOOP_IMAGE:-aic-hsa-snoop:latest}"
  load_image_if_needed "${_t}" "" && export HSA_SNOOP_IMAGE="${_t}"
  # Prometheus, at the tag compose pins.  Pre-pull avoids 10+ min Docker Hub
  # download on fresh nodes; load_image_if_needed is a no-op when already present.
  if [[ -z "${AIC_PROM_IMAGE:-}" ]]; then
    _t="$(bash "${REPO}/docker/scripts/aic-compose-default.sh" AIC_PROM_IMAGE)" \
      && load_image_if_needed "${_t}" "" || true
  fi
fi

# --- Benchmark client env (offline HF cache) ---------------------------------
# The bench container joins the aic bridge and reaches vLLM by container name
# (the plot container needs no network).  The inference stack itself is launched via
# docker/docker-compose.yml (see the compose-stack setup block below), not raw
# docker run -- all container/GPU/cap flags now live in that compose file.
HF_ENV=(-e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_OFFLINE=1
  -e TRANSFORMERS_OFFLINE=1 -e VLLM_CACHE_ROOT=/hf/vllm
  -e ROCR_VISIBLE_DEVICES=0 -e PYTHONHASHSEED=0
  -e VLLM_TARGET_DEVICE=rocm
  -e AMDGCN_USE_BUFFER_OPS=0 -e MIOPEN_FIND_MODE=FAST
  # AITER unified attention: required so a KV connector (LMCache) can unify
  # gpt-oss's hybrid (sliding-window + full) KV-cache specs.  Without
  # VLLM_ROCM_USE_AITER=1 the ROCM_AITER_UNIFIED_ATTN backend is rejected and
  # vLLM falls back to TRITON_ATTN -> "Hybrid KV cache manager is disabled but
  # failed to convert the KV cache specs" at engine init.
  -e VLLM_ROCM_USE_AITER=${AIC_ROCM_USE_AITER})

# --- Compose stack (single source of truth: docker/docker-compose.yml) --------
# Every arm drives the SAME compose file.  The plain vram baseline starts only the
# `vllm-only` service (empty KV_TRANSFER_ARG; vllm proper runs in lmcache's
# namespaces, and lmcache is behind the `cache` profile).  The nvme/gds arms
# add `--profile cache`, so the standalone lmcache server runs and vllm connects
# to it with LMCacheMPConnector -- i.e. LMCache MP mode on every kvd arm.
# Per-arm topology (GDS slab vs AIS NVMe L2 vs local_disk) is selected
# through the env exported below; the arm functions flip GDS_MODE /
# AIC_L2_BACKEND / LMCACHE_L1_SIZE_GB / KV_TRANSFER_ARG before `compose up`.
COMPOSE_FILE="${REPO}/docker/docker-compose.yml"
compose() { docker compose -f "${COMPOSE_FILE}" "$@"; }

# Knobs the compose file interpolates (already resolved above).  ROCM_ARCH is only
# read by build.args, but compose interpolates it even on `up`, so keep it set.
# Export the two image refs explicitly: `make cliff-*` exports its own
# VLLM_IMAGE_REF/LMCACHE_IMAGE_REF into this job's environment, so the refs
# loaded above must override them.
export VLLM_IMAGE_REF="${AIC_VLLM_IMAGE}"
export LMCACHE_IMAGE_REF="${AIC_LMCACHE_IMAGE}"
export ROCM_ARCH="${ROCM_ARCH:-$(detect_gpu_arch)}"
# Resolve the GPU allocation instead of hardcoding host GPU 0.
source "${REPO}/monitoring/monitoring-lib.sh"
aic_resolve_gpu_visibility \
  || die "could not resolve the SPUR GPU allocation (refusing to default to GPU 0)"
export GPU="${AIC_ROCR_VISIBLE%%,*}"
export HF_HOME NVME_DATA NFS_DATA GDS_SLAB_DATA
aic_container_identity "${HF_HOME}" || die "could not resolve the container identity"
export LOG="${LOGDIR}" # lmcache/vllm container logs land under the job dir
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_MODEL VLM_MAX_MODEL_LEN
export VLM_ATTENTION_BACKEND VLM_KV_CACHE_DTYPE
export AIC_ROCM_USE_AITER
export LMCACHE_PORT LMCACHE_NVME_POOL LMCACHE_NFS_POOL
export AIC_NIXL_BACKEND
export LMCACHE_NIXL_POSIX_POOL LMCACHE_L2_PREFETCH_MAX_IN_FLIGHT
export AIC_HSA_SNOOP_PID_MODE
# RoPE override (YaRN etc.) applied to ALL arms via vLLM --hf-overrides.  Single-
# quote the JSON so compose's shlex splitting keeps the inner double quotes.
# Keep a caller-supplied value: compose documents VLLM_EXTRA_ARGS as a user knob
# ("extra vllm args appended verbatim"), and clobbering it here silently dropped
# anything the caller passed -- there was no way to hand a cliff run a
# model-specific flag such as --enforce-eager.
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
[[ -n "${VLM_ROPE_SCALING}" ]] &&
  VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS} --hf-overrides '{\"rope_scaling\": ${VLM_ROPE_SCALING}}'"
export VLLM_EXTRA_ARGS
# Cliff preset, quieter than compose's INFO: a sweep logs every request.
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
# The MP server's --l1-size-gb is the DRAM L1 (nvme arm) OR the hipFile slab size
# (gds arm).  The cliff sizes these from two different knobs, so preserve the
# original LMCACHE_L1_SIZE_GB (the gds slab) here and derive the nvme DRAM L1 from
# LMCACHE_MAX_LOCAL_CPU_SIZE per arm (see run_arm_kvd).
AIC_GDS_SLAB_GB="${LMCACHE_L1_SIZE_GB}"

# --- Helpers -----------------------------------------------------------------
wait_ready() { # $1=container $2=container-port $3=timeout_s
  local ctr="$1" port="$2" timeout="${3:-${AIC_VLLM_READY_TIMEOUT:-1200}}" waited=0
  log "waiting for vLLM on ${ctr}:${port} (up to ${timeout}s)"
  while ((waited < timeout)); do
    if aic_probe "${ctr}" "${port}" /v1/models; then
      log "vLLM :${port} is ready (${waited}s)"
      return 0
    fi
    # Fail fast once the container is gone.  vLLM that died during engine init
    # is never coming back, and burning the full 1200s per arm buries the real
    # error 20 minutes deep in the log -- e.g. job 151136, where another tenant
    # on the node held 213 GiB of the GPU and vLLM exited immediately with
    # "Free memory on device cuda:0 (74.53/287.98 GiB) ... less than desired
    # GPU memory utilization (0.9, 259.19 GiB)".
    local state
    state="$(docker inspect -f '{{.State.Running}}' "${ctr}" 2>/dev/null || echo missing)"
    if [[ "${state}" != "true" ]]; then
      log "vLLM container ${ctr} is no longer running (state=${state}) after ${waited}s; not waiting out the timeout"
      return 1
    fi
    sleep 10
    waited=$((waited + 10))
  done
  return 1
}

run_bench() { # $1=arm $2=vLLM container $3=out_csv $4=extra args...
  local arm="$1" endpoint out="$3"
  # By the name that owns the container's netns (<stack>-lmcache on the kvd
  # arms), not the aic-vllm alias, which an emulator on the stack's bridge also
  # answers to.
  endpoint="$(aic_bridge_url "$2" "${VLLM_ENDPOINT_PORT}")" || return 1
  shift 3
  log "running sweep: arm=${arm} endpoint=${endpoint} -> ${out}"
  local -a shape=()
  [[ -n "${BENCH_ISL}" ]] && shape+=(--isl "${BENCH_ISL}")
  [[ -n "${BENCH_SHARED_TOK}" ]] && shape+=(--shared-prefix-tokens "${BENCH_SHARED_TOK}")
  [[ -n "${BENCH_CONCUR}" ]] && shape+=(--concurrencies "${BENCH_CONCUR}")
  [[ -n "${BENCH_ITERS}" ]] && shape+=(--iters "${BENCH_ITERS}")
  # --init: python as PID 1 ignores the SIGTERM docker run forwards, so on
  # scancel this would block the EXIT trap until SPUR's SIGKILL (job 282399).
  # As the stack's own identity: the CSV lands in this job's log tree as the
  # submitting user, and the HF cache is read through its group.
  docker run --rm --init --network "${AIC_STACK}" --user "${AIC_CONTAINER_USER}" \
    -v "${REPO}":/work -w /work \
    -v "${HF_HOME}":/hf "${HF_ENV[@]}" \
    --entrypoint python3 "${AIC_IMAGE}" \
    benchmarks/run_cliff.py \
    --endpoint "${endpoint}" \
    --model "${VLLM_MODEL}" \
    --arm "${arm}" \
    ${shape[@]+"${shape[@]}"} \
    --prefix-mode "${BENCH_PREFIX_MODE}" \
    --warmup-iters 1 \
    --out "${LOGDIR_REL}/results/$(basename "${out}")" "$@"
}

# Pre-launch cleanup: drop any leftover container WITHOUT capturing its log --
# it belongs to a previous run, and capturing here would pollute this job's dir
# with a stale container-<name>.log (until the real teardown overwrites it).
rm_containers() { docker rm -f "$@" >/dev/null 2>&1 || true; }

# Teardown: capture the compose services' full stdout/stderr into the per-job logs
# dir before tearing the stack down.  The compute node is ephemeral, so the logs
# are lost otherwise -- and Prometheus captures metrics, not container stdout
# (vLLM/LMCache/NIXL startup errors, stack traces, AIS debug lines live here).
# Each arm's capture is named for the arm: every arm tears down the same services,
# so a shared name left only the last arm's (empty, for vllm-only) log behind.
# `compose down` removes containers + the bridge network.
stop_stack() { # $1=arm  $2...=the services the arm started
  local arm="$1" svc c
  shift
  # Capture each service's logs before teardown (bounded).
  for svc in "$@"; do
    # `timeout` runs a program, not the compose() shell function.
    timeout 30 docker compose -f "${COMPOSE_FILE}" logs \
        --no-color --no-log-prefix "${svc}" >"${LOGDIR}/container-aic-${svc}-${arm}.log" 2>&1 || true
  done
  # vLLM + lmcache run in a SHARED PID namespace (required for cross-container HIP
  # IPC KV registration).  That prevents docker from reaping vLLM's EngineCore
  # children, so a plain `compose down`/`docker rm` HANGS.  Force-kill the stack's
  # processes first, then tear the now-empty containers down.  The pkill is by
  # process name, not stack, so it reaches whatever the job's user may signal.
  pkill -9 -f 'vllm.entrypoints.openai' 2>/dev/null || true
  pkill -9 -f 'EngineCore' 2>/dev/null || true
  pkill -9 -f 'lmcache server' 2>/dev/null || true
  sleep 2
  timeout 60 docker compose -f "${COMPOSE_FILE}" --profile cache --profile vllm-only \
      down --remove-orphans --timeout 5 >/dev/null 2>&1 || true
  for c in "${AIC_STACK}-vllm-only-gpu${GPU}" "${AIC_STACK}-vllm-gpu${GPU}" "${AIC_STACK}-lmcache"; do
    timeout 30 docker rm -f "${c}" >/dev/null 2>&1 || true; done
}

# --- Run record (logs/<job-id>/run-config.json) ------------------------------
# What each arm actually ran with, read back from its live containers rather than
# from the knobs above, so the cliff page (benchmarks/cliff_to_html.py) describes
# the run itself and cannot drift from it: vLLM's argv, the LMCache server's argv
# (and config file, if any), the host storage behind each LMCache mount, the
# images, and the GPU vLLM sees.  The sweep's own arguments sit beside each CSV.
declare -A ARM_CONFIG # arm key (as in the CSV name) -> JSON object
GPU_INFO_JSON=""      # {"name", "arch", "vram_bytes"} of vLLM's first GPU
GPU_NAME=""

_json_str() {
  local s="${1//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\t'/ }"
  printf '"%s"' "${s//$'\n'/ }"
}

# The LMCache server's argv and the text of its LMCACHE_CONFIG_FILE.  Found by
# scanning /proc, as the compose entrypoint is a shell that execs the server.
_LMCACHE_PROC_PY='
import json, os
for pid in sorted((p for p in os.listdir("/proc") if p.isdigit()), key=int):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = f.read().decode().split("\0")[:-1]
        with open(f"/proc/{pid}/environ", "rb") as f:
            env = dict(e.split("=", 1) for e in f.read().decode().split("\0") if "=" in e)
    except OSError:
        continue
    if "server" in argv and any(os.path.basename(a) == "lmcache" for a in argv[:2]):
        cfg = env.get("LMCACHE_CONFIG_FILE")
        text = open(cfg).read() if cfg and os.path.isfile(cfg) else None
        print(json.dumps({"argv": argv, "config_file": text}))
        break
'
_GPU_PY='
import json, torch
p = torch.cuda.get_device_properties(0)
print(json.dumps({"name": p.name, "arch": p.gcnArchName.split(":")[0],
                  "vram_bytes": p.total_memory}))
'

# {"fstype", "source", "nvme_disks"} for the filesystem holding host path $1.
_storage_json() {
  local src fstype nvme
  src="$(findmnt -no SOURCE -T "$1" 2>/dev/null)"
  src="${src%%[*}" # a bind mount reports /dev/x[/subdir]
  fstype="$(findmnt -no FSTYPE -T "$1" 2>/dev/null)"
  # NVMe disks under it, through any dm-crypt/LVM/stripe layers.
  nvme="$(lsblk -snro NAME,TYPE "${src}" 2>/dev/null |
    awk '$2 == "disk" && $1 ~ /^nvme/ { print $1 }' | sort -u | wc -l)"
  printf '{"fstype": %s, "source": %s, "nvme_disks": %s}' \
    "$(_json_str "${fstype}")" "$(_json_str "${src}")" "$(_json_str "${nvme}")"
}

# {"image", "image_id"} of container $1.
_image_json() {
  local ref="" id=""
  IFS=$'\t' read -r ref id < <(docker inspect -f '{{.Config.Image}}{{"\t"}}{{.Image}}' "$1" 2>/dev/null)
  printf '"image": %s, "image_id": %s' "$(_json_str "${ref}")" "$(_json_str "${id}")"
}

capture_arm_config() { # $1=arm key  $2=vLLM container  $3=LMCache container (kvd arms)
  local key="$1" vllm="$2" lmc="${3:-}" args rec dest src sep=""
  if [[ -z "${GPU_INFO_JSON}" ]]; then
    GPU_INFO_JSON="$(timeout 300 docker exec "${vllm}" python3 -c "${_GPU_PY}" 2>/dev/null)" ||
      log "WARN: could not query the GPU from ${vllm}; the page will omit its VRAM"
    [[ "${GPU_INFO_JSON}" =~ \"name\":\ \"([^\"]*)\" ]] && GPU_NAME="${BASH_REMATCH[1]}"
    [[ -n "${GPU_NAME}" ]] && log "gpu         : ${GPU_NAME}"
  fi
  args="$(docker inspect -f '{{json .Config.Cmd}}' "${vllm}" 2>/dev/null)"
  rec="{\"vllm\": {$(_image_json "${vllm}"), \"args\": ${args:-null}}"
  if [[ -n "${lmc}" ]]; then
    args="$(timeout 60 docker exec "${lmc}" python3 -c "${_LMCACHE_PROC_PY}" 2>/dev/null)"
    [[ -n "${args}" ]] || log "WARN: could not read the LMCache server's argv from ${lmc}"
    rec+=", \"lmcache\": {$(_image_json "${lmc}"), \"process\": ${args:-null}, \"storage\": {"
    while IFS=$'\t' read -r dest src; do
      [[ "${dest}" == /data/* ]] || continue
      rec+="${sep}$(_json_str "${dest}"): $(_storage_json "${src}")"
      sep=", "
    done < <(docker inspect -f '{{range .Mounts}}{{.Destination}}{{"\t"}}{{.Source}}{{"\n"}}{{end}}' "${lmc}" 2>/dev/null)
    rec+="}}"
  fi
  ARM_CONFIG["${key}"]="${rec}}"
}

write_run_config() {
  local key sep=""
  {
    printf '{\n  "gpu": %s,\n  "arms": {' "${GPU_INFO_JSON:-null}"
    for key in vram_only kvd_v2-nvme kvd_v2-gds; do
      [[ -n "${ARM_CONFIG[${key}]:-}" ]] || continue
      printf '%s\n    %s: %s' "${sep}" "$(_json_str "${key}")" "${ARM_CONFIG[${key}]}"
      sep=","
    done
    printf '\n  }\n}\n'
  } >"${LOGDIR}/run-config.json"
}

# --- Metrics-capture sidecar (Prometheus + optional exporters) ---------------
# The exporter/Prometheus stand-up, health checks, and teardown live in a shared
# lib so the cliff sweep and the build smoke-test (run-build-distribute.sh) drive
# metrics identically.  The lib's functions read log(), AIC_IMAGE, MON_DIR,
# AIC_METRICS_DIR, MON_COMPOSE, AIC_MONITORING -- all defined above (the lib
# defaults AIC_EXPORTERS).
source "${REPO}/monitoring/monitoring-lib.sh"
# The whole stack (arms + metrics) is docker compose v2 only -- install the plugin
# user-locally if the node lacks it (ensure_compose lives in monitoring-lib.sh).
ensure_compose || die "docker compose unavailable and could not be installed"
# Remove every container this job starts, on any exit (the NFS TSDB is kept).
# They are dockerd's, not the job's, so a scancel'd or timed-out job otherwise
# leaves them running, vLLM still holding its GPU (job 279409).  SPUR SIGKILLs the
# job ~4s after its SIGTERM (probe job 282335), too soon for stop_monitoring's
# graceful `docker stop`, so this is one parallel `docker rm -f`, and then the
# now-empty network, which nothing else would remove.
trap 'rm_containers "${AIC_STACK}-vllm-only-gpu${GPU}" "${AIC_STACK}-vllm-gpu${GPU}" \
  "${AIC_STACK}-lmcache" "${AIC_STACK}-lmcache-coordinator" "${MON_CONTAINERS[@]}"
  aic_release_network; _rm_local_root' EXIT

# =============================================================================
# Arm A — vram_only : plain vLLM baseline, no LMCache connector
# =============================================================================
# The vllm-only service with an empty KV_TRANSFER_ARG: vLLM alone, on the aic
# bridge with its own IPC and PID namespaces (vllm proper lives in lmcache's).
VRAM_CSV="${RESULTS}/cliff-vram_only-${STAMP}.csv"
run_arm_vram() {
  rm_containers "${AIC_STACK}-vllm-only-gpu${GPU}" "${AIC_STACK}-vllm-gpu${GPU}" "${AIC_STACK}-lmcache"
  log "=== Arm A (vram_only): plain vLLM (no LMCache) on :${VLLM_ENDPOINT_PORT} ==="
  export KV_TRANSFER_ARG="" # no connector -> plain VRAM-prefix-cache-only vLLM
  export GDS_MODE=""
  if ! compose --profile vllm-only up -d vllm-only; then
    log "Arm A: compose up vllm failed"
    stop_stack vram_only vllm-only
    return 1
  fi
  if ! wait_ready "${AIC_STACK}-vllm-only-gpu${GPU}" "${VLLM_ENDPOINT_PORT}"; then
    log "Arm A: server never became ready; last logs:"
    compose logs --tail 40 --no-color vllm-only 2>&1 | sed 's/^/    /'
    stop_stack vram_only vllm-only
    return 1
  fi
  capture_arm_config vram_only "${AIC_STACK}-vllm-only-gpu${GPU}"
  # The same per-c warmup as the kvd arms, so every arm starts each concurrency
  # with its own c prefixes cached.  No prefix-cache reset: VRAM is this arm's
  # only cache tier, and emptying it would measure pure recompute.
  run_bench vram_only "${AIC_STACK}-vllm-only-gpu${GPU}" "${VRAM_CSV}" --warmup-at-each-c \
    --warmup-waves-per-c "${AIC_CLIFF_WARMUP_WAVES}" \
    --post-warmup-sleep-s "${POST_WARMUP_SLEEP_S}"
  local rc=$?
  stop_stack vram_only vllm-only
  return $rc
}

# =============================================================================
# Arm B — kvd_v2 : LMCache MP mode (standalone lmcache server + LMCacheMPConnector)
#   mode "nvme" -> DRAM L1 + NIXL POSIX NVMe L2 (AIC_L2_BACKEND=nixl: AIS NVMe
#                  L2, hipFile P2PDMA, + POSIX L2b).
#                  AIC_L2_BACKEND=local_disk swaps the L2 for LMCache's native
#                  LocalDiskBackend (POSIX .pt-per-chunk) via a mounted config.
#   mode "gds"  -> hipFile GDS NVMe slab as L1 (GDS_MODE=1).
# Both arms run the SAME compose stack (--profile cache): a standalone lmcache
# server and a vLLM that reaches it over gRPC with LMCacheMPConnector -- the
# canonical MP topology, identical to `make up`.  The kernel mounts, IPC_LOCK,
# memlock/nofile ulimits, and NIXL telemetry env all live in the compose file.
# =============================================================================

# local_disk L2 config for the MP lmcache server (mounted at /config/lmcache.yml
# via LMCACHE_CONFIG_FILE_HOST).  DRAM L1 is set by --l1-size-gb (compose), so the
# file carries only the disk tier + hashing.  use_odirect=false -> buffered
# (page cache); true -> O_DIRECT.
write_lmcache_localdisk_config() {
  cat >"${LOGDIR}/lmcache-localdisk.yml" <<YML
# Generated by run-cliff.sbatch (kvd_v2 nvme arm, local_disk L2) -- native LocalDiskBackend (POSIX).
chunk_size: 256
local_disk: "file:///data/nvme/lmcache-disk"
max_local_disk_size: ${AIC_LOCAL_DISK_SIZE_GB}
save_decode_cache: true
pre_caching_hash_algorithm: sha256_cbor
extra_config:
  use_odirect: ${AIC_L2_ODIRECT}
YML
}

run_arm_kvd() { # $1=mode(nvme|gds) $2=out_csv
  local mode="$1" out="$2"
  log "=== Arm B (kvd_v2, mode=${mode}) — LMCache MP connector ==="
  rm_containers "${AIC_STACK}-vllm-gpu${GPU}" "${AIC_STACK}-lmcache"

  # MP connector arg for vLLM (+ optional kv_load_failure_policy).  Single-quote
  # the JSON so compose's shlex splitting preserves the inner double quotes.
  local _fp=""
  [[ -n "${AIC_KV_LOAD_FAILURE_POLICY}" ]] && _fp=",\"kv_load_failure_policy\":\"${AIC_KV_LOAD_FAILURE_POLICY}\""
  # heartbeat_interval: lmcache pings the server every N seconds to detect crashes.
  # Default 10s means a single missed ping during POSIX write-queue saturation triggers
  # an unhealthy→recovery cycle which rebuilds IPC handles and causes a stale-handle
  # crash (hipErrorInvalidValue) in any in-flight future from the pre-recovery session.
  # Set high enough that transient write delays (warmup at c=32: up to 600s) don't
  # falsely trigger recovery. Real crashes will still be detected once vLLM stops
  # responding entirely (the request channel closes cleanly on process exit).
  local _hb="${LMCACHE_HEARTBEAT_INTERVAL:-900}"
  export KV_TRANSFER_ARG="--kv-transfer-config '{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\"${_fp},\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"grpc://aic-lmcache\",\"lmcache.mp.port\":${LMCACHE_PORT},\"lmcache.mp.use_vmm_api\":false,\"lmcache.mp.heartbeat_interval\":${_hb}}}'"
  export VLLM_IPC_MODE=service:lmcache # join lmcache IPC ns for cross-container HIP IPC
  export VLLM_PID_MODE=service:lmcache # share lmcache PID ns for cross-container HIP IPC
  export VLLM_NETWORK_MODE="container:${AIC_STACK}-lmcache" # HIP IPC's socket is per network ns

  local _l2desc
  if [[ "${mode}" == "gds" ]]; then
    export GDS_MODE=1
    export AIC_L2_BACKEND=nixl                     # unused in GDS mode
    export LMCACHE_L1_SIZE_GB="${AIC_GDS_SLAB_GB}" # hipFile slab size
    unset LMCACHE_CONFIG_FILE LMCACHE_CONFIG_FILE_HOST
    _l2desc="hipFile GDS NVMe slab L1 (${LMCACHE_L1_SIZE_GB}GB)"
  else
    export GDS_MODE=""
    export AIC_L2_BACKEND="${AIC_L2_BACKEND}"
    # DRAM L1 for the MP server: the tuned DRAM-L1 size when local_cpu is on,
    # else the default L1 (a modest server-side DRAM tier in front of the L2).
    if [[ "${AIC_LOCAL_CPU}" == "true" ]]; then
      export LMCACHE_L1_SIZE_GB="${LMCACHE_MAX_LOCAL_CPU_SIZE}"
    else
      export LMCACHE_L1_SIZE_GB="${AIC_GDS_SLAB_GB}"
    fi
    if [[ "${AIC_L2_BACKEND}" == "local_disk" ]]; then
      mkdir -p "${NVME_DATA}/lmcache-disk"
      write_lmcache_localdisk_config
      export LMCACHE_CONFIG_FILE_HOST="${LOGDIR}/lmcache-localdisk.yml"
      export LMCACHE_CONFIG_FILE=/config/lmcache.yml
      _l2desc="LMCache native LocalDiskBackend L2 (POSIX, $([[ "${AIC_L2_ODIRECT}" == true ]] && echo O_DIRECT || echo buffered), DRAM L1 ${LMCACHE_L1_SIZE_GB}GB)"
    else
      unset LMCACHE_CONFIG_FILE LMCACHE_CONFIG_FILE_HOST
      if [[ "${AIC_NIXL_BACKEND}" == "POSIX" ]]; then
        _l2desc="NIXL POSIX NVMe L2 (DRAM L1 ${LMCACHE_L1_SIZE_GB}GB, pool ${LMCACHE_NIXL_POSIX_POOL}, ${_posix_knobs_log})"
      else
        _l2desc="NIXL AIS NVMe L2 + POSIX L2b (DRAM L1 ${LMCACHE_L1_SIZE_GB}GB, pool ${LMCACHE_NVME_POOL})"
      fi
    fi
  fi
  log "  stack: standalone lmcache server (${_l2desc}) + vLLM LMCacheMPConnector on :${VLLM_ENDPOINT_PORT}"

  # `compose up` waits for lmcache's healthcheck before starting vllm
  # (depends_on: service_healthy), so no manual inter-container sleep is needed.
  if ! compose --profile cache up -d; then
    log "kvd/${mode}: compose up failed; last logs:"
    compose logs --tail 40 --no-color lmcache 2>&1 | sed 's/^/  [lmcache] /'
    compose logs --tail 40 --no-color vllm 2>&1 | sed 's/^/  [vllm]    /'
    stop_stack "kvd_${mode}" vllm lmcache
    return 1
  fi
  if ! wait_ready "${AIC_STACK}-vllm-gpu${GPU}" "${VLLM_ENDPOINT_PORT}"; then
    log "kvd/${mode}: server never became ready; last logs:"
    compose logs --tail 40 --no-color lmcache 2>&1 | sed 's/^/  [lmcache] /'
    compose logs --tail 60 --no-color vllm 2>&1 | sed 's/^/  [vllm]    /'
    stop_stack "kvd_${mode}" vllm lmcache
    return 1
  fi
  capture_arm_config "kvd_v2-${mode}" "${AIC_STACK}-vllm-gpu${GPU}" "${AIC_STACK}-lmcache"
  # Continuous container log streaming: capture lmcache + vllm stdout into
  # per-run log files with timestamps throughout the arm, not just at teardown.
  # The background tail is killed by stop_stack via the containers being removed.
  log "streaming container logs -> ${LOGDIR}/lmcache/ and ${LOGDIR}/vllm/"
  mkdir -p "${LOGDIR}/lmcache" "${LOGDIR}/vllm"
  docker logs -f --timestamps "${AIC_STACK}-lmcache" \
    >>"${LOGDIR}/lmcache/lmcache-stream.log" 2>&1 &
  _lmcache_log_pid=$!
  docker logs -f --timestamps "${AIC_STACK}-vllm-gpu${GPU}" \
    >>"${LOGDIR}/vllm/vllm-stream.log" 2>&1 &
  _vllm_log_pid=$!

  # Per-c warmup + drain: required for per_client mode and async-save kvd.
  # post-warmup-sleep (POST_WARMUP_SLEEP_S, defaulted above) must cover the POSIX
  # write queue drain time for the current concurrency, so iter 0 sees a warm,
  # settled cache rather than write-queue back-pressure.
  # The GPU prefix cache is emptied before each timed iter so the iter is served
  # by this arm's LMCache tiers, not by VRAM hits the warmup or last iter left.
  local -a _reset=()
  [[ "${AIC_CLIFF_RESET_PREFIX_CACHE}" == 1 ]] && _reset=(--reset-prefix-cache)
  run_bench kvd_v2 "${AIC_STACK}-vllm-gpu${GPU}" "${out}" --warmup-at-each-c \
    --warmup-waves-per-c "${AIC_CLIFF_WARMUP_WAVES}" \
    --post-warmup-sleep-s "${POST_WARMUP_SLEEP_S}" "${_reset[@]}"
  local rc=$?
  kill "${_lmcache_log_pid}" "${_vllm_log_pid}" 2>/dev/null || true
  stop_stack "kvd_${mode}" vllm lmcache
  return $rc
}

# =============================================================================
# Run all arms; a failure in one is logged but does not abort the others.
# =============================================================================
KVD_NVME_CSV="${RESULTS}/cliff-kvd_v2-nvme-${STAMP}.csv"
KVD_GDS_CSV="${RESULTS}/cliff-kvd_v2-gds-${STAMP}.csv"
declare -A STATUS

# Pre-pull the Prometheus image so start_monitoring doesn't block on a Docker Hub
# download (prom/prometheus is ~75 MB; on a cold node this adds 10+ minutes before
# the first arm starts).  docker pull is a no-op when the image is already present.
if _prom_img="${AIC_PROM_IMAGE:-$(bash "${REPO}/docker/scripts/aic-compose-default.sh" AIC_PROM_IMAGE)}"; then
  log "pre-pulling ${_prom_img} (no-op if cached)..."
  docker pull "${_prom_img}" >/dev/null 2>&1 && log "  ${_prom_img}: ready" \
      || log "  WARN: pull failed for ${_prom_img} (will try again at compose up)"
fi

# Bring up the Prometheus metrics-capture sidecar before the first arm so it
# scrapes the whole sweep; torn down via the EXIT trap (TSDB retained on NFS).
start_monitoring

# Run only the arms named in AIC_CLIFF_ARMS (comma list of vram,nvme,gds).
_arm_on() { case ",${AIC_CLIFF_ARMS}," in *",$1,"*) return 0 ;; *) return 1 ;; esac }
for _a in ${AIC_CLIFF_ARMS//,/ }; do
  case "${_a}" in vram | nvme | gds) ;; *) die "unknown arm '${_a}' in AIC_CLIFF_ARMS (valid: vram,nvme,gds)" ;; esac
done
log "arms        : ${AIC_CLIFF_ARMS}"
log "isl/prefix  : ISL=${BENCH_ISL:-run_cliff.py default} shared=${BENCH_SHARED_TOK:-run_cliff.py default} max_model_len=${VLM_MAX_MODEL_LEN}${VLM_ROPE_SCALING:+ rope_scaling=${VLM_ROPE_SCALING}}"
# Tier sizing — echo the EFFECTIVE values so a mis-propagated override is visible.
# LMCACHE_NVME_POOL is a SLOT count (~4.5 MiB/slot for Qwen2.5-3B); 4096 slots ≈ 18 GiB
# is far too small for long-ISL working sets (a silent 4096 caused the c>=32 cliff
# collapse in jobs 67536798/67537066 — the LMCACHE_NVME_POOL override didn't land).
# In MP mode the DRAM L1 is --l1-size-gb (nvme arm: max_local_cpu_size when
# local_cpu=true, else the default) and the slab is --l1-size-gb (gds arm).
if [[ "${AIC_NIXL_BACKEND}" == "POSIX" ]]; then
  _nvme_pool_log="${LMCACHE_NIXL_POSIX_POOL} slots ${_posix_knobs_log}"
else
  _nvme_pool_log="${LMCACHE_NVME_POOL} slots (~$((LMCACHE_NVME_POOL * 45 / 10 / 1024)) GiB)"
fi
log "tiers       : l2_backend=${AIC_L2_BACKEND} nixl_backend=${AIC_NIXL_BACKEND} local_cpu=${AIC_LOCAL_CPU} dram_l1(nvme)=${LMCACHE_MAX_LOCAL_CPU_SIZE}GB nvme_pool=${_nvme_pool_log} gds_slab=${AIC_GDS_SLAB_GB}GB local_disk=${AIC_LOCAL_DISK_SIZE_GB}GB(odirect=${AIC_L2_ODIRECT})"

if _arm_on vram; then run_arm_vram && STATUS[vram_only]=ok || STATUS[vram_only]=FAIL; else STATUS[vram_only]=skip; fi
if _arm_on nvme; then run_arm_kvd nvme "${KVD_NVME_CSV}" && STATUS[kvd_nvme]=ok || STATUS[kvd_nvme]=FAIL; else STATUS[kvd_nvme]=skip; fi
if _arm_on gds; then run_arm_kvd gds "${KVD_GDS_CSV}" && STATUS[kvd_gds]=ok || STATUS[kvd_gds]=FAIL; else STATUS[kvd_gds]=skip; fi
write_run_config

# --- Plot: baseline vs each kvd backend separately ---------------------------
# Both kvd runs carry arm="kvd_v2", so each is plotted in its own output dir to
# keep the backends distinct, with the shared vram_only baseline overlaid when
# present.  Any arm can be skipped: run_plot drops CSVs that don't exist and
# plots whatever remains (plot_cliff.py already handles one-or-more arms), so a
# single-arm run still produces a chart instead of being silently skipped.
run_plot() { # $1=out_subdir  $2=kvd_v2 legend label  $3..=candidate CSV paths (absolute)
  local sub="$1" label="$2"
  shift 2
  local -a inputs=() csv
  for csv in "$@"; do
    [[ -s "${csv}" ]] && inputs+=("${LOGDIR_REL}/results/$(basename "${csv}")")
  done
  ((${#inputs[@]})) || {
    log "plot ${sub}: no CSVs, skipping"
    return
  }
  mkdir -p "${PLOTS}/${sub}"
  docker run --rm --init --network none --user "${AIC_CONTAINER_USER}" \
    -v "${REPO}":/work -w /work \
    --entrypoint python3 "${AIC_IMAGE}" \
    benchmarks/plot_cliff.py \
    --input "${inputs[@]}" \
    --arm-labels "kvd_v2=${label}" \
    --title-suffix "${VLLM_MODEL}${GPU_NAME:+ on ${GPU_NAME}}" \
    --output-dir "${LOGDIR_REL}/plots/${sub}" &&
    log "plots (${sub}) -> ${PLOTS}/${sub}" || log "plot ${sub}: failed"
}
# Plot each kvd backend that produced a CSV, baseline optional.  If only the
# vram arm ran, still emit the baseline-only cliff chart.
# Both backends write arm=kvd_v2, so each plot names its own in the legend
# (the same labels benchmarks/cliff_to_html.py uses; no commas, --arm-labels splits on them).
[[ -s "${KVD_NVME_CSV}" ]] &&
  run_plot nvme "AIC NVMe (DRAM L1 + NVMe L2 via LMCache)" "${VRAM_CSV}" "${KVD_NVME_CSV}"
[[ -s "${KVD_GDS_CSV}" ]] &&
  run_plot gds "AIC GDS (hipFile NVMe slab via LMCache)" "${VRAM_CSV}" "${KVD_GDS_CSV}"
if [[ ! -s "${KVD_NVME_CSV}" && ! -s "${KVD_GDS_CSV}" && -s "${VRAM_CSV}" ]]; then
  run_plot vram "" "${VRAM_CSV}"
fi


log "===================== SUMMARY ====================="
for k in vram_only kvd_nvme kvd_gds; do log "  ${k}: ${STATUS[$k]:-?}"; done
log "  CSVs  : ${RESULTS}"
log "  plots : ${PLOTS}/{vram,nvme,gds} (per arm that ran)"
[[ "${AIC_MONITORING}" == "1" ]] && log "  metrics: ${AIC_METRICS_DIR} (Prometheus TSDB)"
log "==================================================="
# Fail the job if any arm that actually ran failed; skipped arms don't count.
rc=0
for k in vram_only kvd_nvme kvd_gds; do [[ "${STATUS[$k]:-skip}" == FAIL ]] && rc=1; done
exit "${rc}"
