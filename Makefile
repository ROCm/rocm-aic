# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# This tree is self-contained:
REPO_ROOT := $(CURDIR)

IMAGE_NAME       ?= rocm-aic
VLLM_IMAGE_NAME  ?= aic-vllm
LMCACHE_IMAGE_NAME ?= aic-lmcache
override AIC_VERSION := $(strip $(file <$(REPO_ROOT)/VERSION))

# Detect ROCM_ARCH early (before _IMAGE_TAG) so the tag script can decide
# whether to include FlashAttention (CDNA-only).  Command-line overrides win.
_ROCM_ARCH_DETECTED := $(shell rocm_agent_enumerator 2>/dev/null | grep -E '^gfx' | head -1)
ROCM_ARCH := $(if $(strip $(ROCM_ARCH)),$(strip $(ROCM_ARCH)),$(_ROCM_ARCH_DETECTED))

# PyTorch, vLLM, and all deps are source-built; PYTORCH_REF, VLLM_REF, and
# LLM_EMU_REF are the key version knobs.  hipFile ships in the ROCm base image.
_FRAMEWORK_VERSION_ARGS := AIC_VERSION ROCM_VERSION PYTORCH_REF PYTORCH_SERIES TORCHVISION_REF VLLM_REF LLM_EMU_REF AITER_REF FLASH_ATTN_REF LMCACHE_REF NIXL_REF HSA_SNOOP_REF
# Repository URLs for the same frameworks.  Forwarded exactly like the version
# pins so a build can be pointed at a fork without editing a Dockerfile; the
# Dockerfile ARGs remain the source of truth for the defaults.  These do not
# affect the image tag, so they stay out of _FRAMEWORK_VERSION_ENV.
_FRAMEWORK_URL_ARGS := PYTORCH_GIT_URL TORCHVISION_GIT_URL VLLM_GIT_URL LLM_EMU_GIT_URL \
                       AITER_GIT_URL FLASH_ATTN_GIT_URL LMCACHE_GIT_URL NIXL_GIT_URL HSA_SNOOP_GIT_URL
_FRAMEWORK_ARGS := $(_FRAMEWORK_VERSION_ARGS) $(_FRAMEWORK_URL_ARGS)

_single_quote := '
_shell_quote = '$(subst $(_single_quote),'"'"',$(1))'

# ---- Values resolved from docker/docker-bake.hcl ----------------------------
# The HCL owns every version pin; this Makefile keeps no second copy, so a pin
# can never drift between what `make` reports and what the build uses.
# docker/scripts/aic-bake-vars.sh runs one `bake --print` and emits:
#
#   IMAGE_TAG  ROCM_VERSION  LMCACHE_REF  KVBENCH_GIT_URL  KVBENCH_REF
#   KVBENCH_IMAGE_TAG  NVME_EXPORTER_VERSION  RDMA_EXPORTER_VERSION
#   AIC_BAKE_OK := 1
#
# Only pins the caller actually overrode are forwarded into that call -- a
# bake-derived value must not be fed back in, and a command-line override is not
# in the environment the script would otherwise inherit.
_USER_PIN_ENV := $(foreach _arg,$(_FRAMEWORK_ARGS),$(if $(filter command line environment override,$(origin $(_arg))),$(_arg)=$(call _shell_quote,$(value $(_arg)))))

# Resolved into a generated fragment rather than $(eval $(shell ...)): $(shell)
# folds newlines into spaces, which would run all eight assignments together
# into the first value.  Regenerated on every invocation because the answer
# depends on the overrides this one was given; removed on failure so a stale
# fragment can never stand in for a resolve that did not happen.
#
# Best-effort at parse time: a host without docker can still run `make help`,
# `make list-vars` or `make venv`.  Anything that touches the build fails loudly
# instead, via the check-bake guard in mk/infra.mk.
_BAKE_VARS_MK := $(REPO_ROOT)/.make/bake-vars.mk
$(shell mkdir -p $(dir $(_BAKE_VARS_MK)) && \
    ROCM_ARCH=$(ROCM_ARCH) $(_USER_PIN_ENV) \
        $(REPO_ROOT)/docker/scripts/aic-bake-vars.sh > $(_BAKE_VARS_MK).tmp 2>/dev/null \
    && mv $(_BAKE_VARS_MK).tmp $(_BAKE_VARS_MK) \
    || rm -f $(_BAKE_VARS_MK) $(_BAKE_VARS_MK).tmp)
-include $(_BAKE_VARS_MK)

_FRAMEWORK_VERSION_ENV := $(foreach _arg,$(_FRAMEWORK_VERSION_ARGS),$(if $(filter undefined,$(origin $(_arg))),,$(_arg)=$(call _shell_quote,$(value $(_arg)))))

# No `latest` fallback: an unresolved tag used to silently produce rocm-aic:latest
# and hand you whatever image happened to be sitting under that name.
IMAGE_REF          := $(IMAGE_NAME):$(IMAGE_TAG)
VLLM_IMAGE_REF     := $(VLLM_IMAGE_NAME):$(IMAGE_TAG)
LMCACHE_IMAGE_REF  := $(LMCACHE_IMAGE_NAME):$(IMAGE_TAG)

# ---- GPU -------------------------------------------------------------------
GPU ?= 0

# ---- Host storage paths ----------------------------------------------------
NVME_DATA     ?= /mnt/lmcache-nvme
NFS_DATA      ?= /mnt/lmcache-nfs
GDS_SLAB_DATA ?=

# ---- Log / HuggingFace -----------------------------------------------------
LOG           ?= $(CURDIR)/logs
HF_HOME       ?= $(HOME)/.cache/huggingface
HF_TOKEN_FILE ?=

# ---- LMCache server --------------------------------------------------------
LMCACHE_PORT           ?= 6555
LMCACHE_L1_SIZE_GB     ?= 20
LMCACHE_NVME_POOL      ?= 4096
LMCACHE_NVME_SLOT_SIZE ?= 268435456
LMCACHE_NFS_POOL       ?= 1024
# lmcache --max-gpu-workers: parallel STORE/RETRIEVE worker threads.  1 serializes
# all clients onto one thread (AffinityThreadPool warns), so under concurrent load
# stores back up behind L1->L2 eviction and trip vLLM's health check into degraded
# mode.  Default 4 to sustain bench-serve / multi-client load; drop to 1 for a
# single-client run to save GPU memory.
LMCACHE_MAX_GPU_WORKERS ?= 4

# ---- vLLM knobs ------------------------------------------------------------
VLLM_MODEL                  ?=
TENSOR_PARALLEL_SIZE        ?= 1
VLM_GPU_MEMORY_UTILIZATION  ?=
VLM_MAX_MODEL_LEN           ?=
VLM_MAX_NUM_BATCHED_TOKENS  ?=
VLM_BLOCK_SIZE              ?=

# ---- Benchmark knobs -------------------------------------------------------
BENCH_ARM         ?= kvd_v2
BENCH_ISL         ?= 20000
BENCH_SHARED_TOK  ?= 18000
BENCH_CONCUR      ?= 1,2,4,8,16,32,48,64,80,100,128,160,200,250
BENCH_ITERS       ?= 3
BENCH_ENDPOINT    ?= http://localhost:8000
BENCH_MODEL       ?= $(VLLM_MODEL)

# ---- KVBench container -----------------------------------------------------
# KVBENCH_GIT_URL, KVBENCH_REF and KVBENCH_IMAGE_TAG come from the bake file
# (see the aic-bake-vars.sh block above); only the knobs bake has no opinion on
# live here.
KVBENCH_IMAGE_NAME        ?= aic-kvbench
KVBENCH_IMAGE_REF         ?= $(KVBENCH_IMAGE_NAME):$(KVBENCH_IMAGE_TAG)
KVBENCH_MODEL             ?= llama-3.1-8b
KVBENCH_GPU_PROFILE       ?= H100_SXM
KVBENCH_PORT              ?= 8000
KVBENCH_HOST_PORT         ?= 18000
KVBENCH_CHUNK_SIZE        ?= 256
KVBENCH_LOCAL_CPU_SIZE_GB ?= 0.25
KVBENCH_READY_S           ?= 120

# Non-Slurm runs land under logs/manual/ — keeps the tree root free of results/ and plots/.
BENCH_LOGDIR      := logs/manual
BENCH_OUT         := $(BENCH_LOGDIR)/results/cliff-$(BENCH_ARM)-$(shell date +%Y%m%d-%H%M%S).csv

# ---- Build parallelism -----------------------------------------------------
BUILD_JOBS ?=

# ---- BuildKit builder + layer cache ----------------------------------------
# One builder name and one cache dir cover both the local `build` target and the
# distributed build in .slurm/run-build-distribute.sh.  AIC_CACHE_DIR is set
# further down (SPUR block); empty means "no layer cache".
export AIC_BUILDX_BUILDER ?= aic-local
export AIC_CACHE_MODE     ?= max

# Per-arch cache subdir slug; mirrors _arch_tag() in run-build-distribute.sh.
# Recursive (=) on purpose: the SPUR block below may override ROCM_ARCH.
empty :=
space := $(empty) $(empty)
_ARCH_SLUG = $(subst $(comma),-,$(subst ;,-,$(subst $(space),-,$(ROCM_ARCH))))

export AIC_VERSION ROCM_ARCH GPU GDS_SLAB_DATA LOG HF_HOME HF_TOKEN IMAGE_NAME IMAGE_REF IMAGE_TAG BUILD_JOBS
export VLLM_IMAGE_NAME VLLM_IMAGE_REF LMCACHE_IMAGE_NAME LMCACHE_IMAGE_REF
export LMCACHE_PORT LMCACHE_L1_SIZE_GB LMCACHE_NVME_POOL LMCACHE_NVME_SLOT_SIZE LMCACHE_NFS_POOL
export LMCACHE_MAX_GPU_WORKERS
export NVME_DATA NFS_DATA
export VLLM_MODEL TENSOR_PARALLEL_SIZE
export VLM_GPU_MEMORY_UTILIZATION VLM_MAX_MODEL_LEN VLM_MAX_NUM_BATCHED_TOKENS VLM_BLOCK_SIZE
export KVBENCH_GIT_URL KVBENCH_REF KVBENCH_IMAGE_REF KVBENCH_MODEL KVBENCH_GPU_PROFILE
export KVBENCH_PORT KVBENCH_HOST_PORT KVBENCH_CHUNK_SIZE KVBENCH_LOCAL_CPU_SIZE_GB

# Export every framework pin the caller actually overrode, so that
# .slurm/run-build-distribute.sh and docker/scripts/aic-image-tag.sh — both of
# which test `[[ -v NAME ]]` — see it.  Never export an empty value: an empty
# build arg overrides the pinned Dockerfile default rather than falling back to
# it (an empty AITER_REF, for example, produces an invalid AITER release URL).
# The Dockerfile ARGs remain the single source of truth for the pins themselves;
# this only forwards deliberate overrides.
$(foreach _v,$(_FRAMEWORK_ARGS),$(if $(strip $(value $(_v))),$(eval export $(_v))))

comma := ,
_COMPOSE_BIN := docker compose
COMPOSE      := $(_FRAMEWORK_VERSION_ENV) DOCKER_BUILDKIT=1 $(_COMPOSE_BIN) -f "$(CURDIR)/docker/docker-compose.yml"
COMPOSE_CACHE := $(COMPOSE) --profile cache

COMPOSE_PLUGIN_VERSION ?= v5.5.1

# vLLM --kv-transfer-config for the MP connector.  Leave KV_TRANSFER_ARG empty
# for a plain (baseline) vLLM.
_MP_CONNECTOR_JSON := {"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"tcp://localhost","lmcache.mp.port":$(LMCACHE_PORT),"lmcache.mp.lazy_offload":true,"lmcache.mp.lazy_offload_policy":"EVICTION_AWARE","lmcache.mp.lazy_offload_max_deferral_seconds":30.0,"lmcache.mp.save_decode_cache":true}}
KV_TRANSFER_ARG    ?= --kv-transfer-config '$(_MP_CONNECTOR_JSON)'
export KV_TRANSFER_ARG

# ---- Metrics capture (Prometheus sidecar) ----------------------------------
AIC_METRICS_DIR  ?= $(CURDIR)/logs/prometheus
AIC_EXPORTERS    ?= 0
AIC_GRAFANA_PORT ?= 3000
AIC_GRAFANA_IMAGE ?= grafana/grafana:13.2.2
MON_COMPOSE     := $(_COMPOSE_BIN) -f "$(CURDIR)/docker/docker-compose.yml"
_MON_PROFILE    := --profile monitoring-base $(if $(filter 1,$(AIC_EXPORTERS)),--profile exporters,)
export AIC_METRICS_DIR AIC_GRAFANA_PORT AIC_GRAFANA_IMAGE

# ---- Fabric exporters (nvme_exporter / rdma_exporter) + hsa-snoop sidecar --
NVME_EXPORTER_IMAGE   ?= aic-nvme-exporter:local
RDMA_EXPORTER_IMAGE   ?= aic-rdma-exporter:local
HSA_SNOOP_IMAGE_NAME  ?= aic-hsa-snoop
HSA_SNOOP_IMAGE_REF   := $(HSA_SNOOP_IMAGE_NAME):$(IMAGE_TAG)
HSA_SNOOP_IMAGE       ?= $(HSA_SNOOP_IMAGE_REF)
export HSA_SNOOP_IMAGE_NAME HSA_SNOOP_IMAGE_REF HSA_SNOOP_IMAGE
# NVME_EXPORTER_VERSION / RDMA_EXPORTER_VERSION come from the bake file.

PYTHON := $(if $(wildcard $(REPO_ROOT)/.venv/bin/python3),$(REPO_ROOT)/.venv/bin/python3,python3)

# ---- Distribute / cliff (Slurm) --------------------------------------------
DIST := $(CURDIR)/.slurm/run-build-distribute.sh

# ---- Self-hosted CI runner scripts -----------------------------------------
AIC_CI_LIB_DIR    ?= /usr/local/lib/aic-ci
AIC_CI_SCRIPT_DIR := $(CURDIR)/.github/scripts/runners

AIC_FAST_ARCH ?= gfx950

# ---- accuracy-test ---------------------------------------------------------
export AIC_ACCURACY_MODEL AIC_ACCURACY_DELTA
export AIC_ACCURACY_TIME AIC_ACCURACY_CPUS AIC_ACCURACY_MEM
export AIC_ACCURACY_READY_TIMEOUT
export AIC_ACCURACY_LIMIT

# ---- SPUR cluster overrides ------------------------------------------------
AIC_SPUR_CLUSTER ?= 0
AIC_SHARED_NFS ?=
ifeq ($(AIC_SPUR_CLUSTER),1)
export AIC_SPUR_CLUSTER
export AIC_IMAGE_DIR        ?= $(AIC_SHARED_NFS)/rocm-aic/images
export AIC_CACHE_DIR        ?= $(AIC_SHARED_NFS)/$(USER)/buildcache
override export NVME_DATA     := /mnt/m2m_nobackup/aic-cliff/nvme
override export GDS_SLAB_DATA := /mnt/m2m_nobackup/aic-cliff/slab
override export HF_HOME       := $(AIC_SHARED_NFS)/huggingface
override export ROCM_ARCH     := gfx950
export AIC_L2_BACKEND         ?= nixl_posix
export LMCACHE_NIXL_POSIX_SLOT_SIZE    ?= 33554432
export LMCACHE_NIXL_POSIX_POOL         ?= 32768
export LMCACHE_NIXL_DYNAMIC_MAX_GB     ?= 100
export LMCACHE_NIXL_DYNAMIC_DIRECT_IO ?= false
override export AIC_EXPORTERS            := safe
override export AIC_HSA_SNOOP_PID_MODE  := container:aic-lmcache
else
# Empty by default off-SPUR: a workstation has no /scratch, and an unwritable
# cache dir is worse than none.  Set AIC_CACHE_DIR explicitly to enable the
# BuildKit layer cache (e.g. a non-SPUR cluster with shared /scratch).
export AIC_CACHE_DIR        ?=
ifneq ($(wildcard /scratch/models/hub),)
ifeq ($(origin HF_HOME),file)
override export HF_HOME     := /scratch/models
_HF_HOME_IS_DEFAULT := 1
endif
endif
endif
_HF_HOME_IS_DEFAULT ?= $(if $(filter file,$(origin HF_HOME)),1,)

# Strip Makefile-defaulted path vars before cliff sbatch so they don't clobber
# the job's node-appropriate defaults.  User-set values (command-line /
# environment) are preserved.
_CLIFF_STRIP := env \
    $(if $(filter 0,$(AIC_SPUR_CLUSTER)),$(if $(_HF_HOME_IS_DEFAULT),-u HF_HOME)) \
    $(if $(filter 0,$(AIC_SPUR_CLUSTER)),$(if $(filter file,$(origin NVME_DATA)),-u NVME_DATA)) \
    $(if $(filter file,$(origin NFS_DATA)),-u NFS_DATA) \
    $(if $(filter 0,$(AIC_SPUR_CLUSTER)),$(if $(filter file,$(origin GDS_SLAB_DATA)),-u GDS_SLAB_DATA)) \
    $(if $(filter file,$(origin AIC_METRICS_DIR)),-u AIC_METRICS_DIR)

# ---- Export tarball --------------------------------------------------------
EXPORT_PREFIX  ?= aic-release
_GIT_SHORT_REV := $(shell git -C "$(CURDIR)" rev-parse --short HEAD 2>/dev/null || echo nogit)
_GIT_DIRTY     := $(if $(shell git -C "$(CURDIR)" status --porcelain -- . 2>/dev/null),-dirty,)
_GEN_DATE      := $(shell date +%Y%m%d)
EXPORT_TARBALL ?= $(CURDIR)/$(EXPORT_PREFIX)-$(_GEN_DATE)-$(_GIT_SHORT_REV)$(_GIT_DIRTY).tar.gz

# ---- PROM_DUMP knobs (consumed by mk/dist.mk prometheus-dump) ---------------
PROM_DUMP_OUT  ?=
PROM_DUMP_WAIT ?= 15

# ---- Sub-makefiles ----------------------------------------------------------
include mk/infra.mk
include mk/local.mk
include mk/bench.mk
include mk/dist.mk
include mk/fleet.mk

.PHONY: help list-vars
.DEFAULT_GOAL := help

help:
	@echo "rocm-aic aic-release — AMD Infinity Context inference stack + benchmarks"
	@echo "Run 'make list-vars' for the current value of every knob below."
	@echo ""
	@echo "Build (local, no Slurm):"
	@echo "  ensure-compose          Install the docker compose v2 plugin if missing (user-local)"
	@echo "  check-bake              Report why the pins in docker/docker-bake.hcl did not resolve"
	@echo "                          (every build and compose target depends on this)"
	@echo "  build                   Build the whole local stack in one bake pass:"
	@echo "                            aic-base (torch + torchvision + NIXL), aic-vllm,"
	@echo "                            aic-lmcache, aic-hsa-snoop, and the nvme/rdma exporters."
	@echo "                          vllm/lmcache/hsa-snoop are also tagged :latest."
	@echo "  wheels                  Export the nightly-release pip wheels to WHEELS_DIR:"
	@echo "                            vllm + amd_aiter (+ flash_attn on CDNA), lmcache, and the"
	@echo "                            single common nixl_rocm wheel built once in aic-base."
	@echo "                          Builds no images; see docs/PIP_WHEELS.md."
	@echo "  export                  Tarball the working-tree sources (tracked + local edits)"
	@echo ""
	@echo "Run the stack:"
	@echo "  up                      Start lmcache + vllm + monitoring (foreground, DRAM L1 + AIS_MT/NFS L2)"
	@echo "  up-batch                Same, in the background"
	@echo "  up-dev                  Background, --enforce-eager: skips CUDA graph capture"
	@echo "                          (~60s faster startup, ~10% slower inference)"
	@echo "  up-gds-l1               Start with hipFile GDS NVMe slab as L1 (foreground)"
	@echo "  up-gds-l1-batch         Same, in the background"
	@echo "  restart-vllm            Restart vllm only (lmcache + warm KV preserved)"
	@echo "  restart-lmcache         Restart lmcache only"
	@echo "  down                    Stop and remove the stack"
	@echo ""
	@echo "Inspect a running stack:"
	@echo "  ps                      Container status"
	@echo "  logs                    Follow logs from both containers"
	@echo "  logs-lmcache            lmcache container logs only"
	@echo "  logs-vllm               vllm container logs only"
	@echo "  shell-lmcache           Exec bash into the lmcache container"
	@echo "  shell-vllm              Exec bash into the vllm container"
	@echo ""
	@echo "Monitoring (Prometheus sidecar; scrapes vLLM/LMCache/exporters):"
	@echo "  monitoring-up           Start Prometheus on its own, TSDB -> AIC_METRICS_DIR"
	@echo "  monitoring-down         Stop the metrics sidecar (TSDB retained)"
	@echo "  monitoring-logs         Follow Prometheus logs"
	@echo "  prometheus-dump         Submit SPUR job: full GPU stack -> scrape all /metrics ->"
	@echo "                          Markdown reference doc on shared NFS (requires a built image)"
	@echo ""
	@echo "Benchmark (local):"
	@echo "  venv                    Create/update repo-root .venv with bench+plot deps"
	@echo "  cliff                   Run the KV-cache cliff benchmark, write CSV to $(BENCH_LOGDIR)/results/"
	@echo "  plot                    Generate cliff PNG charts from $(BENCH_LOGDIR)/results/ CSVs"
	@echo "  stress-grafana          Sustained KVD stress loop for Grafana: ISL=1024, c=1/2/4/8,"
	@echo "                          5 iters per pass, repeats until ctrl-c — drives the L1/L2 panels"
	@echo "  kvbench-build           Build the pinned KVBench image ($(KVBENCH_IMAGE_REF))"
	@echo "  kvbench-up              Start KVBench + client on the internal compose network"
	@echo "  kvbench-logs            Follow KVBench logs"
	@echo "  kvbench-down            Stop the KVBench compose profile"
	@echo "  cliff-kvbench-local     Start KVBench + client, wait for readiness, run the kvbench cliff arm"
	@echo ""
	@echo "Test & validate (local):"
	@echo "  vllm-reset-test         Verify LMCache L1+L2 retrieval: flood to overflow,"
	@echo "                          POST /reset_prefix_cache, confirm L1+L2 hits."
	@echo "                          Size L1 to the node (LMCACHE_L1_SIZE_GB) so it actually"
	@echo "                          overflows, and pick AIC_L2_BACKEND (nixl_posix off CDNA)"
	@echo "  test-emulate-local      Bring up vllm-emulator, assert completion + hook (no GPU, no Slurm)"
	@echo "  stress-emulate-local    Start emulator + Prometheus, run a sustained sweep, print /metrics"
	@echo "  capture-profile-local   Profile capture on a local GPU (/dev/kfd): real serve + sweep -> pack"
	@echo "  test-rocjitsu-local     Boot a QEMU VM with emulated gfx1250 (rocjitsu), build+load the"
	@echo "                          gfx1250 image, run a test completion (requires /dev/kvm)."
	@echo "                          Reuses matching images if present; RJ_FORCE_BUILD=1 rebuilds."
	@echo ""
	@echo "Slurm — build & publish (sbatch; logs to logs/<job-id>/):"
	@echo "  dist-build              Build the stack + fabric exporters on a build node, save tarballs"
	@echo "  dist-build-bake         Alias for dist-build (kept for existing scripts)"
	@echo "  dist-build-fast         Single-arch dev build (AIC_FAST_ARCH=$(AIC_FAST_ARCH)) — faster iteration"
	@echo "  dist-build-base         Build the aic-base image only (PyTorch + torchvision + NIXL)"
	@echo "  dist-build-vllm         Build aic-vllm only (requires aic-base + AIC_BUILD_CONTEXT_LMCACHE_WHEELS)"
	@echo "  dist-build-lmcache      Build aic-lmcache only (requires aic-base)"
	@echo "  dist-build-emulate      Build the CPU-only emulation image (no GPU kernels compiled)"
	@echo "  dist-build-exporters    Build ONLY the nvme/rdma exporter images (no main rebuild)"
	@echo "  dist-build-monitoring   Pull + save Prometheus/amdgpu-exporter to AIC_IMAGE_DIR"
	@echo "  dist-wheels             Like 'wheels' but on a Slurm node (what the nightly wheels CI runs)"
	@echo "  dist-push               Tag + push the built images"
	@echo "                          (needs AIC_VLLM_PUSH_REF + AIC_LMCACHE_PUSH_REF)"
	@echo "    Chain them:  make dist-build dist-push smoke-test"
	@echo ""
	@echo "Slurm — test & validate:"
	@echo "  smoke-test              Load + smoke-test the image on a GPU+NVMe node"
	@echo "  smoke-test-fast         Smoke-test the single-arch dev image (AIC_FAST_ARCH=$(AIC_FAST_ARCH))"
	@echo "  tiny-test               End-to-end serve check (MP stack + tiny model, one completion)"
	@echo "  tiny-test-fast          Fast variant of tiny-test"
	@echo "  emulate-test            Serve check of the emulation image on a CPU-only node (no GPU)"
	@echo "  emulate-mp-test         Emulation + the full LMCache MP recipe on a CPU-only node"
	@echo "  profile-capture         Capture a profile pack from a REAL GPU serve (gfx942/gfx950)"
	@echo "  emulate-validate        Replay a captured pack on CPU and diff vs the real-hardware run"
	@echo "  accuracy-test           KV-integrity gate: differential lm_eval, two arms"
	@echo "  accuracy-test-fast      The same gate, AIC_ROCM_ARCH pinned to AIC_FAST_ARCH"
	@echo "  accuracy-test-very-fast 100-item cap per arm (~25 min); floor widened by 3x SE"
	@echo ""
	@echo "Slurm — cliff sweeps:"
	@echo "  cliff-submit            sbatch the full 3-arm cliff sweep -> logs/<job-id>/"
	@echo "  cliff-short             sbatch a 1-point cliff (concur=1, 1 iter) to smoke-test the flow"
	@echo "  cliff-kvd               sbatch focused KVD cliff: shared prefix, sparse c ladder"
	@echo "                          (1,8,32,64,128,250)"
	@echo "  cliff-spur-l2           sbatch SPUR-tuned L2 cliff: per_client prefix, util=0.40,"
	@echo "                          8GB DRAM L1, c=1/8/32 (vram+nvme)"
	@echo "  cliff-spur-l2-debug     Like cliff-spur-l2 but c=1 only, tiny L1=0.1GB, DEBUG logging"
	@echo "                          (diagnose ext_hit=0)"
	@echo "  cliff-long-64k          sbatch a 64k-ISL YaRN(x2) 3-arm sweep (pools sized for the set)"
	@echo "  cliff-long-128k         sbatch a 128k-ISL YaRN(x4) 3-arm sweep (extreme; big DRAM/slab pools)"
	@echo "  cliff-kvbench-submit    sbatch a CPU-only KVBench cliff run (compose kvbench + client)"
	@echo "    Pin a node: AIC_CLIFF_NODE=<node>   Narrow arms: AIC_CLIFF_ARMS=nvme (vram,nvme,gds)"
	@echo "    Target another GFX: AIC_CLIFF_GFX=gfx950 (or AIC_CLIFF_CONSTRAINT=<site>&GFX90A)"
	@echo "    Override sweep/model via env: BENCH_CONCUR=1,8,64 VLLM_MODEL=... make cliff-submit"
	@echo ""
	@echo "CI:"
	@echo "  install-ci-scripts      Deploy .github/scripts/runners/*.sh to $(AIC_CI_LIB_DIR) (sudo if needed)"
	@echo ""
	@echo "Examples:"
	@echo "  make build"
	@echo "  make build ROCM_ARCH=gfx1201 AIC_CACHE_DIR=~/.cache/rocm-aic-buildx  # persistent layer cache"
	@echo "  make build BUILD_JOBS=3          # cap parallelism on low-RAM hosts"
	@echo "  make up HF_TOKEN=hf_... NVME_DATA=/mnt/nvme NFS_DATA=/mnt/nfs"
	@echo "  make up-gds-l1 GDS_SLAB_DATA=/mnt/nvme HF_TOKEN=hf_..."
	@echo "  make cliff BENCH_ARM=vram_only BENCH_ENDPOINT=http://localhost:8000"
	@echo "  make cliff-kvbench-local KVBENCH_MODEL=llama-3.1-8b BENCH_CONCUR=1,2"
	@echo "  make plot"
	@echo ""

# Every knob `help` used to inline, with its value as resolved for THIS
# invocation -- so overrides on the command line show up here too:
#   make list-vars ROCM_ARCH=gfx1201 AIC_SPUR_CLUSTER=1
list-vars:
	@echo "rocm-aic variables (as resolved for this invocation)"
	@echo "Full reference: docs/ENVIRONMENT.md"
	@echo ""
	@echo "Required:"
	@echo "  HF_TOKEN                     $(if $(strip $(HF_TOKEN)),<set>,<unset — required by up/cliff/test targets>)"
	@echo "  HF_TOKEN_FILE                $(if $(strip $(HF_TOKEN_FILE)),$(HF_TOKEN_FILE),<unset — alternative to HF_TOKEN>)"
	@echo "  ROCM_ARCH                    $(if $(strip $(ROCM_ARCH)),$(ROCM_ARCH),<empty — install ROCm or set it>)"
	@echo ""
	@echo "Images (resolved from docker/docker-bake.hcl):"
	@echo "  bake resolve                 $(if $(AIC_BAKE_OK),ok,FAILED — run 'make check-bake' for the reason)"
	@echo "  AIC_VERSION                  $(AIC_VERSION)"
	@echo "  ROCM_VERSION                 $(ROCM_VERSION)"
	@echo "  LMCACHE_REF                  $(LMCACHE_REF)"
	@echo "  IMAGE_TAG                    $(IMAGE_TAG)"
	@echo "  VLLM_IMAGE_REF               $(VLLM_IMAGE_REF)"
	@echo "  LMCACHE_IMAGE_REF            $(LMCACHE_IMAGE_REF)"
	@echo "  HSA_SNOOP_IMAGE_REF          $(HSA_SNOOP_IMAGE_REF)"
	@echo "  KVBENCH_IMAGE_REF            $(KVBENCH_IMAGE_REF)"
	@echo "  (the bake file owns every pin; this Makefile keeps no second copy."
	@echo "   Override one and it lands in IMAGE_TAG, so a patched build is never"
	@echo "   mistaken for a stock one.  See docker/docker-bake.hcl for the full set.)"
	@echo ""
	@echo "Build:"
	@echo "  BUILD_JOBS                   $(if $(strip $(BUILD_JOBS)),$(BUILD_JOBS),<all cores>)"
	@echo "  AIC_CACHE_DIR                $(if $(strip $(AIC_CACHE_DIR)),$(AIC_CACHE_DIR),<empty: no layer cache>)"
	@echo "                               Set it to keep BuildKit layers across docker system prune;"
	@echo "                               cached per arch under <dir>/$(_ARCH_SLUG)/"
	@echo "  AIC_CACHE_MODE               $(AIC_CACHE_MODE)"
	@echo "  AIC_BUILDX_BUILDER           $(AIC_BUILDX_BUILDER)"
	@echo "  TLS_CERT                     $(if $(strip $(TLS_CERT)),$(TLS_CERT),<unset>)"
	@echo "                               Corporate CA (e.g. ZScaler), passed as a BuildKit"
	@echo "                               secret — never baked into the image"
	@echo "  WHEELS_DIR                   $(WHEELS_DIR)"
	@echo "  AIC_FAST_ARCH                $(AIC_FAST_ARCH)   (used by the *-fast targets)"
	@echo ""
	@echo "Storage:"
	@echo "  NVME_DATA                    $(NVME_DATA)"
	@echo "  NFS_DATA                     $(NFS_DATA)"
	@echo "  GDS_SLAB_DATA                $(if $(strip $(GDS_SLAB_DATA)),$(GDS_SLAB_DATA),<unset — required by up-gds-l1>)"
	@echo "  HF_HOME                      $(HF_HOME)"
	@echo "  LOG                          $(LOG)"
	@echo ""
	@echo "LMCache:"
	@echo "  LMCACHE_PORT                 $(LMCACHE_PORT)"
	@echo "  LMCACHE_L1_SIZE_GB           $(LMCACHE_L1_SIZE_GB) GiB"
	@echo "  LMCACHE_MAX_GPU_WORKERS      $(LMCACHE_MAX_GPU_WORKERS)   (parallel store/retrieve threads;"
	@echo "                               raise under concurrent load)"
	@echo "  LMCACHE_NVME_POOL            $(LMCACHE_NVME_POOL)"
	@echo "  LMCACHE_NVME_SLOT_SIZE       $(LMCACHE_NVME_SLOT_SIZE)"
	@echo "  LMCACHE_NFS_POOL             $(LMCACHE_NFS_POOL)"
	@echo "  AIC_L2_BACKEND               $(if $(strip $(AIC_L2_BACKEND)),$(AIC_L2_BACKEND),<unset: compose defaults to nixl>)"
	@echo ""
	@echo "vLLM:"
	@echo "  VLLM_MODEL                   $(if $(strip $(VLLM_MODEL)),$(VLLM_MODEL),<unset: compose defaults to openai/gpt-oss-120b>)"
	@echo "  TENSOR_PARALLEL_SIZE         $(TENSOR_PARALLEL_SIZE)"
	@echo "  GPU                          $(GPU)"
	@echo "  VLM_GPU_MEMORY_UTILIZATION   $(if $(strip $(VLM_GPU_MEMORY_UTILIZATION)),$(VLM_GPU_MEMORY_UTILIZATION),<compose default>)"
	@echo "  VLM_MAX_MODEL_LEN            $(if $(strip $(VLM_MAX_MODEL_LEN)),$(VLM_MAX_MODEL_LEN),<compose default>)"
	@echo "  VLM_MAX_NUM_BATCHED_TOKENS   $(if $(strip $(VLM_MAX_NUM_BATCHED_TOKENS)),$(VLM_MAX_NUM_BATCHED_TOKENS),<compose default>)"
	@echo "  VLM_BLOCK_SIZE               $(if $(strip $(VLM_BLOCK_SIZE)),$(VLM_BLOCK_SIZE),<compose default: 64>)"
	@echo ""
	@echo "Benchmark:"
	@echo "  BENCH_ARM                    $(BENCH_ARM)"
	@echo "  BENCH_MODEL                  $(if $(strip $(BENCH_MODEL)),$(BENCH_MODEL),<unset — set BENCH_MODEL or VLLM_MODEL>)"
	@echo "  BENCH_ENDPOINT               $(BENCH_ENDPOINT)"
	@echo "  BENCH_ISL                    $(BENCH_ISL)   BENCH_SHARED_TOK=$(BENCH_SHARED_TOK)   BENCH_ITERS=$(BENCH_ITERS)"
	@echo "  BENCH_CONCUR                 $(BENCH_CONCUR)"
	@echo "  BENCH_LOGDIR                 $(BENCH_LOGDIR)"
	@echo "  KVBENCH_MODEL                $(KVBENCH_MODEL)   KVBENCH_HOST_PORT=$(KVBENCH_HOST_PORT)"
	@echo ""
	@echo "Monitoring:"
	@echo "  AIC_METRICS_DIR              $(AIC_METRICS_DIR)"
	@echo "  AIC_EXPORTERS                $(AIC_EXPORTERS)   (0 = none, safe = container-PID, 1 = full fleet)"
	@echo "  AIC_GRAFANA_PORT             $(AIC_GRAFANA_PORT)"
	@echo "  AIC_GRAFANA_IMAGE            $(AIC_GRAFANA_IMAGE)"
	@echo "  PROM_DUMP_OUT                $(if $(strip $(PROM_DUMP_OUT)),$(PROM_DUMP_OUT),<AIC_IMAGE_DIR>/../prometheus-dump.md)"
	@echo ""
	@echo "Cluster:"
	@echo "  AIC_SPUR_CLUSTER             $(AIC_SPUR_CLUSTER)   (1 activates the SPUR submission path)"
	@echo "  AIC_SHARED_NFS               $(if $(strip $(AIC_SHARED_NFS)),$(AIC_SHARED_NFS),<unset>)"
	@echo "  AIC_CI_LIB_DIR               $(AIC_CI_LIB_DIR)"
	@echo ""
	@echo "Export:"
	@echo "  EXPORT_TARBALL               $(notdir $(EXPORT_TARBALL))"
	@echo ""
