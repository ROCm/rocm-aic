# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Local-dev targets: build, stack lifecycle, shells, logs, venv, reset test.

.PHONY: ensure-compose ensure-buildx build build-from-wheels wheels \
        up up-batch up-dev up-gds-l1 up-gds-l1-batch \
        up-vllm-only \
        down logs logs-lmcache logs-vllm ps shell-lmcache shell-vllm \
        restart-vllm restart-lmcache venv vllm-reset-test

ensure-compose:
	@bash -c 'source "$(CURDIR)/monitoring/monitoring-lib.sh" && ensure_compose' || { \
		echo "ERROR: docker compose unavailable and could not be installed" >&2; exit 1; }
	@echo "docker compose present: $$(docker compose version --short 2>/dev/null)"

# Build aic-base, then aic-vllm + aic-lmcache (which sit on top of it) and the
# aic-hsa-snoop sidecar, in one `docker buildx bake` pass.  The build graph lives
# in docker/docker-bake.hcl: bake's `base = "target:base"` build-context wires the
# in-session aic-base into vllm/lmcache directly, so the old per-stage buildx
# calls + OCI-layout export/untar handoff (needed to cross the docker-container
# builder's daemon isolation) are gone.  Version pins, the image tag and the
# cache/secret wiring all live in the HCL.  Bake reads its variables from the
# environment, which already carries everything make exports (ROCM_ARCH,
# AIC_VERSION, IMAGE_TAG) and every knob the user set, so the recipes pass none.
BUILD_PROGRESS ?= auto
AIC_BUILDKITD_CONFIG ?= $(REPO_ROOT)/docker/buildkitd.toml

define _bake_preflight
@test -n "$(ROCM_ARCH)" || { \
	echo "ERROR: ROCM_ARCH empty (install ROCm or set ROCM_ARCH=gfxNNNN)" >&2; exit 1; }
@if ! docker buildx inspect $(AIC_BUILDX_BUILDER) >/dev/null 2>&1; then \
	echo "Creating buildx builder $(AIC_BUILDX_BUILDER) (docker-container driver)..."; \
	docker buildx create --name $(AIC_BUILDX_BUILDER) --driver docker-container \
		--buildkitd-config "$(AIC_BUILDKITD_CONFIG)" \
		--driver-opt env.BUILDKIT_STEP_LOG_MAX_SIZE=-1 \
		--driver-opt env.BUILDKIT_STEP_LOG_MAX_SPEED=10485760 \
		--bootstrap; \
fi
endef

# " (mode X)" only when the user chose one; bake owns the default.
_cache_mode_note = $(if $(strip $(AIC_CACHE_MODE)), (mode $(AIC_CACHE_MODE)))

# Which bake group to build, and where the result goes.  The defaults are the
# local-developer case: the whole stack, loaded into the local docker daemon.
# CI overrides them to push straight to a registry instead -- `--load` through
# the docker-container driver round-trips every layer through the daemon, which
# on a GitHub runner is both slow and the thing that fills the disk.
#   make build BAKE_TARGETS=vllm BAKE_OUTPUT_FLAG=--push
BAKE_TARGETS     ?= default
BAKE_OUTPUT_FLAG ?= --load

build:
	$(_bake_preflight)
	@if [ -n "$(strip $(AIC_CACHE_REF))" ]; then \
		echo "Layer cache: registry $(AIC_CACHE_REF)$(_cache_mode_note)"; \
	elif [ -n "$(strip $(AIC_CACHE_DIR))" ]; then \
		mkdir -p "$(AIC_CACHE_DIR)/$(_ARCH_SLUG)"; \
		echo "Layer cache: $(AIC_CACHE_DIR)/$(_ARCH_SLUG)$(_cache_mode_note)"; \
	else \
		echo "Layer cache: disabled (set AIC_CACHE_REF or AIC_CACHE_DIR to enable)"; \
	fi
	@echo "--- build: aic-base/vllm/lmcache:$(IMAGE_TAG) + $(HSA_SNOOP_IMAGE_REF) + nvme/rdma-exporter:local (ROCM_ARCH=$(ROCM_ARCH)) ---"
	BUILDX_BAKE_ENTITLEMENTS_FS=0 \
	    docker buildx bake \
		--builder $(AIC_BUILDX_BUILDER) \
		--progress=$(BUILD_PROGRESS) \
		$(BAKE_OUTPUT_FLAG) \
		-f "$(REPO_ROOT)/docker/docker-bake.hcl" \
		$(BAKE_TARGETS)
	@echo "Built aic-base/aic-vllm/aic-lmcache:$(IMAGE_TAG) and $(HSA_SNOOP_IMAGE_REF) (vllm/lmcache/hsa-snoop also tagged :latest)"
	@echo "Built aic-nvme-exporter:local, aic-rdma-exporter:local"

# ---- Wheel export ------------------------------------------------------------
# Bakes the `wheels` group: the three scratch stages that hold the pip wheels
# the nightly release publishes (nixl_rocm from aic-base, vllm/amd_aiter/
# flash_attn from aic-vllm, lmcache from aic-lmcache).  NIXL is built once in
# aic-base and inherited by both dependents, so one nixl_rocm wheel covers the
# whole stack.
#
# Each target exports to its own $(WHEELS_DIR)/<name> subdir -- bake does not
# namespace a shared local dest -- and this flattens them back into
# $(WHEELS_DIR), then checks the set with the same check-wheels.sh the nightly
# and release workflows run.
#
# This repeats most of aic-base and aic-vllm's work, so it is a CI/release
# target, not a fast local one.  `make dist-wheels` runs the same bake on Slurm.
#
# Absolute, unlike bake's own relative default: the recipe below deletes and
# re-creates this directory, so it must not depend on the working directory.
WHEELS_DIR ?= $(REPO_ROOT)/wheels-out

wheels:
	$(_bake_preflight)
	@rm -rf "$(WHEELS_DIR)" && mkdir -p "$(WHEELS_DIR)"
	@echo "--- wheels: nixl + lmcache + vllm (ROCM_ARCH=$(ROCM_ARCH)) -> $(WHEELS_DIR) ---"
	BUILDX_BAKE_ENTITLEMENTS_FS=0 \
	    WHEELS_DIR="$(WHEELS_DIR)" \
	    docker buildx bake \
		--builder $(AIC_BUILDX_BUILDER) \
		--progress=$(BUILD_PROGRESS) \
		-f "$(REPO_ROOT)/docker/docker-bake.hcl" \
		wheels
	@set -e; \
	find "$(WHEELS_DIR)" -mindepth 2 -name '*.whl' -exec mv -t "$(WHEELS_DIR)" {} + ; \
	find "$(WHEELS_DIR)" -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} + ; \
	bash "$(REPO_ROOT)/.github/scripts/workflows/check-wheels.sh" "$(WHEELS_DIR)" "$(ROCM_ARCH)"

# ---- Images from published wheels --------------------------------------------
# `make build` without the compiling: aic-base, aic-vllm and aic-lmcache are
# assembled from one release's wheels (the bake `from-wheels` group) and tagged
# as `make build` tags them, so `make up` runs either.  Minutes, not hours.
# docs/PIP_WHEELS.md says what such an image lacks.
#
# The wheels are downloaded to AIC_WHEELS_SRC first.  An empty WHEELS_RELEASE
# skips the download and builds from what AIC_WHEELS_SRC already holds:
#   make build-from-wheels WHEELS_RELEASE= AIC_WHEELS_SRC=$PWD/wheels-out
# The release must cover ROCM_ARCH (the table in docs/PIP_WHEELS.md); the arch
# check stops a set that does not, before anything is built.
WHEELS_REPO    ?= ROCm/rocm-aic
WHEELS_RELEASE ?= nightly
AIC_WHEELS_SRC ?= $(REPO_ROOT)/wheels-release/$(or $(strip $(WHEELS_RELEASE)),local)

# Registry the sidecar no wheel holds (aic-hsa-snoop) is pulled from, under the
# tag bake gives it.  With the trailing '/'.
AIC_PUBLISHED_PREFIX ?= ghcr.io/rocm/rocm-aic/

# buildx is a CLI plugin that a distribution's docker package can leave out.
# Docker looks in $HOME/.docker/cli-plugins first, so this needs no root.
BUILDX_PLUGIN_VERSION ?= v0.39.1

ensure-buildx:
	@if docker buildx version >/dev/null 2>&1; then \
		echo "docker buildx present: $$(docker buildx version | awk '{print $$2}')"; \
	else \
		case "$$(uname -m)" in x86_64) _arch=amd64 ;; aarch64) _arch=arm64 ;; *) _arch="$$(uname -m)" ;; esac; \
		echo "docker buildx plugin missing; installing $(BUILDX_PLUGIN_VERSION) -> ~/.docker/cli-plugins"; \
		mkdir -p "$$HOME/.docker/cli-plugins" && \
		curl -fsSL "https://github.com/docker/buildx/releases/download/$(BUILDX_PLUGIN_VERSION)/buildx-$(BUILDX_PLUGIN_VERSION).linux-$$_arch" \
			-o "$$HOME/.docker/cli-plugins/docker-buildx" && \
		chmod +x "$$HOME/.docker/cli-plugins/docker-buildx" && \
		docker buildx version >/dev/null 2>&1 || { \
			echo "ERROR: docker buildx unavailable and could not be installed" >&2; exit 1; }; \
		echo "docker buildx installed: $$(docker buildx version | awk '{print $$2}')"; \
	fi

# The first check is on what make resolved when it started, not on buildx now:
# make asks bake for the image tag while it parses, and without buildx it falls
# back to `latest`, which `make up` would then not find.
build-from-wheels:
	@test -n "$(strip $(VLLM_IMAGE_REF))" || { \
		echo "ERROR: docker buildx bake was not available when make started." >&2; \
		echo "       Run 'make ensure-buildx', then this target in a new make." >&2; exit 1; }
	$(_bake_preflight)
	@if [ -n "$(strip $(WHEELS_RELEASE))" ]; then \
		bash "$(REPO_ROOT)/docker/scripts/aic-fetch-wheels.sh" \
			"$(WHEELS_REPO)" "$(WHEELS_RELEASE)" "$(AIC_WHEELS_SRC)"; \
	fi
	@set -e; \
	ls "$(AIC_WHEELS_SRC)"/*.whl >/dev/null 2>&1 || { \
		echo "ERROR: no wheels in $(AIC_WHEELS_SRC)" >&2; exit 1; }; \
	for _a in $(subst ;, ,$(subst $(comma), ,$(ROCM_ARCH))); do \
		set --; \
		for _w in "$(AIC_WHEELS_SRC)"/*.whl; do \
			case "$$_a:$${_w##*/}" in gfx9*:*) ;; *:flash_attn-*) continue ;; esac; \
			set -- "$$@" "$$_w"; \
		done; \
		python3 -I "$(REPO_ROOT)/tools/check-wheel-arch.py" "$$@" --expect "$$_a"; \
	done
	@echo "--- build-from-wheels: aic-vllm/lmcache:$(IMAGE_TAG) from $(AIC_WHEELS_SRC) (ROCM_ARCH=$(ROCM_ARCH)) ---"
	BUILDX_BAKE_ENTITLEMENTS_FS=0 \
	    AIC_WHEELS_SRC="$(AIC_WHEELS_SRC)" \
	    docker buildx bake \
		--builder $(AIC_BUILDX_BUILDER) \
		--progress=$(BUILD_PROGRESS) \
		$(BAKE_OUTPUT_FLAG) \
		-f "$(REPO_ROOT)/docker/docker-bake.hcl" \
		from-wheels
	@echo "Built aic-vllm/aic-lmcache:$(IMAGE_TAG) from wheels (also tagged :latest)"
	@echo "Built aic-nvme-exporter:local, aic-rdma-exporter:local"
	@if docker image inspect "$(HSA_SNOOP_IMAGE_REF)" >/dev/null 2>&1; then \
		echo "$(HSA_SNOOP_IMAGE_REF) already present"; \
	elif docker pull -q "$(AIC_PUBLISHED_PREFIX)$(HSA_SNOOP_IMAGE_REF)" >/dev/null 2>&1; then \
		docker tag "$(AIC_PUBLISHED_PREFIX)$(HSA_SNOOP_IMAGE_REF)" "$(HSA_SNOOP_IMAGE_REF)" && \
		docker tag "$(AIC_PUBLISHED_PREFIX)$(HSA_SNOOP_IMAGE_REF)" aic-hsa-snoop:latest && \
		echo "Pulled $(HSA_SNOOP_IMAGE_REF) from $(AIC_PUBLISHED_PREFIX)"; \
	else \
		echo "$(AIC_PUBLISHED_PREFIX)$(HSA_SNOOP_IMAGE_REF) is not published: building it, which pulls the full ROCm image"; \
		BUILDX_BAKE_ENTITLEMENTS_FS=0 docker buildx bake \
			--builder $(AIC_BUILDX_BUILDER) --progress=$(BUILD_PROGRESS) $(BAKE_OUTPUT_FLAG) \
			-f "$(REPO_ROOT)/docker/docker-bake.hcl" hsa-snoop; \
	fi

up: ensure-compose check-hf-token check-stack prep-dirs
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" \
	    $(COMPOSE_CACHE) --profile monitoring up

up-batch: ensure-compose check-hf-token check-stack prep-dirs
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" \
	    $(COMPOSE_CACHE) --profile monitoring up -d
	@echo "Started. Use 'make logs' to follow or 'make down' to stop."

up-dev: ensure-compose check-hf-token check-stack prep-dirs
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" \
	    VLLM_EXTRA_ARGS="--enforce-eager $${VLLM_EXTRA_ARGS}" \
	    $(COMPOSE_CACHE) --profile monitoring up -d
	@echo "Started in dev mode (enforce-eager, no CUDA graphs). Use 'make logs' to follow."

up-gds-l1: ensure-compose check-hf-token check-gds-slab check-stack prep-dirs
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" GDS_MODE=1 $(COMPOSE_CACHE) --profile monitoring up

up-gds-l1-batch: ensure-compose check-hf-token check-gds-slab check-stack prep-dirs
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" GDS_MODE=1 $(COMPOSE_CACHE) --profile monitoring up -d
	@echo "Started (GDS L1 mode + monitoring). Use 'make logs' to follow or 'make down' to stop."
	@echo "Started (GDS L1 mode). Use 'make logs' to follow or 'make down' to stop."

# A plain vLLM with no LMCache (the cliff vram_only baseline): the vllm-only
# compose service with an empty KV_TRANSFER_ARG, plus aic-client to drive it.
# It uses the same GPU as `make up`, so stop that stack first.
up-vllm-only: ensure-compose check-hf-token prep-dirs
	KV_TRANSFER_ARG= $(COMPOSE) --profile vllm-only --profile client up -d vllm-only client
	@echo "Started $(AIC_STACK)-vllm-only-gpu$(GPU). Use 'make down' to stop."

down:
	$(COMPOSE_CACHE) --profile monitoring --profile vllm-only down

logs:
	$(COMPOSE_CACHE) logs -f

logs-lmcache:
	$(COMPOSE_CACHE) logs -f lmcache

logs-vllm:
	$(COMPOSE_CACHE) logs -f vllm

ps:
	$(COMPOSE_CACHE) ps

shell-lmcache:
	docker exec -it $(AIC_STACK)-lmcache bash -l

shell-vllm:
	docker exec -it $(AIC_STACK)-vllm-gpu$(GPU) bash -l

restart-vllm:
	$(COMPOSE_CACHE) restart vllm

restart-lmcache:
	$(COMPOSE_CACHE) restart lmcache

venv:
	@if [ ! -d "$(REPO_ROOT)/.venv" ]; then \
		python3 -m venv "$(REPO_ROOT)/.venv"; \
	fi
	"$(REPO_ROOT)/.venv/bin/pip" install --upgrade pip
	"$(REPO_ROOT)/.venv/bin/pip" install -e "$(CURDIR)[dev]"
	@echo "venv ready at $(REPO_ROOT)/.venv"
	@echo "Activate: source $(REPO_ROOT)/.venv/bin/activate"

# vllm-reset-test drives the stack from aic-client (the monitoring profile
# starts it), on the aic bridge, so it needs no published port.
# Its /logs is the repo's logs/.
#
# Lazy offload is off for this target only.  It defers a store until vLLM is
# about to evict the blocks (or ~30 s pass and another request arrives), and
# the test's POST /reset_prefix_cache drops whatever is still pending, so the
# anchors never reach LMCache and step 4 finds 0 L2 hits.  Only the Makefile's
# default connector is rewritten; a KV_TRANSFER_ARG the user set is used as is.
ifeq ($(call _is_makefile_default,KV_TRANSFER_ARG),file)
vllm-reset-test: export KV_TRANSFER_ARG := $(subst "lmcache.mp.lazy_offload":true,"lmcache.mp.lazy_offload":false,$(KV_TRANSFER_ARG))
endif
vllm-reset-test: check-hf-token check-stack prep-dirs
	@echo "Starting LMCache L1+L2 retrieval test (L1=$(if $(LMCACHE_L1_SIZE_GB),$(LMCACHE_L1_SIZE_GB)GiB,compose default)) + NIXL POSIX L2..."
	@mkdir -p "$(AIC_METRICS_DIR)"
	PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" \
	    VLLM_EXTRA_ARGS="--enforce-eager $${VLLM_EXTRA_ARGS}" \
	    AIC_L2_BACKEND=$(AIC_L2_BACKEND) \
	    $(COMPOSE_CACHE) --profile monitoring up -d
	@echo "Waiting for vLLM to be healthy..."
	@_vc="$(AIC_STACK)-vllm-gpu$(GPU)"; \
	for i in $$(seq 1 $(VLM_READY_RETRIES)); do \
	    if $(call aic_probe,"$$_vc",8000,/health); then echo "vLLM healthy after $${i} polls"; break; fi; \
	    if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$$_vc"; then \
	        echo "ERROR: $$_vc exited after $${i} polls — not waiting out the timeout" >&2; \
	        echo "  --- last $(VLM_FAIL_LOG_LINES) lines of $$_vc ---" >&2; \
	        docker logs --tail $(VLM_FAIL_LOG_LINES) "$$_vc" 2>&1 \
	            | sed 's/^/  [vllm] /' >&2; \
	        echo "  --- engine-core errors (the 'root cause above') ---" >&2; \
	        docker logs "$$_vc" 2>&1 \
	            | grep -aiE 'EngineCore|ERROR|Error:|Exception|not supported|no kernel' \
	            | grep -av 'APIServer' | tail -25 | sed 's/^/  [cause] /' >&2; \
	        exit 1; \
	    fi; \
	    [ "$$i" = "$(VLM_READY_RETRIES)" ] && echo "ERROR: vLLM not healthy after vllm_reset_test timeout" >&2 && exit 1; \
	    sleep 5; \
	done
	$(_wait_aic_client)
	@_v="$$($(call aic_bridge_url,$(AIC_STACK)-vllm-gpu$(GPU),8000))" && _l="$$($(call aic_bridge_url,$(AIC_STACK)-lmcache,8080))" || exit 1; \
	echo "Clearing vLLM GPU prefix cache..."; \
	docker exec $(AIC_STACK)-client curl -s -X POST "$$_v/reset_prefix_cache" \
	    -H 'Content-Type: application/json' -d '{}' | grep -q '"success":true' \
	    || { echo "ERROR: vLLM cache reset failed" >&2; exit 1; }; \
	echo "Clearing LMCache L1 DRAM cache..."; \
	docker exec $(AIC_STACK)-client curl -s -X POST "$$_l/cache/clear" \
	    -H 'Content-Type: application/json' \
	    -d '{"tier":"l1","force":true}' | grep -q '"status":"ok"' \
	    || { echo "ERROR: LMCache L1 clear failed" >&2; exit 1; }; \
	echo "Resetting LMCache Prometheus counters..."; \
	docker exec $(AIC_STACK)-client curl -s -X POST "$$_l/metrics/reset" > /dev/null; \
	docker exec -e AIC_TEST_VLLM_URL="$$_v" -e AIC_TEST_LMCACHE_URL="$$_l" \
	    -e AIC_TEST_MODEL -e AIC_TEST_ANCHORS -e AIC_TEST_FLOOD \
	    -e AIC_TEST_TIMEOUT -e AIC_TEST_SEED \
	    -e AIC_TEST_ANCHOR_REPS -e AIC_TEST_MAX_TOKENS \
	    $(AIC_STACK)-client aic-bench --endpoint "$$_v" reset-test
	@echo "Test complete. Run 'make down' to stop the stack."
