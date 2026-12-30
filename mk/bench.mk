# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Benchmark targets: the aic-client image and aic-bench, cliff, kvbench, agentx,
# agent-simple, plot, emulate, profile capture, rocjitsu.
#
# The `-local` suffix on several targets below means "runs entirely on one
# machine", as opposed to the multi-node build in
# .slurm/run-build-distribute.sh.  It says nothing about Slurm: these are
# routinely run as single-node Slurm jobs via the wrappers in .slurm/.

.PHONY: client-build bench bench-list chat debate cliff plot kvbench-up kvbench-down \
        cliff-kvbench-local test-emulate-local capture-profile-local \
        test-rocjitsu-local agentx-corpus agentx-run agentx-sweep \
        agent-simple-run agent-kv-nvme-sweep

# ---- Client image and aic-bench ----------------------------------------------
# Every benchmark client runs from one image, aic-client (docker/client/), and
# one command in it, aic-bench (benchmarks/aic_bench.py, benchmarks/README.md).
# `make up` starts the aic-client container on the aic bridge with the repo at
# /repo and logs/ at /logs, so benchmarks reach vLLM by name and run from the
# checkout.  Compose builds the image when it is missing.
#
#   make client-build
#   make bench-list
#   make bench BENCH=agent-kv BENCH_ARGS="run --num-books 2 --rounds 3"
#   make bench BENCH=cliff BENCH_ARGS=--help

# aic-bench subcommand and the arguments of the tool behind it.
BENCH      ?= list
BENCH_ARGS ?=

define _wait_aic_client
@[ "$$(docker inspect -f '{{.State.Running}}' $(AIC_STACK)-client 2>/dev/null)" = true ] || { \
	echo "ERROR: $(AIC_STACK)-client container not running — start with 'make up'" >&2; exit 1; }
endef

# The endpoint aic-bench is given: BENCH_ENDPOINT, else the running vLLM --
# the plain one `make up-vllm-only` starts for the vram_only arm, the tiered
# one otherwise.
_bench_vllm = $(AIC_STACK)-$(if $(filter vram_only,$(BENCH_ARM)),vllm-only-gpu,vllm-gpu)$(GPU)
define _bench_endpoint
_ep="$(BENCH_ENDPOINT)"; \
[ -n "$$_ep" ] || _ep="$$($(call aic_bridge_url,$(_bench_vllm),8000))" || exit 1
endef

# Not through _bake_preflight: the client image has no ROCM_ARCH.  The stack's
# builder is used when it exists, else docker's default one.
client-build:
	_builder=""; \
	if docker buildx inspect $(AIC_BUILDX_BUILDER) >/dev/null 2>&1; then _builder="--builder $(AIC_BUILDX_BUILDER)"; fi; \
	docker buildx bake $$_builder \
		--progress=$(BUILD_PROGRESS) \
		--load \
		-f "$(REPO_ROOT)/docker/docker-bake.hcl" \
		client

# Subcommands that reach no server, so they run with no tiered vLLM up.
_BENCH_OFFLINE := list plot cliff-report

# The model is aic-bench's to find (the first one the endpoint lists) unless
# BENCH_MODEL was given on the command line or in the environment.
bench:
	$(_wait_aic_client)
	@$(if $(filter $(_BENCH_OFFLINE),$(BENCH)),_ep="$(BENCH_ENDPOINT)",$(_bench_endpoint)); \
	docker exec $(AIC_STACK)-client aic-bench $${_ep:+--endpoint "$$_ep"} \
		$(if $(filter command% environment%,$(origin BENCH_MODEL)),--model "$(BENCH_MODEL)") \
		$(BENCH) $(BENCH_ARGS)

bench-list:
	$(_wait_aic_client)
	@docker exec $(AIC_STACK)-client aic-bench list

# Interactive chat (llm chat) with the running vLLM; CHAT_ARGS go to llm chat.
CHAT_ARGS ?=
chat:
	$(_wait_aic_client)
	@$(_bench_endpoint); \
	docker exec -it -e AIC_CHAT_URL="$$_ep" $(AIC_STACK)-client aic-chat $(CHAT_ARGS)

# Personas debating DEBATE_TOPIC against the running vLLM; DEBATE_ARGS go to
# aic-debate (e.g. "-n 4 -r 6", or -p "Name=prompt" per speaker).
DEBATE_TOPIC ?=
DEBATE_ARGS  ?=
debate:
	@test -n "$(DEBATE_TOPIC)" || { echo 'ERROR: set DEBATE_TOPIC="<motion>"' >&2; exit 1; }
	$(_wait_aic_client)
	@$(_bench_endpoint); \
	docker exec -it -e AIC_CHAT_URL="$$_ep" $(AIC_STACK)-client aic-debate $(DEBATE_ARGS) -- "$(DEBATE_TOPIC)"

cliff: prep-dirs
	@test -n "$(BENCH_MODEL)" || { \
		echo "ERROR: set BENCH_MODEL or VLLM_MODEL to the served model name" >&2; exit 1; }
	$(_wait_aic_client)
	$(_bench_endpoint); \
	docker exec $(AIC_STACK)-client aic-bench --endpoint "$$_ep" --model "$(BENCH_MODEL)" cliff \
		--arm "$(BENCH_ARM)" \
		--isl "$(BENCH_ISL)" \
		--shared-prefix-tokens "$(BENCH_SHARED_TOK)" \
		--concurrencies "$(BENCH_CONCUR)" \
		--iters "$(BENCH_ITERS)" \
		--warmup-iters 1 \
		--out "/logs/manual/results/$(notdir $(BENCH_OUT))"
	@echo "Results written to $(BENCH_OUT)"

plot: prep-dirs
	$(PYTHON) "$(CURDIR)/benchmarks/plot_cliff.py" \
		--input "$(BENCH_LOGDIR)/results/" \
		--output-dir "$(BENCH_LOGDIR)/plots/"
	@echo "Charts written to $(BENCH_LOGDIR)/plots/"

kvbench-up: ensure-compose check-stack prep-kvbench-dirs
	KVBENCH_IMAGE_REF="$(KVBENCH_IMAGE_REF)" $(COMPOSE) --profile kvbench up --build -d kvbench client
	@echo "KVBench is starting on http://aic-kvbench:$(KVBENCH_PORT) inside compose; benchmark it from $(AIC_STACK)-client"

kvbench-down:
	$(COMPOSE) --profile kvbench down --remove-orphans

cliff-kvbench-local: ensure-compose check-stack prep-kvbench-dirs
	@echo "=== cliff-kvbench-local: $(KVBENCH_IMAGE_REF) model=$${BENCH_MODEL:-$(KVBENCH_MODEL)} ==="
	@KVBENCH_IMAGE_REF="$(KVBENCH_IMAGE_REF)" $(COMPOSE) --profile kvbench up --build -d kvbench client
	@echo "Waiting up to $(KVBENCH_READY_S)s for KVBench /v1/models ..."
	@_ready=0; \
	for _i in $$(seq 1 $(KVBENCH_READY_S)); do \
	    if $(call aic_probe,$(AIC_STACK)-kvbench,$(KVBENCH_PORT),/v1/models); then _ready=1; break; fi; \
	    sleep 1; \
	done; \
	if [ "$$_ready" != "1" ]; then \
	    echo "FAIL: KVBench endpoint not ready after $(KVBENCH_READY_S)s" >&2; \
	    $(COMPOSE) --profile kvbench logs --tail 80 kvbench; \
	    $(COMPOSE) --profile kvbench down --remove-orphans >/dev/null 2>&1; \
	    exit 1; \
	fi; \
	if [ "$$(docker inspect -f '{{.State.Running}}' $(AIC_STACK)-client 2>/dev/null)" != true ]; then \
	    echo "FAIL: $(AIC_STACK)-client container not running" >&2; \
	    $(COMPOSE) logs --tail 80 client; \
	    $(COMPOSE) --profile kvbench down --remove-orphans >/dev/null 2>&1; \
	    exit 1; \
	fi; \
	out="/logs/manual/results/cliff-kvbench-$$(date +%Y%m%d-%H%M%S).csv"; \
	echo "Running cliff benchmark through the internal compose network -> $$out"; \
	docker exec $(AIC_STACK)-client aic-bench --endpoint "http://aic-kvbench:$(KVBENCH_PORT)" \
	    --model "$${BENCH_MODEL:-$(KVBENCH_MODEL)}" cliff \
	    --arm kvbench \
	    --isl "$(BENCH_ISL)" \
	    --shared-prefix-tokens "$(BENCH_SHARED_TOK)" \
	    --concurrencies "$(BENCH_CONCUR)" \
	    --iters "$(BENCH_ITERS)" \
	    --warmup-iters 0 \
	    --request-timeout 10 \
	    --out "$$out"; \
	echo "Results written to $${out#/logs/}"

# ---- AgentX (aiperf agentic-trace replay) ------------------------------------
# benchmarks/agentx/run_agentx.sh runs `aiperf profile --scenario
# inferencex-agentx-mvp` from the aic-client image, as the invoking user, on the
# aic bridge: by default against the running aic-vllm-gpu$(GPU), or against
# BENCH_ENDPOINT.  Each run is a throwaway container with the corpus and the
# run directory mounted, not the long-lived aic-client container.
#
# The scripts own the defaults of the AGENTX_* knobs (docs/ENVIRONMENT.md), so
# make gives them none: a value set on the command line, in the environment or
# in .env.<cluster> reaches them through the environment.  AIC_CLIENT_IMAGE is
# the tag bake resolves (Makefile).
#
#   make client-build
#   make agentx-run                             # needs a model with a large context
#   make agentx-run AGENTX_CORPUS_SCALE=8       # scaled corpus, NOT the AgentX benchmark
#   make agentx-run AGENTX_ARGS=--dry-run       # print the command only
#   make agentx-sweep AGENTX_CONCURRENCIES="1 2 4"

# Extra run_agentx.sh options for agentx-run and agentx-sweep.
AGENTX_ARGS ?=

# Token-scaled copy of the public corpus for small-context models, under
# AGENTX_CORPUS_CACHE.  A scaled corpus is NOT the AgentX benchmark.
agentx-corpus:
	@bash "$(CURDIR)/benchmarks/agentx/scaled_corpus.sh"

agentx-run:
	@bash "$(CURDIR)/benchmarks/agentx/run_agentx.sh" $(AGENTX_ARGS)

agentx-sweep:
	@bash "$(CURDIR)/benchmarks/agentx/overnight_sweep.sh" $(AGENTX_ARGS)

# ---- agent-simple (synthetic cache-tier stress) ------------------------------
# `aic-bench agent-simple` (benchmarks/agent-simple/stress.py) in aic-client,
# through run_stress.sh: deterministic documents
# revisited at random by concurrent clients, reporting the share of prompt
# tokens served from the GPU prefix cache, LMCache L1 and LMCache L2.
#
#   make agent-simple-run
#   make agent-simple-run AGENT_SIMPLE_ARGS="s1 300 32 480"

# <run-id> <documents> <concurrency> <seconds> [<max-words>]
AGENT_SIMPLE_ARGS ?= s1 220 16 480

agent-simple-run:
	@bash "$(CURDIR)/benchmarks/agent-simple/run_stress.sh" $(AGENT_SIMPLE_ARGS)

# ---- agent-kv NVMe delay sweep -----------------------------------------------
# `aic-bench agent-kv nvme-sweep` with read latency injected on the L2 device
# by dm-delay.  benchmarks/agent-kv/nvme_delay_sweep.sh applies each delay on
# the host (sudo dmsetup) for the unprivileged client.  Once, with the stack
# down: benchmarks/agent-kv/dm_delay_setup.sh up <L2 mount point>.
#
#   make agent-kv-nvme-sweep NVME_DATA=<L2 dir>
#   make agent-kv-nvme-sweep NVME_DATA=<L2 dir> AGENT_KV_SWEEP_ARGS="--delays 0,10,50 --num-books 4"

AGENT_KV_SWEEP_ARGS ?=

agent-kv-nvme-sweep:
	@NVME_DATA="$(NVME_DATA)" LOG="$(LOG)" bash "$(CURDIR)/benchmarks/agent-kv/nvme_delay_sweep.sh" $(AGENT_KV_SWEEP_ARGS)

# ---- Emulate targets (local, no Slurm) ----------------------------------------

AIC_EMULATE_MODEL     ?= Qwen/Qwen3-8B
AIC_EMULATE_READY_S   ?= 120

test-emulate-local: ensure-compose check-stack prep-dirs
	@echo "=== test-emulate-local: image=$(or $(VLLM_IMAGE_REF),<compose default>) model=$(AIC_EMULATE_MODEL) ==="
	@mkdir -p "$(AIC_METRICS_DIR)"
	@PROM_UID="$$(id -u)" PROM_GID="$$(id -g)" \
	    VLLM_MODEL="$(AIC_EMULATE_MODEL)" \
	    $(COMPOSE) --profile emulate --profile monitoring up -d vllm-emulator prometheus
	@echo "Waiting up to $(AIC_EMULATE_READY_S)s for /health (engine fully ready) ..."
	@_ready=0; \
	for _i in $$(seq 1 $$(($(AIC_EMULATE_READY_S)/5))); do \
	    if $(call aic_probe,$(AIC_STACK)-vllm-emulator,8000,/health); then _ready=1; break; fi; \
	    if [ -z "$$(docker ps -q -f "name=^$(AIC_STACK)-vllm-emulator$$")" ]; then \
	        echo "FAIL: emulator container exited during startup" >&2; \
	        $(COMPOSE) --profile emulate logs --tail 60 vllm-emulator; \
	        $(COMPOSE) --profile emulate down --remove-orphans >/dev/null 2>&1; \
	        exit 1; \
	    fi; \
	    sleep 5; \
	done; \
	if [ "$$_ready" != "1" ]; then \
	    echo "FAIL: endpoint not ready after $(AIC_EMULATE_READY_S)s" >&2; \
	    $(COMPOSE) --profile emulate logs --tail 80 vllm-emulator; \
	    $(COMPOSE) --profile emulate down --remove-orphans >/dev/null 2>&1; \
	    exit 1; \
	fi; \
	sleep 5; \
	echo "Endpoint ready — sending completion ..."; \
	resp=$$($(aic_fetch) http://aic-vllm-emulator:8000/v1/completions \
	    '{"model":"$(AIC_EMULATE_MODEL)","prompt":"Hello","max_tokens":16,"temperature":0}' 2>&1); \
	echo "Response: $$resp"; \
	rc=0; \
	tokens=$$(printf '%s' "$$resp" | grep -oE '"completion_tokens"[[:space:]]*:[[:space:]]*[0-9]+' | grep -oE '[0-9]+$$'); \
	if [ -n "$$tokens" ] && [ "$$tokens" -gt 0 ]; then \
	    echo "OK: emulated engine generated $$tokens tokens"; \
	else \
	    echo "FAIL: no tokens generated" >&2; rc=1; \
	fi; \
	logfile=$(LOG)/emulate-check.log; \
	mkdir -p "$(LOG)"; \
	$(COMPOSE) --profile emulate logs --no-color --no-log-prefix vllm-emulator > "$$logfile" 2>&1 || true; \
	if grep -q '\[ExecutorEmulatorHook\] Enabled' "$$logfile"; then \
	    echo "OK: executor hook active"; \
	else \
	    echo "FAIL: executor hook never activated (is VLLM_EMULATOR_ENABLE_ORACLE=1?)" >&2; rc=1; \
	fi; \
	if grep -q '\[ExecutorHook\] step=' "$$logfile"; then \
	    echo "OK: steps served from the profile pack"; \
	else \
	    echo "FAIL: no emulated steps recorded in logs" >&2; rc=1; \
	fi; \
	if grep -q 'gpu_worker.init_device fallback' "$$logfile"; then \
	    echo "FAIL: Worker.init_device did not complete; the llm-emu plugin needs porting to this vLLM" >&2; rc=1; \
	else \
	    echo "OK: the worker initialised without the plugin's fallback"; \
	fi; \
	$(COMPOSE) --profile emulate down --remove-orphans >/dev/null 2>&1; \
	[ "$$rc" -eq 0 ] && echo "=== test-emulate-local PASSED ===" || { echo "=== test-emulate-local FAILED ===" >&2; exit 1; }

# ---- Profile capture (local, requires /dev/kfd) --------------------------------
# Presets of capture-profile-local, sized for a 16 GB workstation card.  The
# Slurm `profile-capture` job reads the same names with its own MI300X-sized
# defaults (.slurm/run-build-distribute.sh); make does not export these, so the
# job sees only a value the user set.

AIC_CAPTURE_MODEL     ?= Qwen/Qwen2.5-3B-Instruct
AIC_CAPTURE_DIR       ?= $(CURDIR)/profiles/captures
AIC_CAPTURE_GPU       ?= $(GPU)
AIC_CAPTURE_GPU_UTIL  ?= 0.85
AIC_CAPTURE_MAX_MODEL_LEN     ?= 4096
AIC_CAPTURE_MAX_BATCHED_TOKENS ?= 2048
AIC_CAPTURE_SWEEP ?= 128,16,1,12 128,16,8,64 512,64,1,8 512,64,4,32 \
                     1024,64,1,8 1024,64,4,32 1024,64,16,64 \
                     2048,64,1,6 2048,64,4,24 4096,64,1,4 4096,64,4,16
AIC_CAPTURE_WARMUP_SKIP ?= 5
# IMAGE_REF=<image> picks the image to capture from; the default is the
# aic-vllm image `make build` tags for this ROCM_ARCH.
_CAPTURE_IMAGE = $(or $(IMAGE_REF),$(VLLM_IMAGE_REF))

capture-profile-local: prep-dirs
	@test -e /dev/kfd || { echo "ERROR: /dev/kfd not found — GPU not accessible here"; exit 1; }
	@test -n "$(ROCM_ARCH)" || { echo "ERROR: ROCM_ARCH empty" >&2; exit 1; }
	@test -n "$(_CAPTURE_IMAGE)" || { \
		echo "ERROR: set IMAGE_REF=<image> (docker buildx could not resolve the default)" >&2; exit 1; }
	@mkdir -p "$(AIC_CAPTURE_DIR)/bench"
	@stamp=$$(date +%Y%m%d-%H%M%S); \
	model_tag=$$(echo '$(AIC_CAPTURE_MODEL)' | tr '/' '-'); \
	trace_file="step-trace-$${model_tag}-$${stamp}.jsonl"; \
	pack_name="$${model_tag}-$${stamp}.json"; \
	echo "=== capture-profile-local: image=$(_CAPTURE_IMAGE) model=$(AIC_CAPTURE_MODEL) arch=$(ROCM_ARCH) ==="; \
	echo "Trace -> $(AIC_CAPTURE_DIR)/$${trace_file}"; \
	docker run -d --name $(AIC_STACK)-vllm-capture \
	    --device /dev/kfd --device /dev/dri \
	    --ipc host \
	    --cap-add CAP_SYS_ADMIN --cap-add SYS_PTRACE \
	    --security-opt seccomp=unconfined \
	    -v "$(HF_HOME):/hf" \
	    -v "$(AIC_CAPTURE_DIR):/trace" \
	    -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub \
	    -e HF_TOKEN="$${HF_TOKEN:-}" -e HF_HUB_OFFLINE=0 \
	    -e ROCR_VISIBLE_DEVICES="$(AIC_CAPTURE_GPU)" \
	    -e VLLM_ROCM_USE_AITER=1 \
	    -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:False \
	    -e PYTHONUNBUFFERED=1 \
	    -e VLLM_EMULATOR_TRACE_STEP_CYCLE=1 \
	    -e "VLLM_EMULATOR_STEP_TRACE_OUTPUT=/trace/$${trace_file}" \
	    "$(_CAPTURE_IMAGE)" \
	    --model "$(AIC_CAPTURE_MODEL)" \
	    --host 0.0.0.0 --port 8000 \
	    --max-model-len "$(AIC_CAPTURE_MAX_MODEL_LEN)" \
	    --max-num-batched-tokens "$(AIC_CAPTURE_MAX_BATCHED_TOKENS)" \
	    --gpu-memory-utilization "$(AIC_CAPTURE_GPU_UTIL)" \
	    --no-enable-prefix-caching \
	    --attention-backend TRITON_ATTN \
	    --disable-access-log-for-endpoints "/health,/metrics,/v1/models" \
	    >/dev/null || { echo "FAIL: docker run failed" >&2; exit 1; }; \
	echo "Waiting for endpoint (weights download may take a few minutes) ..."; \
	_ready=0; for _i in $$(seq 1 60); do \
	    $(call aic_probe,$(AIC_STACK)-vllm-capture,8000,/v1/models) && { _ready=1; break; }; \
	    [ -z "$$(docker ps -q -f "name=^$(AIC_STACK)-vllm-capture$$")" ] && \
	        { docker logs --tail 40 $(AIC_STACK)-vllm-capture >&2; docker rm -f $(AIC_STACK)-vllm-capture >/dev/null 2>&1; exit 1; }; \
	    sleep 10; \
	done; \
	[ "$$_ready" != "1" ] && { echo "FAIL: endpoint never ready" >&2; docker rm -f $(AIC_STACK)-vllm-capture >/dev/null 2>&1; exit 1; }; \
	echo "Endpoint ready — running sweep ..."; \
	rc=0; _seed=0; \
	for point in $(AIC_CAPTURE_SWEEP); do \
	    _seed=$$((_seed+1)); \
	    isl=$$(echo "$$point" | cut -d, -f1); \
	    osl=$$(echo "$$point" | cut -d, -f2); \
	    conc=$$(echo "$$point" | cut -d, -f3); \
	    np=$$(echo "$$point" | cut -d, -f4); \
	    echo "--- isl=$$isl osl=$$osl c=$$conc n=$$np ---"; \
	    docker exec $(AIC_STACK)-vllm-capture vllm bench serve \
	        --host localhost --port 8000 \
	        --model "$(AIC_CAPTURE_MODEL)" \
	        --dataset-name random \
	        --random-input-len "$$isl" --random-output-len "$$osl" \
	        --num-prompts "$$np" --max-concurrency "$$conc" \
	        --ignore-eos --seed "$$_seed" \
	        --percentile-metrics ttft,tpot,itl,e2el \
	        --save-result --result-dir /trace/bench \
	        --result-filename "real-$${model_tag}-isl$${isl}-osl$${osl}-c$${conc}.json" \
	        2>&1 | sed 's/^/  [bench] /' || rc=1; \
	done; \
	echo "Sweep done (rc=$$rc); stopping server ..."; \
	docker stop -t 60 $(AIC_STACK)-vllm-capture >/dev/null 2>&1 || true; \
	sleep 3; \
	docker rm -f $(AIC_STACK)-vllm-capture >/dev/null 2>&1 || true; \
	[ -s "$(AIC_CAPTURE_DIR)/$$trace_file" ] || { echo "FAIL: trace not written" >&2; exit 1; }; \
	echo "Building profile pack ..."; \
	docker run --rm \
	    --user "$(shell id -u):$(shell id -g)" \
	    -v "$(AIC_CAPTURE_DIR):/trace" \
	    --entrypoint python3 "$(_CAPTURE_IMAGE)" \
	    -m vllm_emulator.profile.build_serving_profile_filtered \
	    "/trace/$$trace_file" "/trace/$$pack_name" \
	    --warmup-skip "$(AIC_CAPTURE_WARMUP_SKIP)" \
	    2>&1 | sed 's/^/  [pack] /'; \
	echo "Pack: $(AIC_CAPTURE_DIR)/$$pack_name"; \
	echo "Copy it to profiles/ and add a .capture.txt sibling to use it in CI."

# ---- rocjitsu VM test (single-machine, no GPU hardware required) ----------------
#
# On "-local": it means ONE MACHINE -- no cross-node coordination, as opposed
# to the distributed build in .slurm/run-build-distribute.sh -- and it is the
# same axis the sibling targets use (cliff-kvbench-local, test-emulate-local,
# stress-emulate-local, capture-profile-local).  It does NOT mean "not under
# Slurm".  The normal way to run this IS a Slurm job: the node is CPU-only and
# the GPU is emulated in software, so `sbatch .slurm/run-rocjitsu-cpu.sbatch`
# allocates a machine and this target does everything on it.  A workstation
# with /dev/kvm works identically.
#
# Boots an Ubuntu guest VM under QEMU with an emulated gfx1250 GPU (rocjitsu
# vfio-user server), builds the aic image for ROCM_ARCH=gfx1250 on the host
# (reusing it if already built — see RJ_FORCE_BUILD), loads it into the guest,
# and runs a single completion to verify the full stack.
#
# Requires: /dev/kvm, HF_TOKEN (for HF model download), docker, docker buildx.
# Images are pulled from sbates130272/batesste-ci-images-* on Docker Hub.
# The VM gets an emulated NVMe device (RJ_NVME_COUNT) used as lmcache L2 storage.

# All three come from the same 20261024.g9d2be1e build of batesste-ci-images,
# so bump them as a set — a mixed set is not a tested combination.
RJ_QEMU_IMAGE    ?= sbates130272/batesste-ci-images-ubuntu-qemu-libvfio-user-sbates-fork:20261024.g9d2be1e-qemu.f91f120-vfu.3719c3a
RJ_ROCJITSU_IMAGE ?= sbates130272/batesste-ci-images-ubuntu-rocm-rocjitsu:20261024.g9d2be1e-rocjitsu.98f6a72
RJ_QCOW2_IMAGE   ?= sbates130272/batesste-ci-images-ubuntu-qcow2-gen-rocjitsu:20261024.g9d2be1e-vm.resolute-rocjitsu-qm.c079195
RJ_ROCJITSU_ARCH ?= gfx1250
RJ_ROCJITSU_CONFIG ?= gfx1250_mi455x.json
RJ_VM_VCPUS      ?= 8
RJ_VM_MEM_MB     ?= 16384
RJ_SSH_PORT      ?= 12222
RJ_READY_S       ?= 300
RJ_WORK_DIR      ?= /tmp/aic-rocjitsu-test
# SmolLM2-135M (~270 MB fp16) fits in rocjitsu's 1 GiB VRAM budget.
RJ_MODEL         ?= HuggingFaceTB/SmolLM2-135M-Instruct
# L1 must be small enough that the cut-down flood still overflows it, or the
# anchors are never evicted and step 4 verifies nothing.  The preset produces
# 4 anchor + 12 flood chunks; at ~5.6 MiB per 256-token chunk for SmolLM2-135M
# (30 layers, 3 KV heads, head_dim 64, fp16 K+V) that is ~90 MiB total, so the
# old 0.3 GB held the entire working set and nothing could ever evict.
# 0.03 GB ~= 5 chunks: the anchors go in, the flood pushes them out to L2.
# Recompute this if RJ_MODEL or the RJ_TEST_* preset changes.
RJ_LMCACHE_L1_SIZE_GB ?= 0.03
# Number of emulated NVMe devices to attach via qemu-tool --nvme.
RJ_NVME_COUNT    ?= 1
RJ_NVME_MOUNT    ?= /mnt/lmcache-nvme
# Rebuild even when arch-matching images are already present.  The default
# reuses them: the image tag carries ROCM_ARCH, so a gfx1151 image can no longer
# masquerade as the gfx1250 one this test needs.  A rebuild is a multi-hour
# PyTorch + vLLM compile, so set AIC_CACHE_DIR to make one incremental.
RJ_FORCE_BUILD   ?= 0
# ProcessGroupNCCL monitor heartbeat, seconds (torch default 480).  See the
# note at [6d]: on a software-emulated GPU a collective can outlast the
# default and get the process killed mid-startup.
RJ_NCCL_HEARTBEAT_S ?= 3600
# Kernel capability probe at [6c.1].  [6c] only enumerates the device -- it
# never launches a kernel -- so on its own it cannot tell a slow emulator from
# one that cannot dispatch at all.  The probe walks a ladder from hipMalloc up
# to Triton and reports where it stops.  Off by default: it costs minutes, and
# a normal run wants the vLLM result, not the characterisation.
#   make test-rocjitsu-local RJ_PROBE=1 RJ_PROBE_ONLY=1
RJ_PROBE         ?= 0
# Stop after the probe instead of running vLLM.  Only meaningful with RJ_PROBE=1.
RJ_PROBE_ONLY    ?= 0
# Per-rung wall clock.  Each rung is a separate process killed at this limit,
# so a wedged kernel costs one rung, not the whole run.
RJ_PROBE_TIMEOUT ?= 300
# Extra flags for the probe, e.g. '--keep-going' or '--only gemm_small,triton'.
RJ_PROBE_ARGS    ?=
# vLLM refuses to start when --max-model-len exceeds the model's
# max_position_embeddings, so this cannot stay hardcoded once RJ_MODEL is
# tunable.  Minueza-32M caps at 2048 and job 68192070 died on exactly this:
# vLLM exited in seconds with a pydantic ValidationError, and the health wait
# then sat for its full 50 minutes watching a container that was already gone.
# Keep <= the model's max_position_embeddings (SmolLM2-135M 8192, Minueza-32M
# 2048).
RJ_MAX_MODEL_LEN ?= 4096
# vLLM's memory-profiling pass runs ONE forward pass this many tokens wide, and
# it is the single biggest cost in getting the engine to "healthy" here.
# compose defaults it to 4096, which nothing in this target overrode: at the
# emulator's measured 0.14 GFLOP/s (job 68190190) that is
#   2 * 135e6 params * 4096 tokens / 0.14 GFLOP/s ~= 2.2 h
# against a 50-minute health wait -- which is precisely why every run timed out
# silently, with the pass running but nowhere near done.  256 cuts it ~16x, to
# order-8-minutes.  Raise it only if a test needs wider batches than it profiles.
RJ_MAX_BATCHED_TOKENS ?= 256
# Health-wait budget for vllm-reset-test inside the guest, in 5 s ticks
# (600 = 50 min).  A variable rather than the literal it used to be, so the
# budget can be matched to RJ_MAX_BATCHED_TOKENS instead of guessed.
RJ_READY_RETRIES ?= 600

# Cut-down vllm_reset_test preset for the emulator.
#
# The stock test is sized for real hardware: 10 anchors x ~2090 tokens, 50
# flood prompts, 20 generated tokens each, under a 120 s per-request timeout.
# At the emulator's ~2 s/token (0.14 GFLOP/s against a 135M model) a single
# anchor prefill is ~115 min -- it would blow that per-request timeout by two
# orders of magnitude before the flood even starts.
#
# These keep the SHAPE of the test (fill L1 -> overflow -> evict to L2 ->
# reset the GPU prefix cache -> re-read and expect L1+L2 hits) while cutting
# the work.  Two constraints are load-bearing and must move together:
#   * ANCHOR_REPS >= 6, so a prompt still spans more than one 256-token
#     LMCache chunk -- measured, 6 reps is 2 chunks and 4 reps is only 1,
#     and at one chunk there is nothing to chunk or evict;
#   * RJ_LMCACHE_L1_SIZE_GB small enough that the reduced flood still
#     overflows L1, or no eviction happens and the test passes vacuously.
# The timeout rises because each request is genuinely slow here, not stuck.
RJ_TEST_ANCHORS     ?= 2
RJ_TEST_FLOOD       ?= 6
# 6 reps.  Measured, not estimated: the preamble sentence tokenizes to ~97
# tokens for SmolLM2-135M and ~104 for Minueza-32M, so 6 reps is 583-625
# tokens = 2 full 256-token chunks.  4 reps is only 389-417 tokens -- ONE
# chunk -- which would leave nothing for chunk-level eviction to act on and
# pass vacuously.  Re-measure if RJ_MODEL changes; tokenizers differ.
RJ_TEST_ANCHOR_REPS ?= 6
RJ_TEST_MAX_TOKENS  ?= 4
RJ_TEST_TIMEOUT     ?= 1800
# What bake tags the stack for RJ_ROCJITSU_ARCH: the tag, the five image refs
# and the client image's, in the order of the --get below.  Asked of bake once, on first use, so
# only the rocjitsu targets (and list-vars) pay for a second `bake --print`.
# The host's IMAGE_TAG is dropped (it carries the HOST's ROCM_ARCH, and bake
# would take it over its own derivation) and so is any registry prefix: these
# are the bare local names compose resolves in the guest.
_rj_bake = $(if $(_RJ_BAKE_DONE),,$(eval _RJ_BAKE := $(shell env -u IMAGE_TAG \
    $(_FRAMEWORK_VERSION_ENV) ROCM_ARCH=$(call _shell_quote,$(RJ_ROCJITSU_ARCH)) AIC_IMAGE_PREFIX= \
    $(REPO_ROOT)/docker/scripts/aic-bake-env.sh --get IMAGE_TAG VLLM_IMAGE_REF LMCACHE_IMAGE_REF \
    NVME_EXPORTER_IMAGE_REF RDMA_EXPORTER_IMAGE_REF HSA_SNOOP_IMAGE_REF CLIENT_IMAGE_REF))$(eval _RJ_BAKE_DONE := 1))$(_RJ_BAKE)
_RJ_IMAGE_TAG         = $(word 1,$(_rj_bake))
RJ_IMAGE_REF         ?= $(word 2,$(_rj_bake))
RJ_LMCACHE_IMAGE_REF ?= $(word 3,$(_rj_bake))

# Every locally-built image of the stack the guest needs, in ONE place.  [2/6]
# iterates this, and [4b] and [6b] iterate it with the client image added: they used to carry three hand-copied lists, and the hsa-snoop
# tag drifted between them (fixed in 519bfd9) because only two were updated.
# Still hand-maintained against compose -- `docker compose --profile cache
# --profile monitoring config --images` is the check when adding a service.
#
# hsa-snoop's tag is its own ref, the same for every arch; [6d] hands it to the
# guest's compose explicitly.
RJ_HSA_SNOOP_IMAGE_REF ?= $(word 6,$(_rj_bake))
RJ_LOCAL_IMAGES  = $(RJ_IMAGE_REF) $(RJ_LMCACHE_IMAGE_REF) \
                   $(wordlist 4,5,$(_rj_bake)) \
                   $(RJ_HSA_SNOOP_IMAGE_REF)

# aic-client, where the guest's vllm-reset-test runs.  It has no arch and is in
# no registry, so it stays out of RJ_LOCAL_IMAGES (which [2/6] pulls or builds
# as one set, and CI assembles by position): [2b] builds it when it is missing.
# A probe-only run never reaches the reset test, so it leaves the image out.
RJ_CLIENT_IMAGE_REF ?= $(word 7,$(_rj_bake))
RJ_VM_IMAGES         = $(RJ_LOCAL_IMAGES) $(if $(filter 1,$(RJ_PROBE_ONLY)),,$(RJ_CLIENT_IMAGE_REF))

# Pull the stack from a registry instead of building it, then retag to the bare
# local names compose expects.  This is how CI avoids a 3-4 h cold build: the
# publish workflow bakes and pushes, this pulls.  Empty = build locally.
# Set to e.g. ghcr.io/rocm/rocm-aic/ (trailing slash required).
RJ_IMAGE_PREFIX  ?=
# Short alias the images were pushed under (AIC_IMAGE_EXTRA_TAG at push time).
RJ_IMAGE_ALIAS   ?= $(RJ_ROCJITSU_ARCH)

# The arch-tagged name the target expects aic-vllm under.  CI retags a
# workflow_dispatch-supplied image to this so [2/6] counts it as present
# instead of pulling or rebuilding over the top of it.
.PHONY: print-rj-image-ref print-rj-images
print-rj-image-ref:
	@echo '$(RJ_IMAGE_REF)'

print-rj-images:
	@for _img in $(RJ_LOCAL_IMAGES); do echo "$$_img"; done

# Pull every image in RJ_LOCAL_IMAGES from RJ_IMAGE_PREFIX and retag it to the
# bare local name compose resolves.  Separate target so [2/6] can use its exit
# status as the "did the registry have the stack?" test and fall through to a
# local build when it did not -- a first-ever run, or a nightly publish that
# failed, should cost a slow build, not a hard failure.
# All-or-nothing on purpose: a half-pulled stack would fail later, inside the
# guest, as a confusing compose error.
.PHONY: _rj-pull-images
_rj-pull-images:
	@echo "[2/6] Pulling $(RJ_ROCJITSU_ARCH) images from $(RJ_IMAGE_PREFIX) (alias :$(RJ_IMAGE_ALIAS)) ..."
	@for _img in $(RJ_LOCAL_IMAGES); do \
	    _name=$${_img%%:*}; \
	    _remote="$(RJ_IMAGE_PREFIX)$$_name:$(RJ_IMAGE_ALIAS)"; \
	    echo "        $$_remote -> $$_img"; \
	    docker pull -q "$$_remote" >/dev/null || { \
	        echo "  could not pull $$_remote — falling back to a local build" >&2; \
	        exit 1; }; \
	    docker tag "$$_remote" "$$_img"; \
	done

# prep-dirs mkdir's NVME_DATA and NFS_DATA, which default to /mnt/lmcache-*.
# This test stores nothing on the host -- L2 lives on the VM's *emulated* NVMe
# (RJ_NVME_COUNT), mounted at RJ_NVME_MOUNT inside the guest -- so those two
# host paths are inert here.  Creating them needs root, which made the target
# unrunnable as a normal user on any machine without them pre-created.
# Target-specific variables propagate to prerequisites, so prep-dirs sees these.
test-rocjitsu-local: NVME_DATA := $(RJ_WORK_DIR)/host-nvme-unused
test-rocjitsu-local: NFS_DATA  := $(RJ_WORK_DIR)/host-nfs-unused

test-rocjitsu-local: prep-dirs
	@test -c /dev/kvm || { echo "ERROR: /dev/kvm not found — KVM is required" >&2; exit 1; }
	@test -n "$(HF_TOKEN)" || { echo "ERROR: HF_TOKEN is not set (needed for model download inside VM)" >&2; exit 1; }
	@test -n "$(_RJ_IMAGE_TAG)" || { \
		echo "ERROR: could not resolve the $(RJ_ROCJITSU_ARCH) image tag (docker buildx bake --print failed)" >&2; exit 1; }
	@test -n "$(patsubst v%,%,$(strip $(LMCACHE_REF)))" || { \
		echo "ERROR: LMCACHE_REF is unresolved: docker buildx bake is required, or pass LMCACHE_REF=<ref>" >&2; exit 1; }
	@echo "=== test-rocjitsu-local: arch=$(RJ_ROCJITSU_ARCH) model=$(RJ_MODEL) image=$(RJ_IMAGE_REF) ==="
	@echo "[1/6] Pulling CI images ..."
	@docker pull -q "$(RJ_QEMU_IMAGE)"
	@docker pull -q "$(RJ_ROCJITSU_IMAGE)"
	@docker pull -q "$(RJ_QCOW2_IMAGE)"
	@_have=1; \
	for _img in $(RJ_LOCAL_IMAGES); do \
	    docker image inspect "$$_img" >/dev/null 2>&1 || { _have=0; break; }; \
	done; \
	if [ "$(RJ_FORCE_BUILD)" != "1" ] && [ "$$_have" = "1" ]; then \
	    echo "[2/6] Reusing existing $(RJ_ROCJITSU_ARCH) images (RJ_FORCE_BUILD=1 to rebuild):"; \
	    for _img in $(RJ_LOCAL_IMAGES); do echo "        $$_img"; done; \
	elif [ "$(RJ_FORCE_BUILD)" != "1" ] && [ -n "$(strip $(RJ_IMAGE_PREFIX))" ] && \
	     $(MAKE) --no-print-directory _rj-pull-images; then \
	    echo "[2/6] Pulled the $(RJ_ROCJITSU_ARCH) stack from $(RJ_IMAGE_PREFIX)"; \
	else \
	    echo "[2/6] Building the $(RJ_ROCJITSU_ARCH) stack on the host ..."; \
	    ROCM_ARCH=$(RJ_ROCJITSU_ARCH) $(MAKE) --no-print-directory build IMAGE_TAG="$(_RJ_IMAGE_TAG)"; \
	fi
	@if [ "$(RJ_PROBE_ONLY)" = "1" ]; then \
	    echo "[2b/6] Client image skipped (RJ_PROBE_ONLY=1)"; \
	elif [ -z "$(RJ_CLIENT_IMAGE_REF)" ]; then \
	    echo "ERROR: could not resolve the client image ref (docker buildx bake --print failed)" >&2; exit 1; \
	elif [ "$(RJ_FORCE_BUILD)" != "1" ] && docker image inspect "$(RJ_CLIENT_IMAGE_REF)" >/dev/null 2>&1; then \
	    echo "[2b/6] Reusing existing $(RJ_CLIENT_IMAGE_REF)"; \
	else \
	    echo "[2b/6] Building $(RJ_CLIENT_IMAGE_REF) on the host ..."; \
	    $(MAKE) --no-print-directory client-build AIC_IMAGE_PREFIX=; \
	fi
	@echo "[3/6] Extracting guest disk and credentials ..."
	@mkdir -p "$(RJ_WORK_DIR)/vm" "$(RJ_WORK_DIR)/fw"
	@if [ -f "$(RJ_WORK_DIR)/vm/vm-info.json" ]; then \
	    echo "  Guest disk already present — skipping extraction (delete $(RJ_WORK_DIR)/vm to force)"; \
	else \
	    echo "  Extracting from $(RJ_QCOW2_IMAGE) ..."; \
	    _cid=$$(docker create "$(RJ_QCOW2_IMAGE)") && \
	    docker cp "$$_cid:/output/." "$(RJ_WORK_DIR)/vm" && \
	    docker rm "$$_cid" >/dev/null; \
	fi
	@chmod 600 "$(RJ_WORK_DIR)/vm/id_rsa" 2>/dev/null || true
	@echo "[4/6] Generating guest firmware ..."
	@docker run --rm -v "$(RJ_WORK_DIR)/fw:/out" --entrypoint sh busybox -c "rm -rf /out/*"
	@docker run --rm -v "$(RJ_WORK_DIR)/fw:/out" "$(RJ_ROCJITSU_IMAGE)" \
	    python3 /usr/local/bin/vfio_guest_firmware.py --output /out \
	    2>&1 | sed 's/^/  [fw] /'
	@mkdir -p "$(RJ_WORK_DIR)/shared/metrics" "$(RJ_WORK_DIR)/shared/images"
	@echo "[4b/6] Pre-saving images to shared dir (runs in background while VM boots) ..."
	@for _img in $(RJ_VM_IMAGES); do \
	    _slug=$$(echo "$$_img" | tr '/: ' '___'); \
	    _tar="$(RJ_WORK_DIR)/shared/images/$$_slug.tar"; \
	    _local_id=$$(docker inspect --format '{{.ID}}' "$$_img" 2>/dev/null); \
	    _cached_id=$$(cat "$$_tar.id" 2>/dev/null); \
	    if [ "$$_local_id" = "$$_cached_id" ] && [ -f "$$_tar" ]; then \
	        echo "  $$_img — tar cache hit, skipping save"; \
	        touch "$$_tar.done"; \
	    else \
	        echo "  $$_img — saving to $$_tar ..."; \
	        rm -f "$$_tar.done"; \
	        (docker save "$$_img" -o "$$_tar" && echo "$$_local_id" > "$$_tar.id" \
	            && touch "$$_tar.done" && echo "  $$_img — save done") & \
	    fi; \
	done
	@rsync -a --delete --exclude='.git' --exclude='__pycache__' --exclude='*.pyc' \
	    --exclude='.venv' --exclude='logs/' --exclude='$(notdir $(RJ_WORK_DIR))/' \
	    "$(REPO_ROOT)/" "$(RJ_WORK_DIR)/shared/repo/"
	@echo "[5/6] Starting rocjitsu + QEMU VM ..."
	@docker network create aic-rj-net 2>/dev/null || true
	@docker run --rm -v /tmp/aic-rj-vfu:/vfu --entrypoint sh busybox -c "rm -rf /vfu" 2>/dev/null || true
	@mkdir -p /tmp/aic-rj-vfu
	@docker rm -f aic-rj-rocjitsu aic-rj-qemu 2>/dev/null || true
	@docker run -d --name aic-rj-rocjitsu \
	    --network aic-rj-net \
	    -v "$(RJ_WORK_DIR)/fw:/firmware:ro" \
	    -v /tmp/aic-rj-vfu:/run/vfu \
	    "$(RJ_ROCJITSU_IMAGE)" \
	    rocjitsu \
	        --config "/usr/local/share/rocjitsu/configs/$(RJ_ROCJITSU_CONFIG)" \
	        --vfio-socket /run/vfu/rocjitsu.sock \
	    >/dev/null
	@echo "  Waiting for rocjitsu socket ..."
	@for _i in $$(seq 1 30); do \
	    [ -S /tmp/aic-rj-vfu/rocjitsu.sock ] && break; \
	    sleep 2; \
	done; \
	[ -S /tmp/aic-rj-vfu/rocjitsu.sock ] || { \
	    echo "FAIL: rocjitsu socket did not appear" >&2; \
	    docker logs aic-rj-rocjitsu 2>&1 | tail -20; \
	    docker rm -f aic-rj-rocjitsu >/dev/null 2>&1; \
	    docker run --rm -v /tmp/aic-rj-vfu:/vfu --entrypoint sh busybox -c "rm -rf /vfu" 2>/dev/null || true; \
	    exit 1; \
	}
	@_vminfo="$(RJ_WORK_DIR)/vm/vm-info.json"; \
	_vmname=$$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['vm_name'])" "$$_vminfo"); \
	_vmuser=$$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['username'])" "$$_vminfo"); \
	echo "  vm_name=$$_vmname user=$$_vmuser"; \
	docker run -d --name aic-rj-qemu \
	    --network aic-rj-net \
	    --device /dev/kvm \
	    --shm-size 12g \
	    -v "$(RJ_WORK_DIR)/vm:/output" \
	    -v /tmp/aic-rj-vfu:/tmp/vfio-sockets:ro \
	    -v "$(RJ_WORK_DIR)/shared:$(RJ_WORK_DIR)/shared" \
	    -p "$(RJ_SSH_PORT):2222" \
	    --entrypoint qemu-tool \
	    "$(RJ_QEMU_IMAGE)" \
	    run-vm \
	        --images /output \
	        --vm-name "$$_vmname" \
	        --vcpus "$(RJ_VM_VCPUS)" \
	        --vmem "$(RJ_VM_MEM_MB)" \
	        --ssh-port 2222 \
	        --kvm \
	        --nvme "$(RJ_NVME_COUNT)" \
	        --filesystem "$(RJ_WORK_DIR)/shared" \
	        --vfio-userdev /tmp/vfio-sockets/rocjitsu.sock \
	    >/dev/null; \
	echo "  QEMU container started (vm=$$_vmname user=$$_vmuser)"
	@echo "  Waiting up to $(RJ_READY_S)s for SSH in VM ..."
	@_key="$(RJ_WORK_DIR)/vm/id_rsa"; \
	_vmuser=$$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['username'])" \
	    "$(RJ_WORK_DIR)/vm/vm-info.json"); \
	_ssh_flags="-i $$_key -o StrictHostKeyChecking=no -o ConnectTimeout=5 \
	    -o BatchMode=yes -p $(RJ_SSH_PORT)"; \
	_ready=0; \
	for _i in $$(seq 1 $$(($(RJ_READY_S)/5))); do \
	    if ssh $$_ssh_flags "$$_vmuser@localhost" true 2>/dev/null; then _ready=1; break; fi; \
	    sleep 5; \
	done; \
	[ "$$_ready" = "1" ] || { \
	    echo "FAIL: VM did not become SSH-reachable within $(RJ_READY_S)s" >&2; \
	    docker logs aic-rj-qemu 2>&1 | tail -30; \
	    docker rm -f aic-rj-qemu aic-rj-rocjitsu >/dev/null 2>&1; \
	    docker run --rm -v /tmp/aic-rj-vfu:/vfu --entrypoint sh busybox -c "rm -rf /vfu" 2>/dev/null || true; \
	    exit 1; \
	}
	@echo "[6/6] Loading image into VM and running test completion ..."
	@_key="$(RJ_WORK_DIR)/vm/id_rsa"; \
	_vmuser=$$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['username'])" \
	    "$(RJ_WORK_DIR)/vm/vm-info.json"); \
	_ssh_flags="-i $$_key -o StrictHostKeyChecking=no -o BatchMode=yes -p $(RJ_SSH_PORT)"; \
	echo "  Mounting 9p shared filesystem in VM ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "sudo mkdir -p /rj-share && \
	     mountpoint -q /rj-share || \
	     sudo mount -t 9p -o trans=virtio,version=9p2000.L hostfs /rj-share" \
	    2>&1 | sed 's/^/  [9p] /'; \
	echo "  Installing Docker in VM if not present ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "sudo rm -f /etc/apt/sources.list.d/rocm.sources && sudo apt-get update -qq 2>/dev/null; true" \
	    2>&1 | sed 's/^/  [apt-cleanup] /'; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "which docker >/dev/null 2>&1 || \
	         (curl -fsSL https://get.docker.com | sudo sh && sudo usermod -aG docker $$_vmuser)" \
	    2>&1 | sed 's/^/  [docker-install] /'; \
	echo "  Installing generated firmware into VM ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" "sudo mkdir -p /lib/firmware/amdgpu"; \
	for _fw in "$(RJ_WORK_DIR)/fw"/*; do \
	    scp -i $$_key -o StrictHostKeyChecking=no -P "$(RJ_SSH_PORT)" \
	        "$$_fw" "$$_vmuser@localhost:/tmp/" 2>/dev/null; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" \
	        "sudo mv /tmp/$$(basename $$_fw) /lib/firmware/amdgpu/" 2>/dev/null; \
	done; \
	echo "  Probing amdgpu via amdgpu-probe (emu_mode=1 fw_load_type=0) ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" "amdgpu-probe" \
	    2>&1 | sed 's/^/  [amdgpu] /'; \
	echo "  Waiting for /dev/kfd in VM (amdgpu must bind to rocjitsu vfio-user device) ..."; \
	_kfd_ready=0; \
	for _i in $$(seq 1 30); do \
	    if ssh $$_ssh_flags "$$_vmuser@localhost" "test -c /dev/kfd" 2>/dev/null; then \
	        _kfd_ready=1; break; \
	    fi; \
	    sleep 5; \
	done; \
	if [ "$$_kfd_ready" != "1" ]; then \
	    echo "FAIL: /dev/kfd did not appear in VM after 150s — amdgpu did not bind" >&2; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" "sudo dmesg | grep -i 'amdgpu\|kfd\|vfio' | tail -30" \
	        2>&1 | sed 's/^/  [dmesg] /'; \
	    docker logs aic-rj-rocjitsu 2>&1 | tail -20 | sed 's/^/  [rocjitsu] /'; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" "sudo poweroff" 2>/dev/null || true; sleep 5; \
	    docker rm -f aic-rj-qemu aic-rj-rocjitsu >/dev/null 2>&1; \
	    docker run --rm -v /tmp/aic-rj-vfu:/vfu --entrypoint sh busybox -c "rm -rf /vfu" 2>/dev/null || true; \
	    exit 1; \
	fi; \
	echo "  /dev/kfd present — amdgpu bound to rocjitsu GPU"; \
	echo "  [6a] Setting up NVMe L2 storage ..."; \
	_nvme=$$(ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "ls /dev/nvme*n1 2>/dev/null | head -1"); \
	[ -n "$$_nvme" ] || { echo "FAIL: no NVMe device in VM" >&2; _rc=1; }; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "sudo mkfs.ext4 -q $$_nvme && sudo mkdir -p $(RJ_NVME_MOUNT) \
	     && sudo mount $$_nvme $(RJ_NVME_MOUNT) \
	     && sudo chmod 1777 $(RJ_NVME_MOUNT)" \
	    2>&1 | sed 's/^/  [nvme] /'; \
	echo "  NVMe $$_nvme mounted at $(RJ_NVME_MOUNT)"; \
	echo "  [6b] Loading images into VM (via 9p shared dir) ..."; \
	for _img in $(RJ_VM_IMAGES); do \
	    _slug=$$(echo "$$_img" | tr '/: ' '___'); \
	    _tar="$(RJ_WORK_DIR)/shared/images/$$_slug.tar"; \
	    _rj_tar="/rj-share/images/$$_slug.tar"; \
	    _local_id=$$(docker inspect --format '{{.ID}}' "$$_img" 2>/dev/null); \
	    _vm_id=$$(ssh $$_ssh_flags "$$_vmuser@localhost" \
	        "sudo docker inspect --format '{{.ID}}' '$$_img' 2>/dev/null" 2>/dev/null); \
	    if [ -n "$$_local_id" ] && [ "$$_local_id" = "$$_vm_id" ]; then \
	        echo "  $$_img already in VM — skipping"; \
	    else \
	        echo "  Waiting for $$_img tar ..."; \
	        _waited=0; \
	        while [ ! -f "$$_tar.done" ] && [ "$$_waited" -lt 600 ]; do \
	            sleep 2; _waited=$$(($$_waited+2)); \
	        done; \
	        [ -f "$$_tar.done" ] || { echo "WARN: save did not finish, loading anyway"; }; \
	        echo "  Loading $$_img from 9p share ..."; \
	        ssh $$_ssh_flags "$$_vmuser@localhost" "sudo docker load -i $$_rj_tar" \
	            2>&1 | sed 's/^/  [load] /'; \
	    fi; \
	done; \
	echo "  [6b.1] Patching images with missing deps ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "printf 'FROM %s\nRUN pip3 install openai -q\n' '$(RJ_LMCACHE_IMAGE_REF)' | \
	         sudo docker build -q -t '$(RJ_LMCACHE_IMAGE_REF)' -f - /tmp 2>&1 && \
	     printf 'FROM %s\nRUN pip3 install --no-deps lmcache==$(patsubst v%,%,$(LMCACHE_REF)) -q\n' '$(RJ_IMAGE_REF)' | \
	         sudo docker build -q -t '$(RJ_IMAGE_REF)' -f - /tmp 2>&1" \
	    2>&1 | sed 's/^/  [patch] /'; \
	echo "  [6b.2] Pulling public monitoring images inside VM ..."; \
	_cd="$(CURDIR)/docker/scripts/aic-compose-default.sh"; \
	_imgs="$$("$$_cd" AIC_PROM_IMAGE) $$("$$_cd" AIC_GRAFANA_IMAGE)"; \
	_imgs="$$_imgs $$("$$_cd" AIC_NODE_EXPORTER_IMAGE) $$("$$_cd" AIC_AMDGPU_EXPORTER_IMAGE)"; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "for img in $$_imgs \
	                grafana/loki:3.7.11 grafana/alloy:v1.23.0 python:3.12-slim; do \
	         sudo docker image inspect \$$img >/dev/null 2>&1 \
	             && echo \"  \$$img already present\" \
	             || { echo \"  Pulling \$$img ...\"; sudo docker pull -q \$$img; }; \
	     done" \
	    2>&1 | sed 's/^/  [pull] /'; \
	echo "  [6c] GPU sanity check via torch.cuda ..."; \
	_kfd_gid=$$(ssh $$_ssh_flags "$$_vmuser@localhost" "stat -c %g /dev/kfd"); \
	_render=$$(ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "ls /dev/dri/renderD* 2>/dev/null | grep -m1 ."); \
	echo "  kfd_gid=$$_kfd_gid render=$$_render"; \
	_gpu_out=$$(ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "sudo docker run --rm \
	        --device /dev/kfd $${_render:+--device $$_render} \
	        --group-add video --group-add $$_kfd_gid \
	        --entrypoint python3 $(RJ_IMAGE_REF) \
	        -c 'import torch; avail=torch.cuda.is_available(); cnt=torch.cuda.device_count(); arch=torch.cuda.get_device_properties(0).gcnArchName if avail else \"none\"; print(f\"available={avail} count={cnt} arch={arch}\")'" \
	    2>&1); \
	echo "  $$_gpu_out"; \
	echo "$$_gpu_out" | grep -q 'available=True' \
	    || { echo "FAIL: torch.cuda not available in container" >&2; _rc=1; }; \
	_arch=$$(echo "$$_gpu_out" | grep -o 'arch=[^ ]*' | cut -d= -f2); \
	[ "$$_arch" = "$(RJ_ROCJITSU_ARCH)" ] \
	    || { echo "FAIL: expected arch=$(RJ_ROCJITSU_ARCH), got $$_arch" >&2; _rc=1; }; \
	echo "  GPU check done (arch=$$_arch)"; \
	if [ "$(RJ_PROBE)" = "1" ]; then \
	    echo "  [6c.1] Kernel capability probe ($(RJ_PROBE_TIMEOUT)s per rung) ..."; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" \
	        "sudo docker run --rm \
	            --device /dev/kfd $${_render:+--device $$_render} \
	            --group-add video --group-add $$_kfd_gid \
	            -v /rj-share/repo/docker/scripts:/probe:ro \
	            -e TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=$(RJ_NCCL_HEARTBEAT_S) \
	            --entrypoint python3 $(RJ_IMAGE_REF) \
	            -I /probe/rocjitsu-gpu-probe.py \
	                --timeout $(RJ_PROBE_TIMEOUT) $(RJ_PROBE_ARGS)" \
	        2>&1 | sed 's/^/  [probe] /'; \
	    echo "  --- rocjitsu emulator log (probe window) ---"; \
	    docker logs --tail 40 aic-rj-rocjitsu 2>&1 | sed 's/^/  [rocjitsu] /'; \
	fi; \
	if [ "$(RJ_PROBE_ONLY)" = "1" ]; then \
	    echo "  [6d] skipped (RJ_PROBE_ONLY=1)"; \
	else \
	echo "  [6d] Mounting shared dir via 9p and running make vllm-reset-test ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "sudo chmod 1777 /rj-share/metrics" \
	    2>&1 | sed 's/^/  [mount] /'; \
	printf '%s\n' \
	  'set -e' \
	  'mkdir -p /tmp/hf-home /tmp/aic-logs/lmcache /tmp/aic-logs/vllm /tmp/aic-logs/kvbench /tmp/aic-logs/manual/results /tmp/aic-logs/manual/plots /tmp/lmcache-nfs' \
	  '# prep-dirs mkdir -p s NVME_DATA too.  It is a mount point created by' \
	  '# [6a], so it exists, but report its state up front: a failure here is' \
	  '# otherwise a bare "mkdir: Permission denied" with no path to go on.' \
	  'ls -ld $(RJ_NVME_MOUNT) /tmp/lmcache-nfs /tmp/aic-logs /tmp/hf-home || true' \
	  "export IMAGE_TAG='$(_RJ_IMAGE_TAG)' VLLM_MODEL='$(RJ_MODEL)'" \
	  'export VLM_LOAD_FORMAT=auto VLM_MAX_MODEL_LEN=$(RJ_MAX_MODEL_LEN) VLM_GPU_MEMORY_UTILIZATION=0.85' \
	  'export VLM_MAX_NUM_BATCHED_TOKENS=$(RJ_MAX_BATCHED_TOKENS)' \
	  '# Cut-down reset-test preset -- see RJ_TEST_* in mk/bench.mk.' \
	  'export AIC_TEST_ANCHORS=$(RJ_TEST_ANCHORS) AIC_TEST_FLOOD=$(RJ_TEST_FLOOD)' \
	  'export AIC_TEST_ANCHOR_REPS=$(RJ_TEST_ANCHOR_REPS)' \
	  'export AIC_TEST_MAX_TOKENS=$(RJ_TEST_MAX_TOKENS)' \
	  'export AIC_TEST_TIMEOUT=$(RJ_TEST_TIMEOUT) AIC_TEST_MODEL=$(RJ_MODEL)' \
	  'export _KC='"'"'{\"enable_jit_warmup\":false,\"enable_cutedsl_warmup\":false,\"enable_flashinfer_autotune\":false}'"'"'' \
	  'export VLLM_EXTRA_ARGS="--num-gpu-blocks-override 50 --kernel-config $$_KC"' \
	  'export ROCM_ARCH=$(RJ_ROCJITSU_ARCH) LMCACHE_L1_SIZE_GB=$(RJ_LMCACHE_L1_SIZE_GB)' \
	  'export AIC_L2_BACKEND=none NVME_DATA=$(RJ_NVME_MOUNT) NFS_DATA=/tmp/lmcache-nfs' \
	  'export AIC_METRICS_DIR=/rj-share/metrics AIC_EXPORTERS=0 HF_HOME=/tmp/hf-home' \
	  'export LOG=/tmp/aic-logs BENCH_LOGDIR=/tmp/aic-logs/manual HF_TOKEN=$(HF_TOKEN)' \
	  '# rocjitsu emulates the GPU in software, so a collective that takes' \
	  '# milliseconds on silicon can take many minutes.  The ProcessGroupNCCL' \
	  '# monitor kills the process when its heartbeat stalls for' \
	  '# TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC (default 480), which is what ended' \
	  '# run 68184413: vLLM loaded the model in 9s, enqueued a collective, and' \
	  '# was terminated 480s later having made no visible progress.  Raised, not' \
	  '# disabled, so a genuine hang still fails the run instead of hanging it.' \
	  'export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=$(RJ_NCCL_HEARTBEAT_S)' \
	  '# vllm-reset-test: real GPU; kernel-config disables JIT warmup; weight loading ~7s/270MB on rocjitsu' \
	  '# set -e is on, so a bare `make ...; echo rc=$$?` never reaches the echo:' \
	  '# the script aborts on make failure and the caller only ever sees "rc=?".' \
	  '# Run it in an if so the real status is always reported.' \
	  '# The image refs go on the command line: the guest make would otherwise' \
	  '# ask its own docker buildx, and leaves compose on :latest without one.' \
	  'if make -C /rj-share/repo vllm-reset-test AIC_STACK=$(AIC_STACK) VLM_READY_RETRIES=$(RJ_READY_RETRIES) VLLM_IMAGE_REF=$(RJ_IMAGE_REF) LMCACHE_IMAGE_REF=$(RJ_LMCACHE_IMAGE_REF) HSA_SNOOP_IMAGE=$(RJ_HSA_SNOOP_IMAGE_REF) AIC_CLIENT_IMAGE=$(RJ_CLIENT_IMAGE_REF); then' \
	  '    echo vllm_reset_test_rc=0' \
	  'else' \
	  '    echo vllm_reset_test_rc=$$?' \
	  'fi' \
	  > /tmp/aic-rj-inner.sh; \
	chmod 600 /tmp/aic-rj-inner.sh; \
	scp -i $$_key -o StrictHostKeyChecking=no -P "$(RJ_SSH_PORT)" \
	    /tmp/aic-rj-inner.sh "$$_vmuser@localhost:/tmp/aic-rj-inner.sh" 2>/dev/null; \
	rm -f /tmp/aic-rj-inner.sh; \
	ssh $$_ssh_flags "$$_vmuser@localhost" "bash /tmp/aic-rj-inner.sh 2>&1" \
	    | tee /tmp/aic-rj-make.log | sed 's/^/  [make] /'; \
	_make_rc=$$(grep -o 'vllm_reset_test_rc=[0-9]*' /tmp/aic-rj-make.log | cut -d= -f2); \
	if [ "$${_make_rc:-1}" != "0" ]; then \
	    echo "FAIL: vllm-reset-test failed inside VM (rc=$${_make_rc:-?})" >&2; \
	    echo "  --- lmcache logs ---"; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" \
	        "sudo docker logs $(AIC_STACK)-lmcache 2>&1 | tail -30" \
	        2>&1 | sed 's/^/  [lmcache] /'; \
	    echo "  --- vllm logs ---"; \
	    ssh $$_ssh_flags "$$_vmuser@localhost" \
	        "sudo docker logs $(AIC_STACK)-vllm-gpu0 2>&1 | tail -250" \
	        2>&1 | sed 's/^/  [vllm] /'; \
	    echo "  --- rocjitsu emulator log ---"; \
	    docker logs --tail 40 aic-rj-rocjitsu 2>&1 | sed 's/^/  [rocjitsu] /'; \
	    _rc=1; \
	fi; \
	fi; \
	echo "  Cleaning up compose stack ...";\
	ssh $$_ssh_flags "$$_vmuser@localhost" \
	    "make -C /rj-share/repo down AIC_STACK=$(AIC_STACK) LOG=/tmp/aic-logs \
	      BENCH_LOGDIR=/tmp/aic-logs/manual 2>/dev/null" \
	    2>/dev/null || true; \
	echo "  Cleaning up containers ..."; \
	ssh $$_ssh_flags "$$_vmuser@localhost" "sudo poweroff" 2>/dev/null || true; \
	sleep 5; \
	docker rm -f aic-rj-qemu aic-rj-rocjitsu >/dev/null 2>&1 || true; \
	docker network rm aic-rj-net >/dev/null 2>&1 || true; \
	docker run --rm -v /tmp/aic-rj-vfu:/vfu --entrypoint sh busybox -c "rm -rf /vfu/*" 2>/dev/null || true; \
	rmdir /tmp/aic-rj-vfu 2>/dev/null || true; \
	[ "$${_rc:-0}" = "0" ] && echo "=== PASS: rocjitsu VM test complete ===" || \
	    { echo "=== FAIL: rocjitsu VM test failed ===" >&2; exit 1; }
