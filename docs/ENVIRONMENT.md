# Key Environment Variables

This table is the reference for what each variable means. For what they are set
to *right now* — defaults, SPUR overrides and anything you pass on the command
line, all resolved — run:

```bash
make list-vars
make list-vars ROCM_ARCH=gfx1201 AIC_SPUR_CLUSTER=1   # see the effect of an override
```

| Variable | Default | Description |
| --- | --- | --- |
| `ROCM_ARCH` | auto-detected | GPU arch, e.g. `gfx942`; `;`-separated list for a multi-arch build |
| `HF_TOKEN` | — | HuggingFace access token (required) |
| `HF_TOKEN_FILE` | — | Path to a file holding the token; used when `HF_TOKEN` is unset |
| `VLLM_MODEL` | `openai/gpt-oss-120b` | Model to serve |
| `NVME_DATA` | `/mnt/lmcache-nvme` | Host path for NVMe L2a pool |
| `NFS_DATA` | `/mnt/lmcache-nfs` | Host path for NFS-over-RDMA L2b pool |
| `GDS_SLAB_DATA` | — | Host path for GDS NVMe slab (GDS L1 mode only) |
| `GDS_MODE` | — | Set to `1` to enable GDS L1 mode |
| `AIC_L2_BACKEND` | `nixl` | LMCache L2 backend: `nixl` (AIS_MT NVMe + POSIX NFS), `nixl_posix` (NIXL POSIX plugin — no hipFile P2PDMA, so this is the RDNA / CPU-node choice), `nixl_posix_dynamic`, `local_disk` (native LocalDiskBackend via a mounted config), or `none` (DRAM-only L1) |
| `KV_TRANSFER_ARG` | LMCacheMPConnector JSON | vLLM `--kv-transfer-config` arg; empty = plain vLLM (the cliff `vram` baseline). Wrap the JSON in single quotes |
| `VLLM_IPC_MODE` | `service:lmcache` | vLLM IPC namespace mode. Cache-backed runs join LMCache's shareable namespace; use `shareable` when launching vLLM alone |
| `AIC_SHM_SIZE` | `64gb` | Capacity of the private `/dev/shm` used by LMCache and vLLM; increase if LMCache's L1 request is larger |
| `LMCACHE_L1_SIZE_GB` | `20` | MP server L1 cap in GiB (DRAM L1 in nvme mode, hipFile slab size in GDS mode). Lower it on small-VRAM nodes, or nothing ever evicts to L2 |
| `LMCACHE_MAX_GPU_WORKERS` | `4` | Parallel STORE/RETRIEVE worker threads. `1` serializes all clients onto one thread; raise under concurrent load, drop to `1` for a single client to save GPU memory |
| `LMCACHE_NVME_POOL` | `4096` | NIXL pool slots for NVMe adapter |
| `LMCACHE_NVME_SLOT_SIZE` | `268435456` | NIXL file size per NVMe pool slot, bytes (256 MiB) |
| `LMCACHE_NFS_POOL` | `1024` | NIXL pool slots for NFS adapter |
| `VLM_BLOCK_SIZE` | `64` | vLLM `--block-size`; set this to match the model and connector cache geometry |
| `VLM_LOAD_FORMAT` | `fastsafetensors` | vLLM `--load-format`. fastsafetensors uses GDS, which is CDNA-only — use `auto` on RDNA |
| `VLM_ATTENTION_BACKEND` | `TRITON_ATTN` | vLLM `--attention-backend` (TRITON_ATTN supports KV connectors) |
| `VLM_KV_CACHE_DTYPE` | `fp8` | vLLM `--kv-cache-dtype` (`auto` for non-fp8 arches) |
| `VLLM_EXTRA_ARGS` | — | Extra vLLM args appended verbatim (e.g. `--hf-overrides '{...}'`; single-quote embedded JSON) |
| `COMPOSE_PLUGIN_VERSION` | `v5.5.1` | docker compose v2 plugin version installed by `make ensure-compose` / `ensure_compose` when missing |
| `AIC_TINY_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Model served by `make tiny-test` (end-to-end serve check) |
| `HF_HOME` | `~/.cache/huggingface` (`$AIC_SHARED_NFS/huggingface` on SPUR) | Persistent Hugging Face cache used by normal, cliff, monitoring, and tiny-model paths |
| `TENSOR_PARALLEL_SIZE` | `1` | vLLM tensor parallel degree |
| `GPU` | `0` | Local fallback GPU when no scheduler visibility variable is set. |
| `AIC_ROCR_VISIBLE` | resolved GPU set | `ROCR_VISIBLE_DEVICES` for every container with `/dev/kfd`. **Absolute** host GPU IDs (e.g. `3` or `2,5`). On standard Slurm, preserves `ROCR_VISIBLE_DEVICES`, then `HIP_VISIBLE_DEVICES`, then `CUDA_VISIBLE_DEVICES`; on SPUR it comes from the controller allocation and an unresolvable allocation fails the job. |
| `AIC_HIP_VISIBLE` | relative to `AIC_ROCR_VISIBLE` | `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`. **Relative** indices `0..n-1` (e.g. `0` or `0,1`) — HIP filters the set ROCR already filtered. Set together with `AIC_ROCR_VISIBLE`. |
| `AIC_CLIFF_GPUS` | `1` | GPUs reserved by a SPUR `make cliff-submit` (`--gpus=N`). Raise only alongside a matching `TENSOR_PARALLEL_SIZE` |
| `AIC_TEST_GPUS` | `1` | GPUs reserved by SPUR `smoke-test` and `tiny-test` jobs (`--gpus=N`). Standard Slurm continues to use `AIC_TEST_GRES`. |
| `AIC_NVME_AUTO` | `1` (cliff) | Auto-detect a dedicated local NVMe for the LMCache tiers: reuse a mounted `aic-lmcache` volume, else format+mount a raw non-root spare, else use a non-root mounted NVMe, else node-local `/tmp`. `0` forces `/tmp`; needs passwordless `sudo` to format/mount |
| `AIC_NVME_MOUNT` | `/mnt/aic-lmcache` | Mountpoint used when auto-provisioning a spare NVMe (left mounted for reuse) |
| `AIC_MONITORING` | `1` | Auto-start the Prometheus sidecar in cliff sbatch runs (`0` to skip) |
| `AIC_METRICS_DIR` | `logs/<job-id>/prometheus` (cliff) | Prometheus TSDB dir — bind-mount an NFS path here |
| `AIC_EXPORTERS` | `safe` (cliff) / `0` (make) | Exporter fleet mode: `0` (none), `safe` (container-PID, SPUR default), `1` (full fleet, needs `--pid=host`). See [METRICS_TELEMETRY.md](METRICS_TELEMETRY.md) |

## Build

These affect `make build` / `make wheels` only; they are not read at run time.

| Variable | Default | Description |
| --- | --- | --- |
| `BUILD_JOBS` | all cores | Cap parallel compile jobs; lower it on low-RAM hosts |
| `AIC_CACHE_DIR` | — (empty on a workstation, shared buildcache on SPUR) | BuildKit layer-cache root. Empty disables the cache; layers are stored per arch under `<dir>/<arch-slug>/` |
| `AIC_CACHE_MODE` | `max` | BuildKit cache export mode |
| `AIC_BUILDX_BUILDER` | `aic-local` | buildx builder name; created with the `docker-container` driver if absent |
| `TLS_CERT` | — | Path to a corporate CA cert (e.g. ZScaler), passed as a BuildKit secret and never baked into the image |
| `WHEELS_DIR` | `wheels-out` | Output directory for `make wheels` |

### Framework pins

`docker/docker-bake.hcl` is the single source of truth for every version pin
(`ROCM_VERSION`, `PYTORCH_REF`, `PYTORCH_SERIES`, `TORCHVISION_REF`,
`VLLM_REF`, `AITER_REF`, `FLASH_ATTN_REF`, `LMCACHE_REF`, `NIXL_REF`,
`HSA_SNOOP_REF`, `LLM_EMU_REF`), their matching `*_GIT_URL` variables, the
KVBench pins and the exporter versions. The Dockerfile `ARG`s keep their own
defaults only as a fallback for a plain `docker build`.

The Makefile holds no copy of any of them: `docker/scripts/aic-bake-vars.sh`
runs one `bake --print` and hands make the resolved values, so `make list-vars`
can never report a pin the build would not use. Overriding one works the same
way it does for bake itself, and lands in the image tag — a build with a
patched pin cannot be confused with a stock one:

```bash
make build VLLM_REF=v0.29.1
make list-vars VLLM_REF=v0.29.1   # see the tag it would produce
```

If that resolve fails — no docker, no buildx, an unparseable HCL — every build
and compose target stops with an error instead of falling back to `:latest` and
running whatever image happened to carry that tag. `make check-bake` prints the
reason. `make help`, `make list-vars` and `make venv` still work without docker.

Current pin values are in the stack table in [the README](../README.md);
override one only against a validated combination.

## Emulation mode and profile capture

See [EMULATE.md](EMULATE.md) for the workflow these belong to.

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_EMULATOR_ENABLE_ORACLE` | — | `1` turns on emulation: platform plugin, `torch.cuda` shims, model-load stubs. Unset = ordinary serve |
| `VLLM_EMULATOR_EXECUTOR_HOOK` | — | `1` swaps `UniProcExecutor.execute_model()` for the profile-pack latency draw |
| `VLLM_EMULATOR_PROFILE_PACK` | `/opt/llm-emu/profiles/MI300X-Qwen3-8B.json` | Profile pack to replay (in-image path, or `/profiles/<pack>.json` with `EMU_PROFILE_PACK_HOST`) |
| `VLLM_EMULATOR_MODE` | `realtime` | `realtime` sleeps for the predicted latency; `accelerated` resolves immediately |
| `VLLM_EMULATOR_ORACLE_K` | `1` | Oracle neighbor count (`auto` for adaptive Shepard pooling) |
| `VLLM_EMULATOR_ORACLE_MIN_SAMPLES` | `30` | Sample floor adaptive-K pools up to |
| `VLLM_EMULATOR_ORACLE_IGNORE_KV` | — | `1` forces the 2-axis lookup, ignoring the pack's KV-depth tables (A/B a pack) |
| `VLLM_EMULATOR_MEMORY` | from pack | Override the emulated device memory, bytes. Pass only when set — an empty value is not the same as unset |
| `VLLM_EMULATOR_DEBUG` | — | `1` logs every oracle lookup |
| `VLLM_EMULATOR_TRACE_STEP_CYCLE` | — | `1` records one step-latency sample per step on **real** hardware (profile capture); does not enable emulation |
| `VLLM_EMULATOR_STEP_TRACE_OUTPUT` | `/tmp/emulator_step_trace.jsonl` | Where that trace is written |
| `EMU_PROFILE_PACK_HOST` | `/tmp` | Host dir bind-mounted at `/profiles` in the emulator container |
| `AIC_EMULATE_IMAGE` | `rocm-aic:7.14-emulate` | Image tag built by `make dist-build-emulate` |
| `AIC_EMULATE_ARCH` | `gfx942` | `ROCM_ARCH` for the emulation build (only selects torch's wheel extra) |
| `AIC_EMULATE_VLLM_DEVICE` | `empty` | `VLLM_TARGET_DEVICE` for that build: `empty` compiles no GPU kernels, `rocm` builds them |
| `AIC_EMULATE_MODEL` | `Qwen/Qwen3-8B` | Model served by `make emulate-test` |
| `AIC_EMULATE_PROFILE_PACK` | `/opt/llm-emu/profiles/MI300X-Qwen3-8B.json` | Pack used by `make emulate-test` |
| `AIC_EMULATE_PACK_HOST` | — | Host dir of packs to mount for `make emulate-test` / `emulate-validate` |
| `AIC_EMULATE_TEST_NODE` / `AIC_EMULATE_TEST_CONSTRAINT` | — / `CPUONLY` | Node selection for the CPU-only emulation jobs |
| `AIC_CAPTURE_MODEL` | `Qwen/Qwen3-8B` (`Qwen/Qwen2.5-3B-Instruct` for `capture-profile-local`) | Model served during the profile capture |
| `AIC_CAPTURE_SWEEP` | 9 points | `input_len,output_len,concurrency,num_prompts` list driving the capture |
| `AIC_CAPTURE_DIR` | `<image-dir>/profiles` | Where pack, trace, provenance and benchmark results land |
| `AIC_CAPTURE_HF_HOME` | `<image-dir>/capture-hf` | HF cache for the capture serve (real weights, so size it accordingly) |
| `AIC_CAPTURE_CONSTRAINT` / `AIC_CAPTURE_NODE` | `GFX942` / — | GPU node selection for the capture job |
| `AIC_CAPTURE_MAX_MODEL_LEN` / `AIC_CAPTURE_MAX_BATCHED_TOKENS` / `AIC_CAPTURE_GPU_UTIL` | `8192` / `4096` / `0.85` | Serve flags baked into the captured pack |
| `AIC_CAPTURE_EXTRA_ARGS` | `--no-enable-prefix-caching` | Extra serve flags for the capture; must match `AIC_VALIDATE_EXTRA_ARGS` |
| `AIC_VALIDATE_PACK` | — | Pack scored by `make emulate-validate` (required) |
| `AIC_VALIDATE_SWEEP` | 3 points | Benchmark points replayed for the real-vs-emulated diff |
| `AIC_VALIDATE_REAL_DIR` | `<pack dir>/bench` | Real-hardware benchmark results to diff against |
| `AIC_VALIDATE_EXTRA_ARGS` | `--no-enable-prefix-caching` | Extra serve flags for the replay; must match the capture |
| `AIC_VALIDATE_ORACLE_K` | `1` | `VLLM_EMULATOR_ORACLE_K` for the replay |

## Accuracy test (`make accuracy-test`)

The KV-integrity gate: scores gsm8k against a VRAM-only arm and a tiered arm in
one job and asserts that routing KV through DRAM/NVMe did not change the
answers. See [`tests/accuracy/README.md`](../tests/accuracy/README.md) for what
each assertion catches and how to add a model.

A scoring pass asks the full 1319-item gsm8k split by default. There is no way
to drop the baseline arm: that knob existed to make a cheap PR variant, and the
variant skipped the differential — the one assertion the gate is for.
`AIC_ACCURACY_LIMIT` caps the items per arm instead, which keeps the
differential and widens the absolute floor by 3× the binomial SE to compensate
(`make accuracy-test-very-fast` sets it to 100).

| Variable | Default | Description |
| --- | --- | --- |
| `AIC_ACCURACY_MODEL` | `$AIC_TINY_MODEL` | Model to score. Must match what the arms serve |
| `AIC_ACCURACY_DELTA` | `0.02` | How far the tiered arm may fall below the baseline arm before it counts as corruption |
| `AIC_ACCURACY_LIMIT` | — | Cap gsm8k items scored per arm. Unset = full split |
| `AIC_ACCURACY_CONCURRENT` | `4` | `lm_eval` request concurrency |
| `AIC_ACCURACY_BASELINE_URL` | — | Baseline arm base URL, e.g. `http://172.18.0.4:8000/v1`. Only needed when running pytest by hand; the driver supplies it |
| `AIC_ACCURACY_TIERED_URL` | — | Tiered arm base URL. Unset or unreachable endpoints skip cleanly rather than failing |
| `AIC_ACCURACY_BASELINE_SCORE` | — | Pre-measured baseline score. The arms share a container name, a port and the GPU, so the driver scores them sequentially and passes the first arm's number forward |
| `AIC_ACCURACY_REFERENCE_SCORE` | — | Pre-restart tiered score; enables the restart assertion |
| `AIC_ACCURACY_SCORE_OUT` | — | Write the measured tiered score here as JSON |
| `AIC_ACCURACY_TIME` | `02:00:00` | Slurm wall-time for the accuracy job |
| `AIC_ACCURACY_CPUS` | `8` | Slurm `--cpus-per-task` |
| `AIC_ACCURACY_MEM` | `32G` | Slurm `--mem` |
| `AIC_ACCURACY_READY_TIMEOUT` | `120` | Endpoint readiness attempts, 5s apart (so up to 10 min per arm) |
