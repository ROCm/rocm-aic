# Quick Start

All commands run from the repo root with `make <target>`. `make help` lists
every target; `make list-vars` prints the current value of every knob, with
command-line overrides applied:

```bash
make list-vars ROCM_ARCH=gfx1201
```

## 1. Build the images

```bash
make build ROCM_ARCH=gfx942
```

`ROCM_ARCH` is auto-detected from `rocm_agent_enumerator` when it is omitted.
Pass a `;`-separated list (`gfx942;gfx950`) for a multi-arch build.

One `make build` produces the whole local stack in a single pass:

| Image | Contents |
| --- | --- |
| `aic-base:<tag>` | ROCm base + PyTorch, torchvision, NIXL |
| `aic-vllm:<tag>` | vLLM, AITER, FlashAttention (CDNA), LMCache client |
| `aic-lmcache:<tag>` | LMCache server |
| `aic-hsa-snoop:<tag>` | HSA tracing sidecar |
| `aic-nvme-exporter:local`, `aic-rdma-exporter:local` | Prometheus fabric exporters |

`aic-vllm`, `aic-lmcache` and `aic-hsa-snoop` are also tagged `:latest`.

The image tag encodes `AIC_VERSION`, the ROCm version, the framework pins and
`ROCM_ARCH`. `make list-vars` prints the tag `make build` will produce.

> **Low on RAM?** Cap compile parallelism:
>
> ```bash
> make build BUILD_JOBS=8
> ```
>
> **Rebuilding often?** Set `AIC_CACHE_DIR` to persist BuildKit layers across
> `docker system prune`, so the expensive PyTorch stage is not recompiled.
> Layers are cached per arch under `<dir>/<arch-slug>/`:
>
> ```bash
> make build AIC_CACHE_DIR=~/.cache/rocm-aic-buildx
> ```
>
> **Behind a TLS-inspecting proxy?** Pass the CA as a BuildKit secret — it is
> never baked into the image:
>
> ```bash
> make build TLS_CERT=/etc/ssl/certs/zscaler-ca.crt
> ```

Only need the pip wheels, not the images? See [PIP_WHEELS.md](PIP_WHEELS.md)
and `make wheels`.

## 2. Start the stack (standard mode: DRAM L1 + NVMe L2a + NFS L2b)

```bash
make up \
    HF_TOKEN=hf_... \
    NVME_DATA=/mnt/lmcache-nvme \
    NFS_DATA=/mnt/lmcache-nfs \
    VLLM_MODEL=openai/gpt-oss-120b
```

`HF_TOKEN_FILE=~/.cache/huggingface/token` works instead of `HF_TOKEN`.

`make up` runs in the foreground and brings up the monitoring profile alongside
lmcache + vllm:

- vLLM OpenAI API — `http://localhost:8000`
- LMCache HTTP API — `http://localhost:8080`
- Prometheus — `http://localhost:9090`
- Grafana — `http://localhost:3000`

Variants: `make up-batch` (background), `make up-dev` (`--enforce-eager`, skips
CUDA graph capture — ~60 s faster startup, ~10 % slower inference). Stop with
`make down`; follow logs with `make logs` / `make logs-vllm` / `make logs-lmcache`.

## 3. Start in GDS L1 mode (hipFile NVMe slab as L1, no L2)

```bash
make up-gds-l1 \
    HF_TOKEN=hf_... \
    GDS_SLAB_DATA=/mnt/lmcache-nvme \
    VLLM_MODEL=openai/gpt-oss-120b
```

## 4. Verify the cache hierarchy

Confirms L1 fills, evicts to L2, and that both tiers serve hits after a
`POST /reset_prefix_cache`:

```bash
make vllm-reset-test \
    VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
    NVME_DATA=/mnt/nvme/aic-nvme \
    AIC_L2_BACKEND=nixl_posix \
    LMCACHE_L1_SIZE_GB=2 \
    HF_TOKEN_FILE=~/.cache/huggingface/token
```

Size `LMCACHE_L1_SIZE_GB` to the node: at the 20 GiB default a small model never
fills L1, so nothing evicts to L2 and the L2 half of the test never exercises.
`AIC_L2_BACKEND=nixl_posix` is required off CDNA — the default AIS_MT adapter is
hipFile P2PDMA.

## 5. Install host-side benchmark dependencies

```bash
make venv
source .venv/bin/activate
```

## 6. Run the cliff benchmark

Run the baseline arm first, then the AIC arm against separate endpoints:

```bash
# Arm A: baseline (vram_only) — must be run against a plain vLLM endpoint
make cliff \
    BENCH_ARM=vram_only \
    BENCH_ENDPOINT=http://localhost:8001 \
    BENCH_MODEL=openai/gpt-oss-120b

# Arm B: AIC (kvd_v2) — run against the vllm-lmcache stack on port 8000
make cliff \
    BENCH_ARM=kvd_v2 \
    BENCH_ENDPOINT=http://localhost:8000 \
    BENCH_MODEL=openai/gpt-oss-120b

# Arm C: KVBench — build/start the compose KVBench container, then bench it
# over the internal docker network (the cliff harness automatically skips
# vLLM-only prefix-cache metrics for this arm)
make cliff-kvbench-local \
    KVBENCH_MODEL=llama-3.1-8b \
    BENCH_CONCUR=1,2
```

CSVs land in `logs/manual/results/`.

## 7. Generate cliff charts

```bash
make plot
# → logs/manual/plots/cliff-throughput.png
# → logs/manual/plots/cliff-latency-p50.png
# → logs/manual/plots/cliff-latency-p95.png
```

## Next steps

- [ENVIRONMENT.md](ENVIRONMENT.md) — full environment variable reference
- [METRICS_TELEMETRY.md](METRICS_TELEMETRY.md) — Prometheus, exporters, hsa-snoop
- [SLURM_SPUR.md](SLURM_SPUR.md) — cluster builds and sweeps
- [EMULATE.md](EMULATE.md) — CPU-only emulation image
