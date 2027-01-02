# Quick Start

Build the images, start the stack, run the KV-cache cliff benchmark and plot
the result. Run every command from the repository root, on a host that meets
the [prerequisites](../README.md#prerequisites). `make help` lists all targets,
and [ENVIRONMENT.md](ENVIRONMENT.md) documents every variable.

## 1. Build the images

```bash
make build ROCM_ARCH=gfx950
```

This builds `aic-base` (PyTorch and shared dependencies), then `aic-vllm` and
`aic-lmcache`, which inherit from it. Set `ROCM_ARCH` to your GPU architecture;
the build compiles kernels for exactly the architectures you list.

## 2. Start the stack

```bash
make up \
    HF_TOKEN=hf_... \
    NVME_DATA=/mnt/lmcache-nvme \
    NFS_DATA=/mnt/lmcache-nfs \
    VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

This starts LMCache, vLLM and the monitoring stack, with DRAM as the first cache
tier and NVMe and NFS as the second. `make up-batch` runs it in the background;
`make logs` follows the logs, `make endpoints` prints the Grafana URL, and
`make down` stops everything.

`AIC_STACK` names the stack: the compose project, its private Docker bridge and
the prefix of every container name (`<stack>-lmcache`, ...). `make` generates it
the first time it runs in a checkout, `aic-` and eight hex digits kept in
`.aic-stack`, so stacks started from different checkouts or by different users
on one host never meet; inside a Slurm job it is `aic-<job id>`. `make
list-vars` prints it, and `make logs`, `make shell-vllm` and `make down` find
the stack without being told. To choose the name yourself, pass it to every
command, e.g. `make up AIC_STACK=aic-mine` and later `make down
AIC_STACK=aic-mine`; `make up` refuses a name another checkout's stack is
already using.

vLLM sends its requests to the LMCache server over gRPC, LMCache's only
request transport since v0.6.0.

The default NVMe tier is ordinary file I/O through NIXL's POSIX plugin: one
file per KV chunk under `NVME_DATA`, kept when the stack stops and found again
when it restarts (`AIC_L2_BACKEND=nixl_posix_dynamic`).
`LMCACHE_NIXL_DYNAMIC_MAX_GB` (100) caps the directory. What earlier runs left
counts against the cap: a restart keeps it when it is at most half of the cap
and deletes it otherwise, and the server may write the rest. So size the cap
at twice the cache a restart should keep. Give each stack that runs at the
same time its own `NVME_DATA`; a second server on a directory in use deletes
nothing and gets only what is left of the cap.

`AIC_L2_BACKEND=nixl` asks NIXL for
[AMD Infinity Storage (AIS)](https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-10.1-blog/README.html)
instead, peer-to-peer DMA between NVMe and the GPU through the
[hipFile](https://rocm.docs.amd.com/projects/hipFile/en/latest/) library. With
ROCm 10.2 that tier does not start: hipFile takes GPU memory only, and LMCache
hands NIXL the host-memory buffer of its first tier, so LMCache exits at
startup with `no available backends for mem type 'DRAM_SEG'`.

With an AIS NVMe slab as the first tier there is no host-memory tier in
between, and that does start:

```bash
make up-gds-l1 HF_TOKEN=hf_... GDS_SLAB_DATA=/mnt/lmcache-nvme VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

## 3. Run the cliff benchmark

The cliff benchmark compares a plain vLLM against vLLM with AIC as the number of
concurrent long-context requests grows. Each arm needs its own stack, so stop
one with `make down` before starting the next. The benchmark runs in the
`aic-client` container and finds the running vLLM by itself.

```bash
export HF_TOKEN=hf_... VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct

# AIC: the tiered stack from step 2
make up-batch NVME_DATA=/mnt/lmcache-nvme NFS_DATA=/mnt/lmcache-nfs
make cliff BENCH_ARM=kvd_v2
make down

# Baseline: vLLM with no LMCache
make up-vllm-only
make cliff BENCH_ARM=vram_only
make down

# KVBench: starts its own server
make cliff-kvbench-local KVBENCH_MODEL=llama-3.1-8b
make kvbench-down
```

Results land in `logs/manual/results/`, one CSV per run. `BENCH_CONCUR` sets the
concurrency levels to sweep. The same `aic-client` container runs the other
benchmarks: `make bench-list` lists them, and
[`benchmarks/README.md`](../benchmarks/README.md) describes them.

To chat with the served model, `make chat` starts `llm chat` in the same
container against the running vLLM; `CHAT_ARGS` goes to `llm chat`.
`make debate DEBATE_TOPIC="<motion>"` has two or more personas argue it
(`DEBATE_ARGS="-n 4 -r 6"`, or `-p "Name=prompt"` per speaker).

## 4. Plot the results

```bash
make venv    # once: creates .venv with the plotting dependencies
make plot
```

Charts are written to `logs/manual/plots/` (`cliff-throughput.png`,
`cliff-latency-p50.png`, `cliff-latency-p95.png`).

## Next steps

- [MULTI_NODE.md](MULTI_NODE.md): serve from several AIC nodes behind an llm-d
  router.
- [SLURM_SPUR.md](SLURM_SPUR.md): full sweeps on a Slurm cluster.
- [METRICS_TELEMETRY.md](METRICS_TELEMETRY.md): Prometheus metrics and dashboards.
- [EMULATE.md](EMULATE.md): run without a GPU using the CPU emulator.
