# ROCm AMD Infinity Context

[![MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/ROCm/rocm-aic/blob/main/LICENSE.md)
[![Platform](https://img.shields.io/badge/Platform-Linux-lightgrey.svg)](README.md)
[![ROCm](https://img.shields.io/badge/ROCm-10.2-green.svg)](https://rocm.docs.amd.com/en/docs-10.2.0/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-blue.svg)](https://github.com/ROCm/pytorch/tree/28af14b6966ded1995d135b28849afbcf10c293f)
[![AITER](https://img.shields.io/badge/AITER-v0.1.34-blue.svg)](https://github.com/ROCm/aiter/tree/v0.1.34)
[![vLLM](https://img.shields.io/badge/vLLM-v0.36.0-blue.svg)](https://github.com/vllm-project/vllm/tree/v0.36.0)
[![LMCache](https://img.shields.io/badge/LMCache-v0.6.0-blue.svg)](https://github.com/LMCache/LMCache/tree/v0.6.0)
[![NIXL](https://img.shields.io/badge/NIXL-v1.6.0-blue.svg)](https://github.com/ai-dynamo/nixl/tree/v1.6.0)
[![HSA-Snoop](https://img.shields.io/badge/HSA--Snoop-v1.10.1-blue.svg)](https://github.com/sbates130272/hsa-snoop/tree/v1.10.1)
[![Rocjitsu](https://img.shields.io/badge/Rocjitsu-98f6a72-blue.svg)](https://github.com/ROCm/rocm-systems/commit/98f6a72dcc49a5f809593deacbe5c9df89cde3b3)
[![Qemu-Vfu](https://img.shields.io/badge/Qemu--Vfu-f91f120-blue.svg)](https://github.com/sbates130272/qemu/commit/f91f12068854848cdb248f2a4636ddfe41f3283b)
[![Rocjitsu Guest](https://img.shields.io/badge/Rocjitsu_Guest-resolute%2Fc079195-blue.svg)](https://github.com/sbates130272/qemu-minimal/commit/c0791954aec508bfd3f26d11d6960f279d4b175a)
[![Spelling](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-spell-check.yml?label=Spelling)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-spell-check.yml)
[![Lint](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-lint-check.yml?label=Lint)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-lint-check.yml)
[![Export Tarball](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-export-tarball.yml?label=Export+Tarball)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-export-tarball.yml)
[![Nightly Dist Build](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-self-hosted-nightly-dist-build.yml?label=Nightly+Dist+Build)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-self-hosted-nightly-dist-build.yml)
[![Nightly Smoke + Tiny Test](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-self-hosted-nightly-smoke-test.yml?label=Nightly+Smoke+%2B+Tiny+Test)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-self-hosted-nightly-smoke-test.yml)
[![Nightly Accuracy Test](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-self-hosted-accuracy-test.yml?label=Nightly+Accuracy+Test)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-self-hosted-accuracy-test.yml)
[![Nightly Cliff](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-self-hosted-nightly-cliff-test.yml?label=Nightly+Cliff)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-self-hosted-nightly-cliff-test.yml)
[![Nightly Wheels](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-nightly-wheels-publication.yml?label=Nightly+Wheels)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-nightly-wheels-publication.yml)
[![Check PRs + Patches](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-check-prs-and-patches.yml?label=Check+PRs+%2B+Patches)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-check-prs-and-patches.yml)
[![vLLM Emul Test](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-emulate-test.yml?label=vLLM+Emul+Test)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-emulate-test.yml)
[![vLLM Emul Perf](https://img.shields.io/github/actions/workflow/status/ROCm/rocm-aic/rocm-aic-vllm-emul-performance.yml?label=vLLM+Emul+Perf)](https://github.com/ROCm/rocm-aic/actions/workflows/rocm-aic-vllm-emul-performance.yml)
[![Metrics Reference](https://img.shields.io/badge/Prometheus-Metrics_Reference-E05D00?logo=prometheus&logoColor=white)](https://rocm.github.io/rocm-aic/prometheus/)
[![Cliff Perf Dashboard](https://img.shields.io/badge/Cliff-Perf_Dashboard-2980b9?logo=github&logoColor=white)](https://rocm.github.io/rocm-aic/cliff/)
[![vLLM Emul Dashboard](https://img.shields.io/badge/vLLM_Emul-Perf_Dashboard-7c3aed?logo=github&logoColor=white)](https://rocm.github.io/rocm-aic/vllm-emul-performance/)

> [!CAUTION]
> This release is an *early-access* software technology preview. Running
> production workloads is *not* recommended.

ROCm(tm) AMD Infinity Context (AIC) is a disaggregated KV-cache inference stack
for large language models on AMD GPUs. It combines an LLM serving framework
(vLLM) with a KV-cache block manager (LMCache) to offload KV tensors across a
tiered memory hierarchy: GPU VRAM, CPU DRAM, local NVMe and RDMA-based
filesystems.

It focuses on enabling a low-latency, shared level of KV cache that can be
accessed by O(1000) GPUs, so long contexts can be served at scale without
recomputation.

This repository builds these components into one stack and tests them together
under workloads that reflect real-world use.

## Stack Overview

| Component | Source | Ref |
| --- | --- | --- |
| Base OS | `rocm/dev-ubuntu-26.04:10.2.0-full` | Ubuntu 26.04, ROCm 10.2, Python 3.14 |
| PyTorch | `ROCm/pytorch` (source build) | `2.16 (28af14b)` |
| Triton | `ROCm/triton` (source build) | `release/internal/3.8.x` (branch head; vLLM v0.36.0 pins 669b31ac on it) |
| vLLM | `github.com/vllm-project/vllm` (source build) | `v0.36.0` + 2 AMD patches |
| AITER | `ROCm/aiter` (source build) | `v0.1.34` |
| FlashAttention | `Dao-AILab/flash-attention` (source build) | `4a948e9c` |
| LMCache | `LMCache/LMCache` (upstream) | `v0.6.0` + 6 AMD patches |
| NIXL | `ai-dynamo/nixl` (upstream) | `v1.6.0` + `01-nixl-rocm-ais-backend.patch` |
| HSA Snoop | `sbates130272/hsa-snoop` (source build) | `v1.10.1` |

`aic-vllm` installs the LMCache wheel without the wheel's requirements, and
LMCache's client requirement set in their place. The vLLM process loads only
the LMCache client, and the wheel's requirements are the server's, which pull
in the CUDA 13 runtime (through v0.5.9 they also capped OpenTelemetry below
what vLLM declares). The
image build checks that the client modules vLLM loads import and that the
packages the two share still satisfy vLLM; `pip check` in the image reports
the server requirements left unmet.

The vLLM `--kv-transfer-config` should carry `"lmcache.mp.use_vmm_api"`
explicitly (the `Makefile` JSON does, from `LMCACHE_USE_VMM_API`, default
`false`). Since v0.35.0 vLLM no longer refuses fd-exported KV memory on ROCm, so
`true` selects that path where v0.34.0 failed at startup.

## Pip Nightly Wheels

See [docs/PIP_WHEELS.md](docs/PIP_WHEELS.md) for installation instructions and
compatibility notes. Wheels for CDNA GPUs are rebuilt nightly whenever `main` has
changed and published to the
[nightly release](https://github.com/ROCm/rocm-aic/releases/tag/nightly).

## Prerequisites

- A ROCm host. Set `ROCM_ARCH` to your GPU architecture (`gfx950` for MI350X,
  MI355X and MI350P), or a `;`-separated list for a multi-arch image.
- Docker with BuildKit and the `docker compose` v2 plugin (2.24 or later);
  `make ensure-compose` installs the plugin if it is missing.
- A Hugging Face token with access to the model you want to serve.
- Writable directories for the NVMe and NFS cache tiers (`NVME_DATA`,
  `NFS_DATA`).
- Python 3.10+ for the plotting tools.

## Quick Start

```bash
make build ROCM_ARCH=gfx950
make up HF_TOKEN=hf_... NVME_DATA=/mnt/nvme VLLM_MODEL=Qwen/Qwen2.5-7B-Instruct
```

[docs/QUICK_START.md](docs/QUICK_START.md) covers the full flow: build, serve,
benchmark and plot. For Slurm clusters see [docs/SLURM_SPUR.md](docs/SLURM_SPUR.md).
To serve from several nodes behind an [llm-d](https://llm-d.ai) router, see
[docs/MULTI_NODE.md](docs/MULTI_NODE.md).

## Metrics & Observability

See [docs/METRICS_TELEMETRY.md](docs/METRICS_TELEMETRY.md) for the full
Prometheus scrape config, exporter details, NIXL telemetry, hsa-snoop, and
NFS caveats.

## Environment Variables

[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) is the reference for the variables:
each default, the file that owns it, and what it does. The tables there are
generated from code (`make env-docs`); `make list-vars` prints the values a
`make` run would use on this host.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for test
commands and conventions, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for
how the containers fit together.

## License

[MIT](LICENSE.md)
