#!/usr/bin/env bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Turn a ROCM_BASE_IMAGE container into the AIC build image: install the
# system packages the compile stages need and nothing else.  This script is the
# whole definition of the image; docker/build-image/Dockerfile only runs it, so
# a job can also run it in a plain ROCM_BASE_IMAGE container.
#
# The package list is the union of the `apt-get install` lines of the compile
# stages (docker/base/Dockerfile base, build_triton, build_pytorch,
# build_torchvision, build_nixl, build_clr_patch; docker/vllm/Dockerfile
# build_vllm; docker/lmcache/Dockerfile build_lmcache_wheel).
#
# Needs ROCM_VERSION and ROCM_BASE_IMAGE in the environment; runs as root.
set -Eeuo pipefail

: "${ROCM_VERSION:?unset: build through docker/docker-bake.hcl}"
: "${ROCM_BASE_IMAGE:?unset: build through docker/docker-bake.hcl}"

packages=(
  autoconf
  automake
  bpftrace
  build-essential
  ca-certificates
  ccache
  cmake
  curl
  g++-13
  gcc-13
  git
  ibverbs-providers
  libaio-dev
  libboost-dev
  libdrm-dev
  libfmt-dev
  libgl-dev
  libibverbs-dev
  libltdl-dev
  liblzma-dev
  libmount-dev
  libmsgpack-dev
  libnuma-dev
  libnuma1
  librdmacm-dev
  libsqlite3-dev
  libtool
  liburing-dev
  ninja-build
  nvme-cli
  patchelf
  pkg-config
  python3-build
  python3-dev
  python3-pip
  python3-venv
  rdma-core
)

apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${packages[@]}"
update-ca-certificates

# Ubuntu 26.04 packages its own ROCm 7.1 (pulled in by libucx0/libopenmpi40)
# with the same sonames as ROCm 10.x; it breaks hipIpcGetMemHandle.  Same
# guard as docker/base/Dockerfile's `base` stage.
DEBIAN_FRONTEND=noninteractive apt-get remove -y --purge \
  libhsa-runtime64-1 libhsakmt1 libamdhip64-7 libamd-comgr3 2>/dev/null || true

rm -rf /var/lib/apt/lists/*

git config --global advice.detachedHead false
# Job containers check out the workspace as a different uid than root.
git config --global --add safe.directory '*'
rm -f /usr/lib/python3.*/EXTERNALLY-MANAGED

# Read by external-builds/build_prod_wheels.py, which refuses a manifest whose
# ROCM_VERSION differs from the image's.
printf '{"ROCM_VERSION": "%s", "ROCM_BASE_IMAGE": "%s"}\n' \
  "${ROCM_VERSION}" "${ROCM_BASE_IMAGE}" >/etc/aic-build-image.json
