# check=skip=InvalidDefaultArgInFrom
# The FROM image is a build arg with no default here (docker/docker-bake.hcl
# owns it), so it is blank at lint time.
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# The container every ROCm project of external-builds/ compiles in:
# ROCM_BASE_IMAGE plus the system packages the builds need.  It carries no
# sources and no pins other than ROCm's.  install_build_deps.sh is the whole
# definition; this file only runs it.
#
# Published by .github/workflows/rocm-aic-publish-build-image.yml; consumers
# use the digest docker/docker-bake.hcl pins (AIC_BUILD_IMAGE).  Build locally:
#   docker buildx bake -f docker/docker-bake.hcl build-image --load
ARG ROCM_BASE_IMAGE

# hadolint ignore=DL3006
FROM ${ROCM_BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG ROCM_VERSION
ARG ROCM_BASE_IMAGE

# Corporate CA (optional), as in docker/base/Dockerfile: bake passes TLS_CERT
# as the tls_cert secret to reach HTTPS through a corporate proxy.
RUN --mount=type=secret,id=tls_cert,required=false \
    if [ -s /run/secrets/tls_cert ]; then \
        cp /run/secrets/tls_cert /usr/local/share/ca-certificates/corp-ca.crt; \
    fi

COPY docker/build-image/install_build_deps.sh /tmp/install_build_deps.sh
RUN ROCM_VERSION="${ROCM_VERSION:?unset: build through docker/docker-bake.hcl}" \
    ROCM_BASE_IMAGE="${ROCM_BASE_IMAGE:?unset: build through docker/docker-bake.hcl}" \
    bash /tmp/install_build_deps.sh && \
    rm -f /tmp/install_build_deps.sh

ENV PIP_ROOT_USER_ACTION=ignore \
    PIP_BREAK_SYSTEM_PACKAGES=1
