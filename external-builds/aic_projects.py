#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""The projects rocm-aic builds from source, and what each one consumes.

One entry per unit of build, reuse and fingerprint.  A project is built by
``external-builds/projects/<module>.py`` inside the container named by
``image``; projects that share a ``job`` build in the same container, in
registry order, exactly as the Dockerfile stage they were ported from did.

Every field below is an input to the project's fingerprint
(aic_fingerprint.py), so adding an arg or a context file here is what makes a
change to it rebuild the project.
"""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Project:
    name: str
    module: str  # external-builds/projects/<module>.py
    job: str  # CI job (= one fresh container) the project builds in
    image: str  # key into manifest["build_images"]
    args: tuple[str, ...]  # manifest args that reach the build
    context: tuple[str, ...] = ()  # repo-relative files/globs the build reads
    deps: tuple[str, ...] = ()  # projects whose outputs must be in --deps-dir
    outputs: tuple[str, ...] = ()  # fnmatch patterns, exactly one file each
    optional_outputs: tuple[str, ...] = ()  # at most one file each


# BUILD_JOBS is deliberately in no `args`: it changes how long a build takes,
# not what it produces.
_ALL = (
    Project(
        name="triton",
        module="triton",
        job="triton",
        image="rocm",
        args=("ROCM_VERSION", "ROCM_ARCH", "TRITON_GIT_URL", "TRITON_REF"),
        outputs=("triton-*.whl",),
    ),
    Project(
        name="torch",
        module="torch",
        job="torch",
        image="rocm",
        args=(
            "ROCM_VERSION",
            "ROCM_ARCH",
            "PYTORCH_GIT_URL",
            "PYTORCH_REF",
            "PYTORCH_SERIES",
            "TORCHVISION_GIT_URL",
            "TORCHVISION_REF",
        ),
        context=("patches/pytorch/*.patch",),
        outputs=("torch-*.whl", "torchvision-*.whl"),
    ),
    Project(
        name="ucx",
        module="ucx",
        job="nixl",
        image="rocm",
        args=("ROCM_VERSION", "UCX_GIT_URL", "UCX_REF", "AIC_UCX_FAST"),
        outputs=("aic-ucx.tar.gz",),
    ),
    Project(
        name="nixl",
        module="nixl",
        job="nixl",
        image="rocm",
        args=("ROCM_VERSION", "NIXL_GIT_URL", "NIXL_REF"),
        context=(
            "patches/nixl/*.patch",
            "docker/scripts/clone-nixl.sh",
            "docker/base/nixl_rocm_shim.py",
        ),
        deps=("ucx",),
        outputs=("nixl*rocm*.whl", "aic-nixl.tar.gz"),
    ),
    Project(
        name="amdhip64",
        module="amdhip64",
        job="amdhip64",
        image="rocm",
        args=("ROCM_VERSION", "CLR_GIT_URL", "CLR_REF"),
        context=("patches/hip-ipc-signal-slot-index-fix.patch",),
        outputs=("aic-amdhip64.tar.gz",),
    ),
    Project(
        name="vllm",
        module="vllm",
        job="vllm",
        image="rocm",
        args=(
            "ROCM_VERSION",
            "ROCM_ARCH",
            "PYTORCH_SERIES",
            "VLLM_GIT_URL",
            "VLLM_REF",
            "VLLM_TARGET_DEVICE",
            "AITER_GIT_URL",
            "AITER_REF",
            "AITER_PREBUILD_KERNELS",
            "FLASH_ATTN_GIT_URL",
            "FLASH_ATTN_REF",
            "LLM_EMU_GIT_URL",
            "LLM_EMU_REF",
        ),
        context=(
            "patches/vllm/*.patch",
            "patches/llm-emu/*.patch",
            "patches/aiter/*.py",
        ),
        deps=("triton", "torch", "nixl"),
        outputs=(
            "vllm-*.whl",
            "amd_aiter-*.whl",
            "llm_emu-*.whl",
            "aic-vllm-extras.tar.gz",
        ),
        optional_outputs=("flash_attn-*.whl",),  # gfx9 arch lists only
    ),
    Project(
        name="lmcache",
        module="lmcache",
        job="lmcache",
        image="rocm",
        args=("ROCM_VERSION", "ROCM_ARCH", "LMCACHE_GIT_URL", "LMCACHE_REF"),
        context=(
            "patches/lmcache/*.patch",
            "docker/scripts/apply-github-prs.sh",
            "docker/lmcache/rocm_event_ipc_patch.py",
        ),
        deps=("torch",),
        outputs=("lmcache-*.whl",),
    ),
    # CPU-only set: vLLM built with VLLM_TARGET_DEVICE=empty, plus llm-emu.
    # `emulate` is the published pip set; `emulate_image` is the same recipe on
    # the interpreter of docker/emulate-base.Dockerfile, for aic-vllm-emulate.
    Project(
        name="emulate",
        module="emulate",
        job="emulate",
        image="emulate",
        args=(
            "PYTORCH_SERIES",
            "VLLM_GIT_URL",
            "VLLM_REF",
            "LLM_EMU_GIT_URL",
            "LLM_EMU_REF",
        ),
        context=("patches/vllm/*.patch", "patches/llm-emu/*.patch"),
        outputs=("vllm-*.whl", "llm_emu-*.whl", "aic-vllm-extras.tar.gz"),
    ),
    Project(
        name="emulate_image",
        module="emulate",
        job="emulate_image",
        image="emulate_image",
        args=(
            "PYTORCH_SERIES",
            "VLLM_GIT_URL",
            "VLLM_REF",
            "LLM_EMU_GIT_URL",
            "LLM_EMU_REF",
        ),
        context=("patches/vllm/*.patch", "patches/llm-emu/*.patch"),
        outputs=("vllm-*.whl", "llm_emu-*.whl", "aic-vllm-extras.tar.gz"),
    ),
)

PROJECTS: dict[str, Project] = {p.name: p for p in _ALL}

# What `--variant` selects.  A variant is one artifact set.
VARIANTS: dict[str, tuple[str, ...]] = {
    "rocm": ("triton", "torch", "ucx", "nixl", "amdhip64", "vllm", "lmcache"),
    "emulate": ("emulate",),
    "emulate_image": ("emulate_image",),
}


# The bake variable (docker/docker-bake.hcl) that pins each build image.
BUILD_IMAGE_VARIABLES: dict[str, str] = {
    "rocm": "AIC_BUILD_IMAGE",
    "emulate": "AIC_EMULATE_WHEELS_IMAGE",
    "emulate_image": "AIC_EMULATE_PYTHON_IMAGE",
}


def output_files(project: Project, directory: Path) -> list[Path]:
    """The project's outputs in `directory`: exactly one file per pattern of
    `outputs`, at most one per pattern of `optional_outputs`.  Raises otherwise."""
    found: list[Path] = []
    for patterns, required in ((project.outputs, True), (project.optional_outputs, False)):
        for pattern in patterns:
            matches = sorted(p for p in directory.glob(pattern) if p.is_file())
            if len(matches) > 1 or (required and not matches):
                raise FileNotFoundError(
                    f"{project.name}: expected {'one' if required else 'at most one'} {pattern} "
                    f"in {directory}, found {[p.name for p in matches]}"
                )
            found.extend(matches)
    return found


def job_tier(job: str) -> int:
    """1 if nothing in the job needs another job's output, else 2."""
    members = [p for p in _ALL if p.job == job]
    names = {p.name for p in members}
    return 2 if any(set(p.deps) - names for p in members) else 1


def module_path(project: Project) -> PurePosixPath:
    return PurePosixPath("external-builds/projects") / f"{project.module}.py"
