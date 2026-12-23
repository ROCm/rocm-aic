#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""LMCache: the wheel with its HIP extension, patched.

Port of docker/lmcache/Dockerfile stage `build_lmcache_wheel` (FROM
${ROCM_BASE_IMAGE}): compile the LMCache HIP extension with the full ROCm
toolchain, against the torch wheel of the torch project.

Sources: <checkout-dir>/lmcache/LMCache.  Output: lmcache-*.whl.

Every source edit of the stage (the listed pull requests, patches/lmcache,
the ROCm event-IPC edit and the torch pin in pyproject.toml) is applied by
checkout(); build() only compiles.
"""

import re
import shutil
import sys
import tempfile
from pathlib import Path

from aic_build_utils import BuildContext, apply_patches, copy_outputs, log, run, step

PIP = [sys.executable, "-m", "pip"]
ROCM_TARGET_LST = Path("/etc/rocm_target.lst")
STAGE_ARGS = ("ROCM_ARCH", "LMCACHE_GIT_URL", "LMCACHE_REF")


def _repo(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "LMCache"


def _stage_env(ctx: BuildContext) -> dict[str, str]:
    """The stage's ARGs are in every RUN's environment; BUILD_JOBS is --jobs."""
    return {"BUILD_JOBS": str(ctx.jobs), **{n: ctx.arg(n) for n in STAGE_ARGS}}


def checkout(ctx: BuildContext) -> None:
    repo = _repo(ctx)
    ref = ctx.arg("LMCACHE_REF")
    with step("build_lmcache_wheel: clone LMCache"):
        run(["git", "clone", "--depth", "1", "--branch", ref, ctx.arg("LMCACHE_GIT_URL"), repo])

    # The stage passes /app/patches/lmcache.pull-requests, a path nothing
    # copies or binds into it (only patches/lmcache/ is), so the script finds
    # no manifest and exits 0 without touching the clone.  The port passes the
    # same path under the checkout dir, which likewise does not exist.
    with step("build_lmcache_wheel: cherry-pick the listed pull requests"):
        manifest = ctx.checkout_dir / "patches" / "lmcache.pull-requests"
        if manifest.exists():
            raise RuntimeError(f"{manifest} exists; the stage never has a manifest at this path")
        run(["bash", ctx.context_file("docker/scripts/apply-github-prs.sh"), repo, manifest, ref], cwd=repo)

    with step("build_lmcache_wheel: apply patches/lmcache"):
        patches = ctx.context_glob("patches/lmcache/*.patch")
        if not patches:
            raise RuntimeError("ERROR: no patches found in patches/lmcache/")
        apply_patches(repo, patches, tool="git-apply")

    # Apply the ROCm event-IPC edit to the LMCache source before the wheel is
    # built: event IPC is replaced by a producer-side sync (hipIpcOpenEventHandle
    # is broken on gfx1201 -- see tests/ipc/).  docker/vllm/Dockerfile runs the
    # same script on the PyPI LMCache client of its `emulate` stage.  The script
    # exits non-zero if an anchor is missing.
    with step("build_lmcache_wheel: apply the ROCm event-IPC edit"):
        run(
            [sys.executable, ctx.context_file("docker/lmcache/rocm_event_ipc_patch.py")],
            env={"AIC_LMCACHE_SRC": str(repo)},
            cwd=Path("/"),
        )

    # LMCache pins an exact torch in [build-system].requires; relax it so the
    # constraint to the torch project's wheel can be satisfied.  (In the stage
    # this edit opens the wheel-build RUN.)
    with step("build_lmcache_wheel: relax LMCache's torch build pin"):
        pyproject = repo / "pyproject.toml"
        # sed -E 's/"torch==[0-9.]+"/"torch"/': the first match of each line.
        text = "\n".join(
            re.sub(r'"torch==[0-9.]+"', '"torch"', line, count=1)
            for line in pyproject.read_text(encoding="utf-8").split("\n")
        )
        pyproject.write_text(text, encoding="utf-8")
        if '"torch",' not in text:
            raise RuntimeError(f'{pyproject}: no "torch", after the edit')


def build(ctx: BuildContext) -> None:
    repo = _repo(ctx)
    rocm_arch = ctx.arg("ROCM_ARCH")
    jobs = str(ctx.jobs)
    env = _stage_env(ctx)
    wheels = ctx.checkout_dir / "wheels"  # the stage's /wheels

    with step("build_lmcache_wheel: check the pins are set"):
        for name in ("LMCACHE_GIT_URL", "LMCACHE_REF"):
            if not ctx.arg(name):
                raise SystemExit(f"{name} unset: write the manifest from docker/docker-bake.hcl")

    # git, ca-certificates, libnuma1, python3-dev and python3-pip (the stage's
    # system packages) and the removal of EXTERNALLY-MANAGED come with the
    # build image.

    # The build image's Debian python3-build (1.4.0, for Triton) satisfies a
    # plain `pip3 install build` but has no --dependency-constraints-txt, and
    # pip cannot upgrade it in place (no RECORD); --ignore-installed puts PyPI's
    # current build beside it, which is what the stage gets on a bare image.
    with step("build_lmcache_wheel: install build"):
        run(PIP + ["install", "--break-system-packages", "--ignore-installed", "build"], env=env)

    # Build the LMCache wheel with full ROCm headers available, its build
    # requirements constrained to the torch project's wheel.
    with step("build_lmcache_wheel: build the wheel"):
        if wheels.exists():
            shutil.rmtree(wheels)
        wheels.mkdir(parents=True)
        ROCM_TARGET_LST.write_text(rocm_arch.split(";", 1)[0] + "\n", encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            constraints = Path(tmp) / "build-constraints.txt"
            constraints.write_text(f"torch @ file://{ctx.dep('torch-*.whl')}\n", encoding="utf-8")
            log(f"build constraints: {constraints.read_text(encoding='utf-8').strip()}")
            run(
                [
                    sys.executable, "-m", "build", "--wheel",
                    f"--dependency-constraints-txt={constraints}",
                    "--outdir", wheels,
                ],
                env={
                    **env,
                    "PYTORCH_ROCM_ARCH": rocm_arch,
                    "TORCH_DONT_CHECK_COMPILER_ABI": "1",
                    "CXX": "hipcc",
                    "BUILD_WITH_HIP": "1",
                    "ROCM_TARGET_LST": str(ROCM_TARGET_LST),
                    "MAX_JOBS": jobs,
                    "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
                },
                cwd=repo,
            )

    copy_outputs(sorted(wheels.glob("lmcache-*.whl")), ctx.output_dir)
