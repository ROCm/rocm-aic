#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""triton: the Triton wheel, built from source and slimmed.

Ported from the build_triton stage of docker/base/Dockerfile.  Source pin
matches the vLLM-validated ref.  The build image carries the stage's system
packages (python3-venv, python3-build).
"""

import shutil
import sys
from pathlib import Path

from aic_build_utils import BuildContext, copy_outputs, log, repack_wheel, run, step

LLVM_BIN = Path("/opt/rocm/core/lib/llvm/bin")


def _repo(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "triton"


def checkout(ctx: BuildContext) -> None:
    with step("build_triton: clone triton"):
        run([
            "git", "clone", "--depth", "1", "--branch", ctx.arg("TRITON_REF"),
            ctx.arg("TRITON_GIT_URL"), _repo(ctx),
        ])


def _slim(tree: Path) -> None:
    lib = tree / "triton/_C"
    run([LLVM_BIN / "llvm-strip", "--strip-unneeded", lib / "libtriton.so", lib / "libproton.so"])
    for rel in (
        "triton/backends/nvidia/bin",
        "triton/backends/nvidia/lib",
        "triton/backends/nvidia/include",
        "triton/instrumentation/libGPUInstrumentationTestLib.so",
    ):
        path = tree / rel
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
    sections = run([LLVM_BIN / "llvm-readelf", "-S", lib / "libtriton.so"], capture=True)
    debug = [line for line in sections.splitlines() if ".debug_" in line]
    if debug:
        log("\n".join(debug))
        raise RuntimeError("ERROR: libtriton.so still carries debug sections")
    if not (tree / "triton/backends/nvidia/compiler.py").is_file():
        raise FileNotFoundError(tree / "triton/backends/nvidia/compiler.py")


def build(ctx: BuildContext) -> None:
    repo = _repo(ctx)
    dist = repo / "dist"
    # The stage's ARGs are in every RUN's environment.
    stage_env = {"ROCM_ARCH": ctx.arg("ROCM_ARCH")}

    # Triton's [build-system].requires pins cmake==4.0 and --no-isolation enforces it.
    with step("build_triton: install build requirements"):
        run([
            sys.executable, "-m", "pip", "install", "--break-system-packages",
            "cmake==4.0", "ninja", "pybind11>=2.13.1", "setuptools",
        ], env=stage_env)

    # TRITON_OFFLINE_BUILD=1 to avoid downloading large CUDA binaries
    # However, it depends on a specific version of llvm+mlir that is not available in Ubuntu 26.04
    with step("build_triton: build the wheel"):
        run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", f"--outdir={dist}"],
            env={
                **stage_env,
                "TRITON_APPEND_CMAKE_ARGS": "-DCMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH=FALSE",
                "MAX_JOBS": str(ctx.jobs),
            },
            cwd=repo,
        )

    # Slim the wheel itself (unpack, edit, repack so RECORD stays valid), so the
    # `wheels` target and every downstream install get the small one; kept apart
    # from the build above so a change here does not recompile Triton.
    #   - libtriton.so/libproton.so carry ~700 MB of DWARF and .symtab;
    #   - backends/nvidia/{bin,lib,include} (ptxas, nvdisasm, cupti, CUDA headers)
    #     and the instrumentation test library are never used on ROCm.  The nvidia
    #     backend's .py files stay: `import triton` imports triton.backends.nvidia.
    with step("build_triton: slim the wheel"):
        run([sys.executable, "-m", "pip", "install", "wheel"], env=stage_env)
        (wheel,) = dist.glob("triton-*.whl")
        repack_wheel(wheel, _slim)
        run(["ls", "-l", dist])

    copy_outputs(list(dist.glob("triton-*.whl")), ctx.output_dir)
