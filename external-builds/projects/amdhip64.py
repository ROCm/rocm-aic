#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""amdhip64: libamdhip64.so patched to fix IPC event signal ring overflow.

Ported from the build_clr_patch stage of docker/base/Dockerfile.

ROCm/rocm-systems PRs #11511 and #11749 fix IPCEventEmulated::streamWait to
wrap read_index with % IPC_SIGNALS_PER_EVENT (ring size = 32).  Without this,
the 33rd cross-process use of the same IPC event handle reads past the end of
the signal array, causing hipErrorInvalidValue.  The PRs are open on 'develop'
and not yet in any released ROCm build, so we patch and rebuild here.

Output: aic-amdhip64.tar.gz holding libamdhip64.so, the one file the runtime
stage copies out of the build tree (/app/clr-build/hipamd/lib/libamdhip64.so,
dereferenced as `cp` does).  The build image carries the stage's system
packages (cmake, git, ninja-build, python3-dev, libgl-dev).
"""

import shutil
import sys
import tempfile
from pathlib import Path

from aic_build_utils import BuildContext, apply_patches, log, make_tarball, run, step

PATCH = "patches/hip-ipc-signal-slot-index-fix.patch"
LLVM_BIN = Path("/opt/rocm/core/lib/llvm/bin")


def _repo(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "rocm-systems"


def _build_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "clr-build"


def checkout(ctx: BuildContext) -> None:
    repo = _repo(ctx)
    with step("build_clr_patch: clone rocm-systems"):
        run([
            "git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1",
            "--branch", ctx.arg("CLR_REF"), ctx.arg("CLR_GIT_URL"), repo,
        ])
    with step("build_clr_patch: sparse checkout and patch"):
        run(["git", "sparse-checkout", "init", "--cone"], cwd=repo)
        run(["git", "sparse-checkout", "set", "projects/clr", "projects/hip", "projects/hrr"], cwd=repo)
        run(["git", "checkout", "HEAD"], cwd=repo)
        apply_patches(repo, [ctx.context_file(PATCH)], tool="patch-p1")


def build(ctx: BuildContext) -> None:
    repo = _repo(ctx)
    build_dir = _build_dir(ctx)

    # In the Dockerfile this runs in the same RUN as the clone.
    with step("build_clr_patch: install CppHeaderParser"):
        run([sys.executable, "-m", "pip", "install", "--break-system-packages", "CppHeaderParser"])

    with step("build_clr_patch: build amdhip64"):
        run([
            "cmake", "-G", "Ninja",
            "-S", repo / "projects/clr",
            "-B", build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_C_COMPILER={LLVM_BIN / 'clang'}",
            f"-DCMAKE_CXX_COMPILER={LLVM_BIN / 'clang++'}",
            f"-DHIP_COMMON_DIR={repo / 'projects/hip'}",
            "-DHIP_PLATFORM=amd",
            "-DROCM_PATH=/opt/rocm/core",
            "-DCMAKE_PREFIX_PATH=/opt/rocm/core",
            "-DCLR_BUILD_HIP=ON",
            "-DCLR_BUILD_OCL=OFF",
            "-DROCM_KPACK_ENABLED=ON",
            "-D__HIP_ENABLE_PCH=ON",
        ])
        run(["cmake", "--build", build_dir, "--target", "amdhip64", "--parallel", str(ctx.jobs)])
        built = sorted((build_dir / "hipamd/lib").glob("libamdhip64.so*"))
        if not built:
            raise FileNotFoundError(build_dir / "hipamd/lib/libamdhip64.so*")
        log("\n".join(str(p) for p in built))
        log("libamdhip64.so built OK")

    # The runtime stage reads exactly one file from the build tree:
    #   cp /clr-build/libamdhip64.so /opt/rocm/core-<mm>/lib/libamdhip64.so
    # cp follows the symlink chain, so ship the resolved file under that name.
    with step("build_clr_patch: package libamdhip64.so"):
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "libamdhip64.so"
            shutil.copy2(build_dir / "hipamd/lib/libamdhip64.so", staged)
            if staged.stat().st_size == 0:
                raise RuntimeError(f"{staged} is empty")
            make_tarball(ctx.output_dir / "aic-amdhip64.tar.gz", Path(tmp), ["libamdhip64.so"])
