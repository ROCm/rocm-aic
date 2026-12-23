#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""UCX, NIXL's transport: the UCX half of docker/base/Dockerfile `build_nixl`.

Installs into /opt/rocnixl-ucx (the path the runtime image and NIXL's
-Ducx_path expect) and ships that tree as aic-ucx.tar.gz.  The nixl project
builds after it in the same job and unpacks the tarball first, so it also
works in a container that holds only the tarball.
"""

import subprocess
from pathlib import Path

from aic_build_utils import BuildContext, log, make_tarball, run, step, strip_tree

PREFIX = Path("/opt/rocnixl-ucx")
LLVM_BIN = Path("/opt/rocm/core/lib/llvm/bin")


def _src(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "ucx-src"


def checkout(ctx: BuildContext) -> None:
    with step("build_nixl: clone UCX"):
        run([
            "git", "clone", "--depth", "1", "--branch", ctx.arg("UCX_REF"),
            ctx.arg("UCX_GIT_URL"), _src(ctx),
        ])


def build(ctx: BuildContext) -> None:
    # UCX (NIXL's transport) in its own layer: a NIXL ref or patch change must
    # not rebuild it.
    with step("build_nixl: build and install UCX"):
        src = _src(ctx)
        run(["./autogen.sh"], cwd=src)
        build_dir = src / "build"
        build_dir.mkdir()
        flags = [
            f"--prefix={PREFIX}",
            "--enable-shared",
            "--disable-static",
            "--disable-doxygen-doc",
            "--enable-devel-headers",
            "--with-rocm=/opt/rocm",
            "--with-verbs",
            "--with-dm",
            "--enable-mt",
        ]
        # AIC_UCX_FAST=1 trades UCX features for compile time (dist-build-fast).
        if (ctx.arg("AIC_UCX_FAST") or "0") == "1":
            flags += [
                "--disable-logging",
                "--disable-debug",
                "--disable-assertions",
                "--disable-params-check",
                "--without-knem",
                "--without-xpmem",
                "--without-ugni",
                "--without-java",
            ]
        else:
            flags += ["--enable-optimizations"]
        run(["../configure", *flags], cwd=build_dir)
        run(["make", f"-j{ctx.jobs}"], cwd=build_dir)
        run(["make", "install"], cwd=build_dir)
        # UCX is built with -g.  Stripped here, before NIXL links and bundles
        # it.  Non-ELF executables (scripts) make llvm-strip fail, hence the
        # ignored status; the check below is what catches a strip that did
        # nothing.
        strip_tree(PREFIX, LLVM_BIN / "llvm-strip")
        # As `if llvm-readelf -S libucp.so | grep -F .debug_`: a readelf
        # failure does not fail the step.
        sections = subprocess.run(
            [str(LLVM_BIN / "llvm-readelf"), "-S", str(PREFIX / "lib/libucp.so")],
            stdout=subprocess.PIPE, text=True, check=False,
        ).stdout
        debug = [line for line in sections.splitlines() if ".debug_" in line]
        if debug:
            print("\n".join(debug), flush=True)
            raise RuntimeError("libucp.so still carries debug sections")
        run(["ldconfig"])
        run([PREFIX / "bin/ucx_info", "-v"])

    with step("ucx: package /opt/rocnixl-ucx"):
        out = ctx.output_dir / "aic-ucx.tar.gz"
        make_tarball(out, Path("/"), [str(PREFIX.relative_to("/"))])
        log(f"ucx: wrote {out}")
