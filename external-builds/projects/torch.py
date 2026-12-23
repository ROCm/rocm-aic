#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""PyTorch and torchvision, built from source.

Port of docker/base/Dockerfile stages `build_pytorch` (FROM base) and
`build_torchvision` (FROM build_pytorch).  torchvision builds in the same
container after torch, on top of the torch build exactly as the child stage
sits on its parent, so it compiles against the source-built torch.

Sources: <checkout-dir>/torch/pytorch and <checkout-dir>/torch/vision.
Outputs: torch-*.whl and torchvision-*.whl.
"""

import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from aic_build_utils import BuildContext, apply_patches, copy_outputs, log, repack_wheel, run, step

# Filter out unnecessary submodules, including submodules' submodules.
UNUSED_SUBMODULES = (
    "3rdparty/composable_kernel",
    "android/libs/fbjni",
    "external/cpuinfo",
    "external/cutlass",
    "external/googletest",
    "external/hipify_torch",
    "libkineto/third_party/googletest",
    "third_party/NVTX",
    "third_party/VulkanMemoryAllocator",
    "third_party/cudnn_frontend",
    "third_party/cutlass",
    "third_party/flash-attention",
    "third_party/gemmlowp/gemmlowp",
    "third_party/googletest",
    "third_party/ittapi",
    "third_party/kleidiai",
    "third_party/mimalloc",
)

CCACHE_MAXSIZE = "25G"
LLVM_STRIP = Path("/opt/rocm/core/lib/llvm/bin/llvm-strip")

# The stage's duplicate-distribution check, run in a fresh interpreter so it
# sees what pip just installed.
DUPLICATE_DIST_CHECK = (
    "import collections, importlib.metadata as m, re, sysconfig; "
    'n = collections.Counter(re.sub("[-_.]+", "-", d.metadata["Name"] or "").lower() '
    'for d in m.distributions(path=[sysconfig.get_path("purelib")])); '
    "dup = sorted(k for k, v in n.items() if v > 1); "
    'assert not dup, f"two versions installed side by side: {dup}"'
)


def _pytorch_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "pytorch"


def _vision_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "vision"


def _require(ctx: BuildContext, names: tuple[str, ...], hint: str) -> None:
    """The stages' `: "${X:?...}"` guards: each arg set and non-empty."""
    for name in names:
        if not ctx.arg(name):
            raise SystemExit(f"{name}: {hint}")


def _ccache_env(ctx: BuildContext) -> dict[str, str]:
    jobs = str(ctx.jobs)
    return {
        "CCACHE_DIR": str(ctx.ccache_dir),
        "CCACHE_MAXSIZE": CCACHE_MAXSIZE,
        "CMAKE_C_COMPILER_LAUNCHER": "ccache",
        "CMAKE_CXX_COMPILER_LAUNCHER": "ccache",
        "MAX_JOBS": jobs,
        "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
    }


def checkout(ctx: BuildContext) -> None:
    pytorch = _pytorch_dir(ctx)

    # After clone, remove the sections from .gitmodules, which is used during
    # CMake config time to make sure that they are initialised.  Git config
    # errors are ignored as some references are not in pytorch's .gitmodules.
    with step("build_pytorch: clone pytorch and its submodules"):
        run(["git", "clone", "--filter=blob:none", "--no-checkout", ctx.arg("PYTORCH_GIT_URL"), pytorch])
        # Cloned then checked out, so a SHA, branch or tag all work.
        run(["git", "-C", pytorch, "checkout", ctx.arg("PYTORCH_REF")])
        skip = [arg for m in UNUSED_SUBMODULES for arg in ("-c", f"submodule.{m}.update=none")]
        run(["git", "-C", pytorch, *skip, "submodule", "update", "--init", "--depth", "1", "--recursive"])
        # cwd: git discovers a repository even with -f, and fails when the
        # caller's cwd is a git worktree whose gitdir is not mounted.
        for m in UNUSED_SUBMODULES:
            try:
                run(["git", "config", "-f", pytorch / ".gitmodules", "--remove-section", f"submodule.{m}"], cwd=pytorch)
            except subprocess.CalledProcessError:  # `|| true`
                pass

    # Apply patches to pytorch and its submodules before the build.  Uses
    # `patch -p1` (not `git apply`) so patches to submodule files work without
    # git submodule boundary issues.
    with step("build_pytorch: apply patches/pytorch"):
        for p in ctx.context_glob("patches/pytorch/*.patch"):
            log(f"Applying pytorch patch: {p}")
            apply_patches(pytorch, [p], tool="patch-p1")

    # Shallow clone, so TORCHVISION_REF must be a branch or tag, not a SHA.
    with step("build_torchvision: clone vision"):
        run([
            "git", "clone", "--depth", "1", "--branch", ctx.arg("TORCHVISION_REF"),
            ctx.arg("TORCHVISION_GIT_URL"), _vision_dir(ctx),
        ])


def build(ctx: BuildContext) -> None:
    _build_pytorch(ctx)
    _build_torchvision(ctx)
    copy_outputs([_torch_wheel(ctx), _torchvision_wheel(ctx)], ctx.output_dir)


def _torch_wheel(ctx: BuildContext) -> Path:
    (wheel,) = (_pytorch_dir(ctx) / "dist").glob("torch-*.whl")
    return wheel


def _torchvision_wheel(ctx: BuildContext) -> Path:
    (wheel,) = (_vision_dir(ctx) / "dist").glob("torchvision-*.whl")
    return wheel


def _build_pytorch(ctx: BuildContext) -> None:
    pytorch = _pytorch_dir(ctx)
    dist = pytorch / "dist"
    rocm_version = ctx.arg("ROCM_VERSION")

    with step("build_pytorch: check the args"):
        _require(ctx, ("PYTORCH_GIT_URL", "PYTORCH_REF", "ROCM_VERSION"), "unset: build through docker/docker-bake.hcl")

    # torch 2.13 emits float->__bf16 libcalls absent from gcc-11; build with
    # gcc-13.  (The packages are in the build image.)
    with step("build_pytorch: make gcc-13 the default compiler"):
        run([
            "update-alternatives", "--install", "/usr/bin/gcc", "gcc", "/usr/bin/gcc-13", "130",
            "--slave", "/usr/bin/g++", "g++", "/usr/bin/g++-13",
        ])

    # PyTorch pins exact versions of pip, wheel and packaging.  Where the
    # image's copies are Debian-owned (no RECORD) pip cannot upgrade them in
    # place, so --ignore-installed puts pip-owned copies in /usr/local, which
    # shadows /usr/lib/python3/dist-packages.  The check stops the build if
    # that flag left two versions of one distribution in /usr/local.
    # `build[uv]` is the only thing that would bring uv in; plain `build` is
    # all `python3 -m build` needs.
    with step("build_pytorch: install the build requirements"):
        for name in ("requirements.txt", "requirements-build.txt"):
            path = pytorch / name
            path.write_text(re.sub(r"^build\[uv\]", "build", path.read_text(), flags=re.MULTILINE))
        run(
            [
                sys.executable, "-m", "pip", "install", "--ignore-installed",
                "-r", "requirements.txt", "-r", "requirements-build.txt", "auditwheel==6.4.2",
            ],
            cwd=pytorch,
        )
        run([sys.executable, "-c", DUPLICATE_DIST_CHECK], cwd=pytorch)

    # The wheel backend (scikit-build-core) rejects pyproject.toml unless every
    # project.license-files entry exists; the submodules skipped above take
    # theirs with them, so stand in a placeholder for each missing one.
    with step("build_pytorch: placeholder license files"):
        license_files = tomllib.loads((pytorch / "pyproject.toml").read_text())["project"]["license-files"]
        missing = [Path(p) for p in license_files if not (pytorch / p).exists()]
        for p in missing:
            (pytorch / p).parent.mkdir(parents=True, exist_ok=True)
            (pytorch / p).write_text("Submodule not checked out for this build.\n")
        print("placeholder license files:", *missing, sep="\n  ", flush=True)

    # ENV PYTORCH_ROCM_ARCH=${ROCM_ARCH}: in the environment of every later
    # command of the stage (and of build_torchvision).
    stage_env = {"PYTORCH_ROCM_ARCH": ctx.arg("ROCM_ARCH")}
    # The stage's `tr ',' ' '`.
    pytorch_rocm_arch = ctx.arg("ROCM_ARCH").replace(",", " ")

    # Parallelism is capped by --jobs (BUILD_JOBS): the heavier torch_cpu/ATen
    # translation units peak well above 1 GB each, so on a host with less RAM
    # than ~2 GB per core all cores exhaust memory.
    with step("build_pytorch: build the torch wheel"):
        run([sys.executable, "tools/amd_build/build_amd.py"], env=stage_env, cwd=pytorch)
        v = sys.version_info
        run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", f"--outdir={pytorch / 'dist_tmp'}"],
            env={
                **stage_env,
                **_ccache_env(ctx),
                "CMAKE_PREFIX_PATH": sys.prefix,
                "PYTORCH_ROCM_ARCH": pytorch_rocm_arch,
                "CMAKE_POLICY_VERSION_MINIMUM": "3.5",
                "USE_ITT": "0",
                "BUILD_TEST": "0",
                "PYTHON_SIX_SOURCE_DIR": f"/usr/local/lib/python{v.major}.{v.minor}/dist-packages/",
            },
            cwd=pytorch,
        )
        mm = ".".join(rocm_version.split(".")[:2])
        run(
            [sys.executable, ".ci/wheel/linux/repair_wheel.py", f"{pytorch / 'dist_tmp'}/", f"{dist}/"],
            env={
                **stage_env,
                "GPU_ARCH_TYPE": "rocm",
                "DESIRED_CUDA": f"rocm{rocm_version}",
                "GPU_ARCH_VERSION": rocm_version,
                "PYTORCH_ROCM_ARCH": pytorch_rocm_arch,
                "ROCM_HOME": f"/opt/rocm/core-{mm}",
            },
            cwd=pytorch,
        )
        # Delete the sources, keeping dist/ (the stage's `find ... -exec rm
        # -rf`); a failure only warns.
        failed = False
        for child in sorted(pytorch.iterdir()):
            if child.name == "dist":
                continue
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError as e:
                log(f"rm: {e}")
                failed = True
        if failed:
            log("WARNING: PyTorch source cleanup failed; see the error above")

    # Slim the wheel as for Triton: libtorch_{cpu,hip,python}.so ship
    # unstripped (.symtab only, no DWARF) and torch/bin/protoc* is a build tool.
    with step("build_pytorch: strip and repack the torch wheel"):
        run([sys.executable, "-m", "pip", "install", "wheel"], env=stage_env)

        def slim(tree: Path) -> None:
            libs = [tree / "torch" / "lib" / f"libtorch_{n}.so" for n in ("cpu", "hip", "python")]
            run([LLVM_STRIP, "--strip-unneeded", *libs])
            for protoc in (tree / "torch/bin").glob("protoc*"):
                protoc.unlink()

        repack_wheel(_torch_wheel(ctx), slim)
        run(["ls", "-l", dist])


def _build_torchvision(ctx: BuildContext) -> None:
    vision = _vision_dir(ctx)
    rocm_arch = ctx.arg("ROCM_ARCH")
    # Inherited from build_pytorch's ENV.
    stage_env = {"PYTORCH_ROCM_ARCH": rocm_arch}

    with step("build_torchvision: check the args"):
        _require(ctx, ("TORCHVISION_GIT_URL", "TORCHVISION_REF"), "unset: build through docker/docker-bake.hcl")
        _require(ctx, ("ROCM_ARCH",), "empty: torchvision compiles its HIP ops per arch, set ROCM_ARCH")

    # FORCE_CUDA=1 (as TheRock builds it): a build without a GPU would
    # otherwise skip the HIP ops and link each hipified twin beside its
    # original (pytorch/vision#9740).  The check fails the build unless the
    # wheel carries HIP device code for every arch in ROCM_ARCH.  (libnuma-dev
    # is in the build image.)
    with step("build_torchvision: build the torchvision wheel"):
        torch_dist = sorted((_pytorch_dir(ctx) / "dist").glob("*.whl"))
        run(["pip3", "install", "setuptools", "wheel", "packaging", *torch_dist], env=stage_env)
        run(
            [sys.executable, "setup.py", "bdist_wheel", f"--dist-dir={vision / 'dist'}"],
            env={
                **stage_env,
                **_ccache_env(ctx),
                "USE_ROCM": "1",
                "USE_CUDA": "0",
                "FORCE_CUDA": "1",
                "TORCHVISION_USE_NVJPEG": "0",
                "PYTORCH_ROCM_ARCH": rocm_arch,
            },
            cwd=vision,
        )
        so = zipfile.ZipFile(_torchvision_wheel(ctx)).read("torchvision/_C_stable.so")
        missing = [a for a in rocm_arch.split(";") if ("amdhsa--" + a).encode() not in so]
        if b"hipLaunchKernel" not in so or missing:
            raise RuntimeError(f"torchvision HIP ops missing for {missing}")
