#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""vLLM for ROCm with its attention backends (AITER, FlashAttention) and llm-emu.

Port of docker/vllm/Dockerfile stage `build_vllm` (FROM ${ROCM_BASE_IMAGE}):
compile AITER, FlashAttention and vLLM against the full ROCm image (hipcc and
the HIP CMake files), with the torch, torchvision, Triton and NIXL wheels of
the dependencies installed first, as the stage installs `base-wheels`, so the
built wheels link against the same torch.

Sources: <checkout-dir>/vllm/{aiter,flash-attention,vllm,llm-emu}.
Outputs:
  vllm-*.whl, amd_aiter-*.whl, llm_emu-*.whl
  flash_attn-*.whl          only when ROCM_ARCH names a gfx9 arch
  aic-vllm-extras.tar.gz    opt/llm-emu/ and etc/rocm-aic-attention-backends.env,
                            what the `vllm` stage copies from build_vllm beside
                            the wheels

Every source edit of the stage (the AITER AOT scripts, the FlashAttention
C++20 switch, the vLLM setup.py/rocm.txt edits and patches, the llm-emu
patches and pin) is applied by checkout(); build() only compiles.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from aic_build_utils import (
    BuildContext,
    apply_patches,
    copy_outputs,
    log,
    make_tarball,
    repack_wheel,
    run,
    step,
)
from aic_projects import PROJECTS

PIP = [sys.executable, "-m", "pip"]
CCACHE_MAXSIZE = "25G"

# Written by the stage outside /app; the extras tarball ships them.
ATTENTION_BACKENDS_ENV = Path("/etc/rocm-aic-attention-backends.env")
LLM_EMU_PROFILES = Path("/opt/llm-emu/profiles")
# ENV of the stage, set before the llm-emu RUNs.
EMULATOR_ENV = {
    "AIC_EMULATOR_EXAMPLE_PACK": "/opt/llm-emu/profiles/A40-Q8-Qwen3-8B.json",
    "AIC_EMULATOR_DEFAULT_PACK": "/opt/llm-emu/profiles/MI300X-Qwen3-8B.json",
}

AITER_SPEC = (
    "import importlib.util; spec = importlib.util.find_spec(\"aiter\"); "
    "assert spec and spec.submodule_search_locations; "
)
AITER_INSTALLED_CHECK = AITER_SPEC + 'print("AITER installed:", next(iter(spec.submodule_search_locations)))'
AITER_PACKAGE_LINE = AITER_SPEC + 'print("AITER_PACKAGE=" + next(iter(spec.submodule_search_locations)))'
AITER_CORE_SO = (
    "import importlib.util as u, os; "
    'print(os.path.join(next(iter(u.find_spec("aiter").submodule_search_locations)), "jit", "module_aiter_core.so"))'
)

LLM_EMU_IMPORT_CHECK = (
    "import vllm_emulator.hooks.executor_hook, vllm_emulator.oracle, "
    "vllm_emulator.profile.loader, vllm_emulator.profiler.trace_profiler; "
    "print('vllm_emulator subpackages import OK')"
)
LLM_EMU_FAKE_OUTPUT_CHECK = (
    "import importlib.util as u, types; "
    "from vllm_emulator.hooks.executor_hook import ExecutorEmulatorHook as H; "
    "assert u.find_spec('vllm.v1.worker.gpu.model_runner') or "
    "u.find_spec('vllm.v1.worker.gpu_model_runner'), 'vLLM model-runner module moved'; "
    "h = H.__new__(H); h._filler_token_id = 0; "
    "o = h._create_fake_output(types.SimpleNamespace(num_scheduled_tokens={'r': 1}, scheduled_new_reqs=[])); "
    "assert o.req_ids == ['r'] and o.sampled_token_ids == [[0]], o; "
    "print('vllm_emulator fake ModelRunnerOutput OK')"
)


def _aiter_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "aiter"


def _flash_attn_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "flash-attention"


def _vllm_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "vllm"


def _llm_emu_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "llm-emu"


def _empty_device(ctx: BuildContext) -> bool:
    return ctx.arg("VLLM_TARGET_DEVICE") == "empty"


def _aiter_prebuild(ctx: BuildContext) -> str:
    """AITER_PREBUILD_KERNELS, forced to 0 for a multi-arch ROCM_ARCH (the
    stage's `case "${ROCM_ARCH}" in *\\;*)`)."""
    prebuild = ctx.arg("AITER_PREBUILD_KERNELS")
    if ";" in ctx.arg("ROCM_ARCH"):
        if prebuild != "0":
            log(f"AITER AOT prebuild off: ROCM_ARCH='{ctx.arg('ROCM_ARCH')}' is multi-arch")
        return "0"
    return prebuild


def _gfx9_archs(rocm_arch: str) -> str:
    """The stage's _gfx9_archs: the ';'-separated (then whitespace-split) tokens
    that start with gfx9, re-joined with ';'."""
    return ";".join(a for a in rocm_arch.replace(";", "\n").split() if a.startswith("gfx9"))


def _apply(repo: Path, patches: list[Path], name: str, ref: str) -> None:
    try:
        apply_patches(repo, patches, tool="git-apply")
    except RuntimeError as e:
        raise RuntimeError(f"{e}; the {name} pin ({ref}) likely drifted; rebase this patch against it") from e


def _stage_env(ctx: BuildContext, *names: str) -> dict[str, str]:
    """The stage's ARGs are in every RUN's environment; BUILD_JOBS is --jobs."""
    return {"BUILD_JOBS": str(ctx.jobs), **{n: ctx.arg(n) for n in names}}


STAGE_ARGS = (
    "ROCM_ARCH",
    "VLLM_GIT_URL",
    "VLLM_REF",
    "VLLM_TARGET_DEVICE",
    "AITER_GIT_URL",
    "AITER_REF",
    "FLASH_ATTN_GIT_URL",
    "FLASH_ATTN_REF",
    "AITER_PREBUILD_KERNELS",
)


def checkout(ctx: BuildContext) -> None:
    # ----- 3. ROCm attention backends (AITER + FlashAttention) -----
    # AITER versions itself from its git tag (setuptools_scm), and --revision
    # fetches no tags, so it is cloned with --branch: AITER_REF must be a tag or
    # branch, as VLLM_REF already must.  Skipped when VLLM_TARGET_DEVICE=empty
    # (CPU-only emulate build: no hipcc).
    if not _empty_device(ctx):
        with step("build_vllm: clone AITER"):
            run([
                "git", "clone", "--depth", "1", "--branch", ctx.arg("AITER_REF"), ctx.arg("AITER_GIT_URL"),
                "--recurse-submodules", _aiter_dir(ctx),
            ])

        # On the AOT path (AITER_PREBUILD_KERNELS != 0): patches/aiter/02 adds
        # the escape hatch on the FlyDSL AOT failure assertion, 03 the
        # AITER_PREBUILD_THREADS knob.  Both exit non-zero if their anchor is
        # missing.
        if _aiter_prebuild(ctx) != "0":
            with step("build_vllm: patch AITER for the AOT prebuild"):
                for script in ("02-flydsl-aot-tolerate-failures.py", "03-aiter-prebuild-threads.py"):
                    run([sys.executable, ctx.context_file(f"patches/aiter/{script}"), _aiter_dir(ctx)])

    # FlashAttention: CDNA-only (gfx9xx -- MI100/MI200/MI300/MI355X).  Built
    # whenever ROCM_ARCH names at least one gfx9 arch.  torch 2.13+ headers need
    # C++20; this pin predates the upstream switch
    # (Dao-AILab/flash-attention#2899), which is the same flag change.
    if not _empty_device(ctx) and _gfx9_archs(ctx.arg("ROCM_ARCH")):
        fa = _flash_attn_dir(ctx)
        with step("build_vllm: clone FlashAttention"):
            run(["git", "clone", "--filter=blob:none", "--no-checkout", ctx.arg("FLASH_ATTN_GIT_URL"), fa])
            run(["git", "checkout", ctx.arg("FLASH_ATTN_REF")], cwd=fa)
            run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=fa)
        with step("build_vllm: switch FlashAttention to C++20"):
            setup = fa / "setup.py"
            text = setup.read_text(encoding="utf-8").replace("-std=c++17", "-std=c++20")
            setup.write_text(text, encoding="utf-8")
            if "-std=c++20" not in text:
                raise RuntimeError(f"{setup}: no -std=c++20 after the edit")

    # ----- 3b. vLLM (built from source at pinned tag) -----
    vllm = _vllm_dir(ctx)
    with step("build_vllm: clone vLLM"):
        run(["git", "clone", "--depth", "1", "--branch", ctx.arg("VLLM_REF"), ctx.arg("VLLM_GIT_URL"), vllm])

    # Patch setup.py so _is_hip() short-circuits on VLLM_TARGET_DEVICE=rocm at
    # build time, without probing torch.version.hip before it is installed.
    # amd-quark (quantization tooling) has no release for Python 3.14; drop the pin.
    with step("build_vllm: edit vLLM's setup.py and requirements/rocm.txt"):
        setup = vllm / "setup.py"
        text = setup.read_text(encoding="utf-8").replace(
            "def _is_hip() -> bool:",
            'def _is_hip() -> bool:\n    if VLLM_TARGET_DEVICE == "rocm":\n        return True',
        )
        setup.write_text(text, encoding="utf-8")
        lines = text.split("\n")
        if not any(
            line == "def _is_hip() -> bool:" and '    if VLLM_TARGET_DEVICE == "rocm":' in lines[i + 1 : i + 3]
            for i, line in enumerate(lines)
        ):
            raise RuntimeError(f"{setup}: the _is_hip() edit did not apply")
        rocm_txt = vllm / "requirements/rocm.txt"
        kept = [line for line in rocm_txt.read_text(encoding="utf-8").split("\n")
                if not line.startswith("amd-quark==")]
        rocm_txt.write_text("\n".join(kept), encoding="utf-8")
        if any(line.startswith("amd-quark") for line in kept):
            raise RuntimeError(f"{rocm_txt}: still requires amd-quark")

    # Apply every patch under patches/vllm/ in lexical order.
    with step("build_vllm: apply patches/vllm"):
        _apply(vllm, ctx.context_glob("patches/vllm/*.patch"), "vLLM", ctx.arg("VLLM_REF"))

    # ----- 3b. vllm_emulator (llm-emu profile-driven emulation plugin) -----
    llm_emu = _llm_emu_dir(ctx)
    with step("build_vllm: clone llm-emu and apply patches/llm-emu"):
        for name in ("LLM_EMU_GIT_URL", "LLM_EMU_REF"):
            if not ctx.arg(name):
                raise SystemExit(f"{name} unset: write the manifest from docker/docker-bake.hcl")
        run(["git", "clone", "--filter=blob:none", "--no-checkout", ctx.arg("LLM_EMU_GIT_URL"), llm_emu])
        run(["git", "-C", llm_emu, "checkout", ctx.arg("LLM_EMU_REF")])
        _apply(llm_emu, ctx.context_glob("patches/llm-emu/*.patch"), "llm-emu", ctx.arg("LLM_EMU_REF"))

    # llm-emu was originally built for vllm 0.18
    # However, our patches make it compatible with aic's vllm version
    # Edit pyproject.toml to remove that version restriction
    with step("build_vllm: drop llm-emu's vllm pin"):
        pyproject = llm_emu / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        pyproject.write_text(re.sub(r"vllm==[0-9\\.]+", "vllm", text), encoding="utf-8")


def _dep_wheels(ctx: BuildContext) -> list[Path]:
    """Every wheel the dependencies produce: what `base-wheels` holds."""
    return [
        ctx.dep(pattern)
        for dep in ctx.project.deps
        for pattern in PROJECTS[dep].outputs
        if pattern.endswith(".whl")
    ]


def _python_lines(code: str, env: dict[str, str], cwd: Path) -> str:
    return run([sys.executable, "-c", code], env=env, cwd=cwd, capture=True)


def build(ctx: BuildContext) -> None:
    rocm_arch = ctx.arg("ROCM_ARCH")
    jobs = str(ctx.jobs)
    env = _stage_env(ctx, *STAGE_ARGS)
    wheels = ctx.checkout_dir / "wheels"  # the stage's /wheels

    with step("build_vllm: check the pins are set"):
        for name in (
            "VLLM_GIT_URL", "VLLM_REF", "VLLM_TARGET_DEVICE", "AITER_GIT_URL", "AITER_REF",
            "FLASH_ATTN_GIT_URL", "FLASH_ATTN_REF", "AITER_PREBUILD_KERNELS",
        ):
            if not ctx.arg(name):
                raise SystemExit(f"{name} unset: write the manifest from docker/docker-bake.hcl")

    # git, ca-certificates, cmake, ninja-build, python3-dev and python3-pip
    # (the stage's system packages) and the removal of EXTERNALLY-MANAGED come
    # with the build image.

    # Bring torch + Python packages from the dependencies so wheels link against
    # the same torch.  The Debian-installed packaging has no RECORD, so pip
    # cannot upgrade it in place when the wheels need a newer one; install a
    # pip-owned copy first.
    with step("build_vllm: install the dependency wheels"):
        run(PIP + ["install", "--break-system-packages", "--ignore-installed", "packaging"], env=env)
        run(PIP + ["install", "--break-system-packages", *_dep_wheels(ctx)], env=env)

    with step("build_vllm: check ROCM_ARCH"):
        if not _empty_device(ctx) and not rocm_arch:
            raise SystemExit("ERROR: ROCM_ARCH is not set")

    if wheels.exists():
        shutil.rmtree(wheels)
    wheels.mkdir(parents=True)

    # ----- 3. ROCm attention backends (AITER + FlashAttention) -----
    # On the AOT path (AITER_PREBUILD_KERNELS != 0) two FlyDSL knobs are
    # exported.  GPU_ARCHS is what AITER (since v0.1.29) filters the AOT job
    # list by; AITER_FLYDSL_AOT_TOLERATE_FAILURES=1 covers the residual
    # failures that survive the arch filter (on gfx942, the `wint4` MoE
    # kernels).  The AOT worker count has no knob of its own: setup.py adopts
    # MAX_JOBS as AITER_MAX_JOBS, and AITER further caps it at 80% of the CPUs
    # and by free memory.
    #
    # AITER_USE_SYSTEM_TRITON=1: without it AITER's setup.py uninstalls the
    # source-built Triton and pip-installs triton==3.8.0 from pypi.amd.com (and
    # swallows a failed install, leaving no Triton at all).  It only takes
    # effect when a triton dist is installed, hence the check before it.
    with step("build_vllm: build and install AITER"):
        if _empty_device(ctx):
            log("Skipping AITER build (VLLM_TARGET_DEVICE=empty)")
        else:
            aiter = _aiter_dir(ctx)
            run(PIP + ["install", "--no-cache-dir", "-r", "requirements.txt"], env=env, cwd=aiter)
            prebuild = _aiter_prebuild(ctx)
            log(f"AITER PREBUILD_KERNELS={prebuild} (0 = JIT at runtime)")
            aot: dict[str, str] = {}
            if prebuild != "0":
                # The two patches/aiter scripts ran at checkout.
                threads = int(os.environ.get("AITER_PREBUILD_THREADS") or ctx.jobs // 8)
                threads = min(max(threads, 1), 32)
                aot = {
                    "GPU_ARCHS": rocm_arch,
                    "AITER_FLYDSL_AOT_TOLERATE_FAILURES": "1",
                    "AITER_PREBUILD_THREADS": str(threads),
                }
                log(f"AITER CK prebuild: {threads} concurrent modules, ninja up to -j{jobs} each")
            aenv = {**env, **aot}
            run([sys.executable, "-c",
                 'import importlib.metadata as m; print("Triton kept for AITER build:", m.version("triton"))'],
                env=aenv, cwd=aiter)
            run(
                [sys.executable, "setup.py", "bdist_wheel", f"--dist-dir={wheels}"],
                env={
                    **aenv,
                    "AITER_USE_SYSTEM_TRITON": "1",
                    "PYTORCH_ROCM_ARCH": rocm_arch,
                    "PREBUILD_KERNELS": prebuild,
                    "TORCH_DONT_CHECK_COMPILER_ABI": "1",
                    "MAX_JOBS": jobs,
                    "CCACHE_DIR": str(ctx.ccache_dir),
                    "CCACHE_MAXSIZE": CCACHE_MAXSIZE,
                },
                cwd=aiter,
            )
            run(PIP + ["install", "--no-cache-dir", "--no-deps", *sorted(wheels.glob("amd_aiter-*.whl"))],
                env=aenv, cwd=aiter)
            run([sys.executable, "-c", AITER_INSTALLED_CHECK], env=aenv, cwd=aiter)
            import_env = {
                **aenv,
                "GPU_ARCHS": rocm_arch,
                "PYTORCH_ROCM_ARCH": rocm_arch,
                "TORCH_DONT_CHECK_COMPILER_ABI": "1",
            }
            try:
                run([sys.executable, "-c", "import aiter"], env=import_env, cwd=Path("/"))
            except subprocess.CalledProcessError:  # `|| :`
                pass
            core_so = Path(_python_lines(AITER_CORE_SO, aenv, Path("/")).strip())
            if not core_so.is_file():
                raise FileNotFoundError(core_so)

    # FlashAttention, compiled for only the gfx9 archs of ROCM_ARCH: in a mixed
    # list the other archs fall back to Triton attention.  Skipped when
    # VLLM_TARGET_DEVICE=empty (CPU-only emulate build).
    with step("build_vllm: build FlashAttention and record the attention backends"):
        ATTENTION_BACKENDS_ENV.touch()
        fa_arch = _gfx9_archs(rocm_arch)
        if _empty_device(ctx):
            log("Skipping FlashAttention (VLLM_TARGET_DEVICE=empty)")
        elif fa_arch:
            fa = _flash_attn_dir(ctx)
            # The clone and the c++17 -> c++20 edit ran at checkout.
            run(
                [sys.executable, "setup.py", "bdist_wheel", f"--dist-dir={wheels}"],
                env={
                    **env,
                    "GPU_ARCHS": fa_arch,
                    "PYTORCH_ROCM_ARCH": fa_arch,
                    "HIPFLAGS": "-Wno-deprecated-attributes",
                    "CXXFLAGS": "-Wno-deprecated-attributes",
                    "MAX_JOBS": jobs,
                    "CCACHE_DIR": str(ctx.ccache_dir),
                    "CCACHE_MAXSIZE": CCACHE_MAXSIZE,
                },
                cwd=fa,
            )
            run(PIP + ["install", "--no-cache-dir", "--no-deps", *sorted(wheels.glob("flash_attn-*.whl"))],
                env=env, cwd=fa)
            run([sys.executable, "-c", 'import flash_attn; print("FlashAttention installed:", flash_attn.__file__)'],
                env=env, cwd=fa)
            # Run in the FlashAttention tree, as the stage's WORKDIR is: its
            # `import flash_attn` resolves to the source tree's package there,
            # so FLASH_ATTN_PACKAGE names the checkout, not site-packages.
            ATTENTION_BACKENDS_ENV.write_text(
                f"AITER_REF={ctx.arg('AITER_REF')}\n"
                f"FLASH_ATTN_REF={ctx.arg('FLASH_ATTN_REF')}\n"
                + _python_lines(AITER_PACKAGE_LINE, env, fa)
                + _python_lines('import flash_attn; print("FLASH_ATTN_PACKAGE=" + flash_attn.__file__)', env, fa),
                encoding="utf-8",
            )
        else:
            log(f"Skipping FlashAttention: {rocm_arch} contains no gfx9 arch; using Triton attention")
            # `2>/dev/null || true`: no AITER_PACKAGE line when aiter does not import.
            package = subprocess.run(
                [sys.executable, "-c", AITER_PACKAGE_LINE], env={**os.environ, **env}, cwd=Path("/"),
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
            ).stdout
            ATTENTION_BACKENDS_ENV.write_text(
                f"AITER_REF={ctx.arg('AITER_REF')}\nFLASH_ATTN_REF=\n" + package, encoding="utf-8"
            )

    # ----- 3b. vLLM (built from source at pinned tag) -----
    # --no-build-isolation means nothing installs vLLM's [build-system].requires.
    # rocm.txt lists setuptools-rust/-scm itself; common.txt does not, so the
    # `empty` path adds build/rust.txt for them.
    # The constraint keeps pip from swapping the ROCm torch for a PyPI build.
    #
    # vLLM's extensions build as RelWithDebInfo; their .debug_* sections are
    # stripped from the wheel before anything installs it.  The tools are
    # looked up before the compile so a missing one costs seconds, not the
    # whole build.
    env = _stage_env(ctx, *STAGE_ARGS, "PYTORCH_SERIES")
    vllm = _vllm_dir(ctx)
    with step("build_vllm: build, strip and install the vLLM wheel"):
        series = ctx.arg("PYTORCH_SERIES")
        if not series:
            raise SystemExit("PYTORCH_SERIES unset: write the manifest from docker/docker-bake.hcl")
        strip = shutil.which("llvm-strip") or shutil.which("strip")
        if not strip:
            raise FileNotFoundError("neither llvm-strip nor strip is on PATH")
        run([sys.executable, "-m", "wheel", "version"], env=env, cwd=vllm)
        with tempfile.TemporaryDirectory() as tmp:
            constraints = Path(tmp) / "torch-constraints.txt"
            constraints.write_text(f"torch~={series}.0\n", encoding="utf-8")
            if _empty_device(ctx):
                requirements = ["-r", "requirements/common.txt", "-r", "requirements/build/rust.txt"]
            else:
                requirements = ["-r", "requirements/rocm.txt"]
            run(PIP + ["install", *requirements, "--constraint", constraints], env=env, cwd=vllm)
        device = ctx.arg("VLLM_TARGET_DEVICE")
        run(
            PIP + ["wheel", "--no-build-isolation", "--no-deps", "--no-cache-dir", "-w", wheels, "."],
            env={
                **env,
                "VLLM_TARGET_DEVICE": device,
                "PYTORCH_ROCM_ARCH": rocm_arch,
                "TORCH_DONT_CHECK_COMPILER_ABI": "1",
                "MAX_JOBS": jobs,
                "CMAKE_BUILD_PARALLEL_LEVEL": jobs,
                "CCACHE_DIR": str(ctx.ccache_dir),
                "CCACHE_MAXSIZE": CCACHE_MAXSIZE,
                "VLLM_VERSION_OVERRIDE": f"{ctx.arg('VLLM_REF').removeprefix('v')}+{device}",
            },
            cwd=vllm,
        )

        def strip_debug(tree: Path) -> None:
            # find TREE -type f -name '*.so' -exec STRIP --strip-debug {} +
            libs = [
                Path(d) / f
                for d, _dirs, files in os.walk(tree)
                for f in files
                if f.endswith(".so") and not (Path(d) / f).is_symlink()
            ]
            if libs:
                run([strip, "--strip-debug", *libs])

        (vllm_wheel,) = wheels.glob("vllm-*.whl")
        repack_wheel(vllm_wheel, strip_debug)
        run(PIP + ["install", "--no-cache-dir", *sorted(wheels.glob("vllm-*.whl"))], env=env, cwd=vllm)
        run([sys.executable, "-c", 'import importlib.metadata as m; print("vLLM installed:", m.version("vllm"))'],
            env=env, cwd=vllm)

    # ----- 3b. vllm_emulator (llm-emu profile-driven emulation plugin) -----
    env = {**_stage_env(ctx, *STAGE_ARGS, "PYTORCH_SERIES", "LLM_EMU_GIT_URL", "LLM_EMU_REF"), **EMULATOR_ENV}
    with step("build_vllm: install build"):
        run(PIP + ["install", "build"], env=env)

    # The second check builds the hook's fake ModelRunnerOutput against the
    # installed vLLM (on the emulator platform, so it needs no GPU): at v0.34.0
    # the imports alone passed while the first scheduled step raised TypeError.
    llm_emu = _llm_emu_dir(ctx)
    with step("build_vllm: build llm-emu, check it against vLLM, install its profiles"):
        # pyproject.toml's vllm pin was dropped at checkout.
        run([sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", wheels], env=env, cwd=llm_emu)
        run(PIP + ["install", "--no-cache-dir", "--no-deps", *sorted(wheels.glob("llm_emu-*.whl"))],
            env=env, cwd=llm_emu)
        run([sys.executable, "-c", LLM_EMU_IMPORT_CHECK], env=env, cwd=llm_emu)
        run([sys.executable, "-c", LLM_EMU_FAKE_OUTPUT_CHECK],
            env={**env, "VLLM_EMULATOR_ENABLE_ORACLE": "1"}, cwd=llm_emu)
        LLM_EMU_PROFILES.mkdir(parents=True, exist_ok=True)
        packs = sorted((llm_emu / "example_profiling_data").glob("*.json"))
        if not packs:
            raise FileNotFoundError(llm_emu / "example_profiling_data/*.json")
        for pack in packs:
            shutil.copy(pack, LLM_EMU_PROFILES / pack.name)
        if not os.access(EMULATOR_ENV["AIC_EMULATOR_EXAMPLE_PACK"], os.R_OK):
            raise FileNotFoundError(EMULATOR_ENV["AIC_EMULATOR_EXAMPLE_PACK"])

    # Not a RUN: what the `vllm` stage copies from build_vllm beside the wheels
    # (COPY --from=build_vllm /opt/llm-emu/ and
    # /etc/rocm-aic-attention-backends.env).  /usr/local/bin/vllm, also copied
    # there, is the console script pip writes when it installs the vLLM wheel.
    with step("build_vllm: pack the extras"):
        make_tarball(
            ctx.output_dir / "aic-vllm-extras.tar.gz",
            Path("/"),
            ["opt/llm-emu", "etc/rocm-aic-attention-backends.env"],
        )

    copy_outputs(sorted(wheels.glob("*.whl")), ctx.output_dir)
