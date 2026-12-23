#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""CPU-only emulate wheels: vLLM built for VLLM_TARGET_DEVICE=empty, plus llm-emu.

Ported from docker/wheels-emulate/Dockerfile, stage `build`.  Produces, without
any ROCm or GPU dependency:

  vllm-<ver>+empty-<py>-<py>-linux_x86_64.whl  vLLM scheduler + HTTP, no GPU kernels
  llm_emu-<ver>-py3-none-any.whl                llm-emu profile-driven emulation
                                                plugin, imported as vllm_emulator
  aic-vllm-extras.tar.gz                        opt/llm-emu/profiles/*.json and
                                                etc/rocm-aic-attention-backends.env,
                                                as docker/vllm/Dockerfile stage
                                                `build_vllm` leaves them for
                                                VLLM_TARGET_DEVICE=empty

Projects `emulate` (python:3.12-bookworm, the published pip set) and
`emulate_image` (the interpreter of docker/emulate-base.Dockerfile) both build
with this module.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from aic_build_utils import (
    BuildContext,
    apply_patches,
    copy_outputs,
    make_tarball,
    run,
    step,
)

PIP = [sys.executable, "-m", "pip"]

# docker/vllm/Dockerfile stage build_vllm: ENV AIC_EMULATOR_EXAMPLE_PACK, the
# pack it checks for after copying the example profiles.
EXAMPLE_PACK = "A40-Q8-Qwen3-8B.json"


def _vllm_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "vllm"


def _llm_emu_dir(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "llm-emu"


def _apply(repo: Path, patches: list[Path], name: str, ref: str) -> None:
    try:
        apply_patches(repo, patches, tool="git-apply")
    except RuntimeError as e:
        raise RuntimeError(f"{e}; the {name} pin ({ref}) likely drifted; rebase this patch against it") from e


def checkout(ctx: BuildContext) -> None:
    vllm_ref = ctx.arg("VLLM_REF")
    llm_emu_ref = ctx.arg("LLM_EMU_REF")

    # ----- vLLM source build (empty device: no GPU kernels) -----
    with step("emulate: clone vLLM"):
        run(["git", "clone", "--depth", "1", "--branch", vllm_ref, ctx.arg("VLLM_GIT_URL"), _vllm_dir(ctx)])

    # Apply vLLM patches (same set as the ROCm build).
    with step("emulate: apply the vLLM patches"):
        _apply(_vllm_dir(ctx), ctx.context_glob("patches/vllm/*.patch"), "vLLM", vllm_ref)

    # ----- vllm_emulator (llm-emu) -----
    with step("emulate: clone llm-emu and apply its patches"):
        run(["git", "clone", "--filter=blob:none", "--no-checkout", ctx.arg("LLM_EMU_GIT_URL"), _llm_emu_dir(ctx)])
        run(["git", "-C", _llm_emu_dir(ctx), "checkout", llm_emu_ref])
        _apply(_llm_emu_dir(ctx), ctx.context_glob("patches/llm-emu/*.patch"), "llm-emu", llm_emu_ref)


def build(ctx: BuildContext) -> None:
    series = ctx.arg("PYTORCH_SERIES")
    vllm_ref = ctx.arg("VLLM_REF")
    vllm = _vllm_dir(ctx)
    llm_emu = _llm_emu_dir(ctx)
    wheels = ctx.checkout_dir / "wheels"

    # Build args: docker/docker-bake.hcl is the only owner of every pin and URL,
    # so none has a default and the build stops when one is unset.
    with step("emulate: check the pins are set"):
        for name in ("VLLM_GIT_URL", "VLLM_REF", "LLM_EMU_GIT_URL", "LLM_EMU_REF", "PYTORCH_SERIES"):
            if not ctx.arg(name):
                raise SystemExit(f"{name} unset: write the manifest from docker/docker-bake.hcl")

    # CPU torch: the same series as the ROCm build so the wheel ABI matches.
    with step("emulate: install CPU torch"):
        run(
            PIP + ["install", "--no-cache-dir", f"torch~={series}.0", "torchvision",
                   "--index-url", "https://download.pytorch.org/whl/cpu"]
        )

    # vllm [build-system] requires.
    with step("emulate: install the vLLM build-system requirements"):
        run(PIP + ["install", "--no-cache-dir", "setuptools", "setuptools-scm>=8", "setuptools-rust", "wheel", "build"])

    # Install vLLM build deps (common.txt + build/rust.txt for the empty-device path).
    with step("emulate: build the vLLM wheel"):
        if wheels.exists():
            shutil.rmtree(wheels)
        wheels.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            constraints = Path(tmp) / "torch-constraints.txt"
            constraints.write_text(f"torch~={series}.0\n", encoding="utf-8")
            run(
                PIP + ["install", "-r", "requirements/common.txt", "-r", "requirements/build/rust.txt",
                       "--constraint", constraints],
                cwd=vllm,
            )
        run(
            PIP + ["wheel", "--no-build-isolation", "--no-deps", "--no-cache-dir", "-w", wheels, "."],
            env={
                "VLLM_TARGET_DEVICE": "empty",
                "TORCH_DONT_CHECK_COMPILER_ABI": "1",
                "MAX_JOBS": str(ctx.jobs),
                "CMAKE_BUILD_PARALLEL_LEVEL": str(ctx.jobs),
                "CCACHE_DIR": str(ctx.ccache_dir),
                "CCACHE_MAXSIZE": "10G",
                "VLLM_VERSION_OVERRIDE": f"{vllm_ref.removeprefix('v')}+empty",
            },
            cwd=vllm,
        )

    # ----- vllm_emulator (llm-emu) -----
    with step("emulate: build the llm-emu wheel and check it against vLLM"):
        root = Path("/")
        run(PIP + ["wheel", "--no-build-isolation", "--no-deps", "-w", wheels, llm_emu], cwd=root)
        run(PIP + ["install", "--no-cache-dir", "--no-build-isolation", "--no-deps", llm_emu], cwd=root)
        (vllm_wheel,) = wheels.glob("vllm-*.whl")
        run(PIP + ["install", "--no-cache-dir", "--no-deps", vllm_wheel], cwd=root)
        run(
            [sys.executable, "-c",
             "import vllm_emulator.hooks.executor_hook, vllm_emulator.oracle, "
             "vllm_emulator.profile.loader, vllm_emulator.profiler.trace_profiler; "
             "print('vllm_emulator subpackages import OK')"],
            cwd=root,
        )
        run(
            [sys.executable, "-c",
             "import importlib.util as u, types; "
             "from vllm_emulator.hooks.executor_hook import ExecutorEmulatorHook as H; "
             "assert u.find_spec('vllm.v1.worker.gpu.model_runner') or "
             "u.find_spec('vllm.v1.worker.gpu_model_runner'), 'vLLM model-runner module moved'; "
             "h = H.__new__(H); h._filler_token_id = 0; "
             "o = h._create_fake_output(types.SimpleNamespace(num_scheduled_tokens={'r': 1}, scheduled_new_reqs=[])); "
             "assert o.req_ids == ['r'] and o.sampled_token_ids == [[0]], o; "
             "print('vllm_emulator fake ModelRunnerOutput OK')"],
            env={"VLLM_EMULATOR_ENABLE_ORACLE": "1"},
            cwd=root,
        )

    # Not in docker/wheels-emulate/Dockerfile: what docker/vllm/Dockerfile stage
    # build_vllm leaves for the runtime image beside its wheels.  For
    # VLLM_TARGET_DEVICE=empty its FlashAttention step only touches the
    # attention-backends file (empty), and its llm-emu step copies the example
    # profile packs and checks the example pack is readable.
    with step("emulate: pack the vLLM extras"):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "etc").mkdir()
            (stage / "etc" / "rocm-aic-attention-backends.env").touch()
            profiles = stage / "opt" / "llm-emu" / "profiles"
            profiles.mkdir(parents=True)
            for pack in sorted((llm_emu / "example_profiling_data").glob("*.json")):
                shutil.copy(pack, profiles / pack.name)
            if not (profiles / EXAMPLE_PACK).is_file():
                raise FileNotFoundError(profiles / EXAMPLE_PACK)
            make_tarball(
                ctx.output_dir / "aic-vllm-extras.tar.gz",
                stage,
                ["opt/llm-emu", "etc/rocm-aic-attention-backends.env"],
            )

    copy_outputs(sorted(wheels.glob("*.whl")), ctx.output_dir)
