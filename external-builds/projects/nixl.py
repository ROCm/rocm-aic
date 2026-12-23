#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""NIXL: the NIXL half of docker/base/Dockerfile `build_nixl`.

Installs into /opt/nixl against the UCX of the ucx project (/opt/rocnixl-ucx),
builds the nixl-rocm wheel, and ships /opt/nixl as aic-nixl.tar.gz.
"""

import fnmatch
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from aic_build_utils import BuildContext, copy_outputs, log, make_tarball, repack_wheel, run, step, strip_tree

PREFIX = Path("/opt/nixl")
LIBDIR = PREFIX / "lib/x86_64-linux-gnu"
PY_SITE = PREFIX / "lib/python3/dist-packages"
UCX_PREFIX = Path("/opt/rocnixl-ucx")
LLVM_BIN = Path("/opt/rocm/core/lib/llvm/bin")
WHEEL_CHECK_DIR = Path("/tmp/nixl-wheel-check")

MESON_ARGS = [
    "-Dwheel_variant=rocm",
    "-Drocm_path=/opt/rocm",
    f"-Ducx_path={UCX_PREFIX}",
    "-Ddisable_gds_backend=true",
    "-Dbuild_tests=false",
    "-Dbuild_examples=false",
    "-Ddisable_plugins=OBJ,AZURE_BLOB",
]

WHEEL_CHECK = """\
import nixl_rocm; from nixl_rocm._api import nixl_agent, nixl_agent_config
assert nixl_rocm.__file__.startswith("/tmp/nixl-wheel-check/"), nixl_rocm.__file__
a = nixl_agent("wheel-check", nixl_agent_config(backends=[])); a.create_backend("POSIX")
stray = sorted({line.split()[-1] for line in open("/proc/self/maps") if "/opt/nixl/" in line})
assert not stray, f"loaded from /opt/nixl, not from the wheel: {stray}"
print("PASS: the nixl_rocm wheel stands alone:", sorted(a.backends))
"""


def _src(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "nixl"


def _dist(ctx: BuildContext) -> Path:
    return ctx.checkout_dir / "dist"


def find_named(root: Path, *patterns: str) -> Iterator[Path]:
    """`find ROOT \\( -name P1 -o -name P2 ... \\)`, in find's order (directory
    order, depth first, no symlinks followed)."""
    with os.scandir(root) as entries:
        for entry in entries:
            path = Path(entry.path)
            if any(fnmatch.fnmatchcase(entry.name, p) for p in patterns):
                yield path
            if entry.is_dir(follow_symlinks=False):
                yield from find_named(path, *patterns)


def install_0755(src: Path, dest: Path) -> None:
    """`install -Dm0755 SRC DEST`: a regular-file copy of what SRC points to."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    shutil.copyfile(src, dest)
    dest.chmod(0o755)


def unresolved_libs(lib: Path, env: dict[str, str]) -> list[str]:
    """The "not found" lines of `ldd LIB` (an ldd failure yields none, as in
    the stage's `if ldd ... | grep "not found"` under pipefail)."""
    out = subprocess.run(
        ["ldd", str(lib)], env={**os.environ, **env}, stdout=subprocess.PIPE, text=True, check=False
    ).stdout
    return [line for line in out.splitlines() if "not found" in line]


def find_wheel(dist: Path) -> Path | None:
    return next((p for p in sorted(dist.iterdir()) if fnmatch.fnmatchcase(p.name, "nixl*rocm*.whl")), None)


def checkout(ctx: BuildContext) -> None:
    src = _src(ctx)
    # NIXL_REQUIRE_ROCM=1 makes clone-nixl.sh reject a ref without the
    # wheel_variant meson option.
    with step("build_nixl: clone and patch NIXL"):
        run(
            ["bash", ctx.context_file("docker/scripts/clone-nixl.sh")],
            env={
                "NIXL_GIT_URL": ctx.arg("NIXL_GIT_URL"),
                "NIXL_REF": ctx.arg("NIXL_REF"),
                "NIXL_REQUIRE_ROCM": "1",
                "NIXL_DEST": str(src),
            },
        )
        patches = ctx.context_glob("patches/nixl/*.patch")
        if not patches:
            raise RuntimeError("no patches found in patches/nixl/")
        for patch in patches:
            try:
                run(["git", "-C", src, "apply", "--verbose", patch])
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"nixl patch does not apply cleanly: {patch}") from e
            log(f"[nixl] applied {patch.name}")


def build(ctx: BuildContext) -> None:
    src = _src(ctx)
    dist = _dist(ctx)

    # The ucx project's install tree.  In its job's container it is already
    # there and this re-extracts it; elsewhere this is what provides it.
    with step("nixl: unpack aic-ucx.tar.gz into /"):
        run(["tar", "-xzf", ctx.dep("aic-ucx.tar.gz"), "--no-same-owner", "-C", "/"])

    # numpy is required by NIXL's Python bindings at install time.
    with step("build_nixl: pip install numpy numba"):
        run([sys.executable, "-m", "pip", "install", "numpy", "numba"])

    with step("build_nixl: pip install meson meson-python ninja patchelf pybind11 tomlkit"):
        run([sys.executable, "-m", "pip", "install", "meson", "meson-python", "ninja", "patchelf", "pybind11", "tomlkit"])

    # NIXL build, mandatory-plugin checks and the nixl-rocm wheel.  The patched
    # checkout has upstream's AIS plugin (01-nixl-rocm-ais-backend.patch),
    # which -Drocm_path switches on.
    with step("build_nixl: build NIXL, check its plugins, build the nixl-rocm wheel"):
        jobs = str(ctx.jobs)
        env = {
            "PKG_CONFIG_PATH": f"{UCX_PREFIX}/lib/pkgconfig:{os.environ.get('PKG_CONFIG_PATH', '')}",
            "LD_LIBRARY_PATH": f"{LIBDIR}:{PREFIX}/lib:{UCX_PREFIX}/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
        }
        run(["meson", "setup", "build", f"--prefix={PREFIX}", *MESON_ARGS], env=env, cwd=src)
        run(["ninja", "-C", "build", f"-j{jobs}"], env=env, cwd=src)
        run(["ninja", "-C", "build", "install"], env=env, cwd=src)
        run(["ldconfig"], env=env)
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "nixl", "nixl-cu12", "nixl-cu13"],
            env={**os.environ, **env}, stderr=subprocess.DEVNULL, check=False,
        )
        # Meson installs the bindings as nixl_rocm.  The upstream meta wheel
        # depends on nixl-rocm on PyPI and its __init__.py only probes CUDA
        # backends, so pip install of the meta wheel or the repo-root
        # pyproject.toml is wrong on ROCm; nixl_rocm_shim.py (copied in below)
        # provides `import nixl` instead.
        if not (PY_SITE / "nixl_rocm").is_dir():
            raise RuntimeError(f"{PY_SITE}/nixl_rocm not found after meson install")
        plugin_dir = LIBDIR / "plugins"
        if not plugin_dir.is_dir():
            plugin_dir = PREFIX / "lib/nixl/plugins"
        # AIS (LMCache's l2-adapter backend) is mandatory; its absence means
        # HIP or hipFile was not found under /opt/rocm at NIXL build time.
        ais_plugin = next(find_named(src / "build", "libplugin_AIS.so"), None)
        if ais_plugin is None:
            raise RuntimeError("libplugin_AIS.so not built (HIP or hipFile missing at NIXL build time?)")
        log(f"PASS: {ais_plugin.relative_to(src)}")
        # The Prometheus telemetry exporter is mandatory too.  NIXL builds it
        # only when its prometheus-cpp CMake subproject resolves.  Since v1.6.0
        # the exporter NIXL_TELEMETRY_EXPORTER=prometheus loads is the
        # multi-process one, prometheus_mp; the single-process plugin of that
        # name is gone.
        prom_plugin = next(find_named(src / "build", "libtelemetry_exporter_prometheus.so"), None)
        if prom_plugin is None:
            prom_plugin = next(find_named(src / "build", "libtelemetry_exporter_prometheus_mp.so"), None)
        if prom_plugin is None:
            raise RuntimeError(
                "prometheus telemetry exporter plugin NOT built (prometheus-cpp subproject unavailable at "
                "NIXL build time); this build is not permitted without it"
            )
        log(f"PASS: prometheus telemetry exporter plugin: {prom_plugin.relative_to(src)}")
        # The plugin loads the prometheus-cpp/civetweb shared libs of the CMake
        # subproject at runtime.  NIXL refs whose `ninja install` leaves them in
        # the build tree need them copied to a dir on the runtime
        # LD_LIBRARY_PATH (v1.5.2 and v1.6.0 install them themselves, as
        # libcore/libpull).
        install_0755(prom_plugin, plugin_dir / prom_plugin.name)
        for lib in find_named(src / "build", "libprometheus-cpp*.so*", "libcivetweb*.so*"):
            install_0755(lib, LIBDIR / lib.name)
        run(["ldconfig"], env=env)
        # A plugin that cannot resolve its shared libs is as good as absent.
        missing = unresolved_libs(plugin_dir / prom_plugin.name, env)
        if missing:
            print("\n".join(missing), file=sys.stderr, flush=True)
            raise RuntimeError("prometheus telemetry plugin has unresolved shared libs")
        strip_tree(PREFIX, LLVM_BIN / "llvm-strip")
        # Wheel: same meson args minus --prefix, which meson-python manages.
        # It is named nixl-rocm (upstream's pyproject defaults to nixl-cu12)
        # and bundles libnixl and the NIXL plugins; UCX and the ROCm runtime
        # stay external.  CXX must not be hipcc here: meson would use it as the
        # host C++ compiler and hipcc fails meson's compiler sanity check.
        tomlutil = src / "contrib/tomlutil.py"
        if tomlutil.is_file() and os.access(tomlutil, os.X_OK):
            run(["./contrib/tomlutil.py", "--wheel-name", "nixl-rocm", "pyproject.toml"], env=env, cwd=src)
        dist.mkdir(parents=True, exist_ok=True)
        # No --check-build-dependencies: upstream's [build-system].requires
        # pins torch==2.11.*, which must not be enforced.
        run(
            [
                sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
                "--wheel-dir", dist,
                *[f"-Csetup-args={a}" for a in MESON_ARGS],
                f"-Ccompile-args=-j{jobs}",
                ".",
            ],
            env={**env, "ROCM_PATH": "/opt/rocm"},
            unset=("CXX",),
            cwd=src,
        )
        nixl_whl = find_wheel(dist)
        if nixl_whl is None:
            raise RuntimeError(f"no nixl*rocm*.whl in {dist}")
        log(f"PASS: NIXL wheel built -> {nixl_whl}")

    # Workaround for meson-python, which packs a versioned library without its
    # soname link (a wheel cannot hold a symlink).  The wheel's prometheus-cpp
    # is libcore.so.1.3.0 and libpull.so.1.3.0, but the Prometheus telemetry
    # exporters load libcore.so.1.3 and libpull.so.1.3, so from a pip install
    # an agent with NIXL_TELEMETRY_EXPORTER=prometheus fails.  Store each such
    # library under its soname; nothing refers to the full name.
    #
    # Then install the wheel alone, create an agent as the lmcache server
    # does, and fail if anything is loaded from /opt/nixl.
    with step("build_nixl: store the wheel's libraries under their sonames, check the wheel alone"):
        run([sys.executable, "-m", "pip", "install", "wheel"])

        def store_under_soname(tree: Path) -> None:
            for lib in sorted(p for p in tree.rglob("*.so.*") if p.is_file() and not p.is_symlink()):
                try:
                    soname = run(["patchelf", "--print-soname", lib], capture=True).strip()
                except subprocess.CalledProcessError as e:
                    raise RuntimeError(f"{lib} is not an ELF library") from e
                if soname and soname != lib.name:
                    lib.rename(lib.parent / soname)
                    log(f"nixl wheel: {lib.name} stored as {soname}")

        repacked = repack_wheel(nixl_whl, store_under_soname)
        if repacked != nixl_whl or not nixl_whl.is_file():
            raise RuntimeError(f"repacking {nixl_whl.name} produced {repacked.name}")
        run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-compile", "--target", WHEEL_CHECK_DIR, nixl_whl])
        run(
            [sys.executable, "-c", WHEEL_CHECK],
            env={
                "LD_LIBRARY_PATH": "",
                "PYTHONPATH": str(WHEEL_CHECK_DIR),
                "NIXL_PLUGIN_DIR": f"{WHEEL_CHECK_DIR}/.nixl_rocm.mesonpy.libs/plugins",
                "NIXL_TELEMETRY_ENABLE": "y",
                "NIXL_TELEMETRY_EXPORTER": "prometheus",
                "NIXL_TELEMETRY_PROMETHEUS_PORT": "19090",
            },
        )
        shutil.rmtree(WHEEL_CHECK_DIR)

    with step("build_nixl: install the nixl shim and import it"):
        shim = PY_SITE / "nixl/__init__.py"
        shim.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ctx.context_file("docker/base/nixl_rocm_shim.py"), shim)
        run(
            [sys.executable, "-c", "import nixl; print('nixl import OK:', nixl.__file__)"],
            env={
                "PYTHONPATH": str(PY_SITE),
                "NIXL_PLUGIN_DIR": str(LIBDIR / "plugins"),
                "LD_LIBRARY_PATH": f"{LIBDIR}:{PREFIX}/lib:{UCX_PREFIX}/lib",
            },
        )

    with step("nixl: package the wheel and /opt/nixl"):
        copy_outputs([nixl_whl], ctx.output_dir)
        out = ctx.output_dir / "aic-nixl.tar.gz"
        make_tarball(out, Path("/"), [str(PREFIX.relative_to("/"))])
        log(f"nixl: wrote {out}")
