#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Helpers every external-builds/projects/<name>.py module builds with.

A project module defines two functions, each given a BuildContext:

  checkout(ctx)  clone the sources at the pinned refs and apply the patches;
                 no compiling.
  build(ctx)     compile, and write the project's outputs (aic_projects.py
                 `outputs`) into ctx.output_dir.

A build reads only what its registry entry declares: ctx.arg() refuses an arg
the entry does not list and ctx.context_file() a repo file it does not list.
That is what keeps the fingerprint (aic_fingerprint.py) complete.
"""

import fnmatch
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from aic_projects import Project

DEFAULT_CCACHE_DIR = Path("/root/.cache/ccache")


@dataclass
class BuildContext:
    manifest: dict  # build_manifest.json
    project: Project
    repo_root: Path  # the rocm-aic checkout
    checkout_dir: Path  # sources for this project: <--checkout-dir>/<project.name>/
    deps_dir: Path  # flat dir holding the outputs of project.deps
    output_dir: Path  # flat dir this project adds its outputs to
    jobs: int  # --jobs, else BUILD_JOBS, else os.cpu_count()
    ccache_dir: Path = DEFAULT_CCACHE_DIR

    def arg(self, name: str) -> str:
        """A manifest arg the project declares."""
        if name not in self.project.args:
            raise KeyError(f"{self.project.name}: arg {name} is not declared in aic_projects.py")
        return self.manifest["args"][name]

    def context_file(self, rel: str) -> Path:
        """A repo file the project declares (directly or through a glob)."""
        if not any(fnmatch.fnmatchcase(rel, pattern) for pattern in self.project.context):
            raise ValueError(f"{self.project.name}: {rel} is not declared in aic_projects.py")
        path = self.repo_root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def context_glob(self, pattern: str) -> list[Path]:
        """The files of a glob the project declares, sorted (may be empty)."""
        if pattern not in self.project.context:
            raise ValueError(f"{self.project.name}: {pattern} is not declared in aic_projects.py")
        return sorted(p for p in self.repo_root.glob(pattern) if p.is_file())

    def dep(self, pattern: str) -> Path:
        """Exactly one file matching `pattern` among the dependencies' outputs."""
        dirs = list(dict.fromkeys(d.resolve() for d in (self.deps_dir, self.output_dir) if d.is_dir()))
        found = sorted({p for d in dirs for p in d.glob(pattern) if p.is_file()})
        if len(found) != 1:
            raise FileNotFoundError(
                f"{self.project.name}: expected one {pattern} in {', '.join(map(str, dirs))}, "
                f"found {[p.name for p in found]}"
            )
        return found[0]

    @property
    def rocm_arch(self) -> list[str]:
        """ROCM_ARCH as a list (bake hands it over ';'-joined)."""
        return [a for a in self.arg("ROCM_ARCH").replace(",", ";").split(";") if a.strip()]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@contextmanager
def step(title: str) -> Iterator[None]:
    """One collapsible log group per ported Dockerfile RUN, with its duration."""
    print(f"::group::{title}", flush=True)
    start = time.monotonic()
    ok = False
    try:
        yield
        ok = True
    finally:
        elapsed = time.monotonic() - start
        print("::endgroup::", flush=True)
        print(f"[step] {'done' if ok else 'FAILED'} in {elapsed:.0f}s: {title}", flush=True)


def run(
    argv: list[str | Path],
    *,
    env: dict[str, str] | None = None,
    unset: tuple[str, ...] = (),
    cwd: Path | None = None,
    capture: bool = False,
) -> str:
    """Run a command; `env` is added to the inherited environment and the
    variables in `unset` removed from it (`env -u`).  Raises on a non-zero
    exit.  Returns stdout when `capture` is set, else ''."""
    args = [str(a) for a in argv]
    prefix = " ".join([*(f"-u {k}" for k in unset), *(f"{k}={shlex.quote(v)}" for k, v in (env or {}).items())])
    print(f"+ {(prefix + ' ') if prefix else ''}{shlex.join(args)}" + (f"  (in {cwd})" if cwd else ""), flush=True)
    full_env = {k: v for k, v in {**os.environ, **(env or {})}.items() if k not in unset}
    # No stdin, as in a Dockerfile RUN: a tool that prompts (`patch` on a
    # mismatched tree) fails instead of waiting.
    result = subprocess.run(
        args, env=full_env, cwd=cwd, check=False, text=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else None,
    )
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, args)
    return result.stdout if capture else ""


def apply_patches(repo: Path, patches: list[Path], *, tool: str) -> None:
    """Apply patches in order; stop at the first that fails and name it.

    tool "git-apply" runs `git apply` (the Dockerfiles' default); "patch-p1"
    runs `patch -p1` (where a stage uses it).
    """
    for patch in patches:
        if tool == "git-apply":
            argv: list[str | Path] = ["git", "apply", patch]
        elif tool == "patch-p1":
            argv = ["patch", "-p1", "-i", patch]
        else:
            raise ValueError(f"unknown patch tool {tool!r}")
        try:
            run(argv, cwd=repo)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"patch failed to apply: {patch}") from e


def strip_tree(root: Path, strip: Path) -> None:
    """find ROOT -type f \\( -name '*.so' -o -name '*.so.*' -o -perm -111 \\)
    -exec sh -c 'STRIP --strip-unneeded "$1" 2>/dev/null || true' _ {} \\;"""
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                continue
            if fnmatch.fnmatchcase(name, "*.so") or fnmatch.fnmatchcase(name, "*.so.*") or mode & 0o111 == 0o111:
                subprocess.run(
                    [str(strip), "--strip-unneeded", str(path)],
                    stderr=subprocess.DEVNULL,
                    check=False,
                )


def repack_wheel(wheel: Path, edit: Callable[[Path], None]) -> Path:
    """Unpack a wheel, let `edit` change the tree, pack it back in place (RECORD
    regenerated) with `python3 -m wheel`, as the Dockerfiles do.  Returns the
    new wheel's path (same directory; the name can only change if `edit`
    changes the dist-info)."""
    out_dir = wheel.parent
    with tempfile.TemporaryDirectory() as tmp:
        run([sys.executable, "-m", "wheel", "unpack", "-d", tmp, wheel])
        (tree,) = Path(tmp).iterdir()
        edit(tree)
        wheel.unlink()
        before = set(out_dir.glob("*.whl"))
        run([sys.executable, "-m", "wheel", "pack", "-d", out_dir, tree])
        (new,) = set(out_dir.glob("*.whl")) - before
    return new


def make_tarball(output: Path, root: Path, members: list[str]) -> None:
    """Write `members` (paths relative to `root`) into a gzip tarball.

    Symlinks stay links, modes are kept, owners are recorded as uid/gid 0 with
    no names, so the archive unpacks the same anywhere.
    """

    def reset(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".partial")
    with tarfile.open(tmp, "w:gz", format=tarfile.GNU_FORMAT) as tar:
        for member in members:
            if not (root / member).exists() and not (root / member).is_symlink():
                raise FileNotFoundError(root / member)
            tar.add(root / member, arcname=member, recursive=True, filter=reset)
    tmp.replace(output)


def copy_outputs(paths: list[Path], output_dir: Path) -> None:
    """Copy built files into the flat output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, output_dir / path.name)
