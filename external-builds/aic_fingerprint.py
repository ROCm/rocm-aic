#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Fingerprint of each project's build inputs.

Two builds with the same fingerprint produce interchangeable outputs, so the
fingerprint names a project's outputs in the artifact store and decides
whether CI builds the project or reuses a stored result.

It covers the build image (by digest), the manifest args the project
declares, every repo file it reads, the build scripts, and the fingerprints
of the projects it depends on.  It does not cover BUILD_JOBS, the commit, or
any file a project does not declare.
"""

import hashlib
from pathlib import Path

from aic_projects import PROJECTS, module_path

# Bump to abandon every stored result (e.g. after fixing a build-script bug
# that changed outputs without changing any hashed input).
FINGERPRINT_VERSION = "1"

# Scripts every project's build runs through.  A change here rebuilds
# everything, which is the conservative direction.
COMMON_FILES = (
    "external-builds/aic_build_utils.py",
    "external-builds/aic_projects.py",
    "external-builds/aic_repos.py",
    "external-builds/build_prod_wheels.py",
)

_GLOB_CHARS = frozenset("*?[")


def _context_files(repo_root: Path, patterns: tuple[str, ...]) -> list[str]:
    files: set[str] = set()
    for pattern in patterns:
        if _GLOB_CHARS & set(pattern):
            # An empty match is legal: a patch directory can lose its last patch.
            files.update(
                p.relative_to(repo_root).as_posix()
                for p in repo_root.glob(pattern)
                if p.is_file()
            )
        elif (repo_root / pattern).is_file():
            files.add(pattern)
        else:
            raise FileNotFoundError(f"declared context file is missing: {pattern}")
    return sorted(files)


def compute_fingerprints(manifest: dict, repo_root: Path) -> dict[str, str]:
    """Returns {project name: hex sha256} for every project in the registry
    whose build image the manifest names."""
    done: dict[str, str] = {}

    def one(name: str) -> str:
        if name in done:
            return done[name]
        project = PROJECTS[name]
        digest = hashlib.sha256()

        def add(text: str) -> None:
            digest.update(text.encode())
            digest.update(b"\0")

        add(FINGERPRINT_VERSION)
        add(manifest["build_images"][project.image])
        for arg in sorted(project.args):
            add(f"{arg}={manifest['args'][arg]}")
        files = sorted(
            {*COMMON_FILES, module_path(project).as_posix()}
            | set(_context_files(repo_root, project.context))
        )
        for rel in files:
            add(rel)
            add(hashlib.sha256((repo_root / rel).read_bytes()).hexdigest())
        for dep in sorted(project.deps):
            add(f"{dep}={one(dep)}")
        done[name] = digest.hexdigest()
        return done[name]

    for name, project in PROJECTS.items():
        if project.image in manifest["build_images"]:
            one(name)
    return done
