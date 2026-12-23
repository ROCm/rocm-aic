#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Read and write the external-builds result store (OCI artifacts in GHCR).

One artifact per project and fingerprint, tagged
    <store>:<namespace>-<project>-<first 32 hex of the fingerprint>
holding that project's output files.  Namespaces are `main`, `pr<N>` and
`dev`: a run reads its own namespace, then `main`, and writes only its own,
so code under review never files a result where `main` will read it.

  artifact_store.py exists --store REPO --namespace NS --fingerprints FILE [--projects a,b]
  artifact_store.py fetch  --store REPO --namespace NS --fingerprints FILE [--projects a,b] --dir DIR
  artifact_store.py push   --store REPO --namespace NS --fingerprints FILE [--projects a,b | --matrix JSON] --dir DIR

`push` stores each project whose outputs are all in DIR and skips the rest; a
failed push is a warning (the store is an optimisation), and exit 0.  Needs
`oras` on PATH, logged in to the registry (.github/actions/artifact-store-login).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "external-builds"))

from aic_projects import PROJECTS, output_files  # noqa: E402

ARTIFACT_TYPE = "application/vnd.rocm-aic.external-build.v1"
TRUSTED_NAMESPACE = "main"


def tag(store: str, namespace: str, project: str, fingerprint: str) -> str:
    return f"{store}:{namespace}-{project}-{fingerprint[:32]}"


def lookup_namespaces(namespace: str) -> list[str]:
    """Where a run of `namespace` may read results from, in order."""
    return list(dict.fromkeys((namespace, TRUSTED_NAMESPACE)))


class OrasStore:
    """The store through the oras CLI.  Tests substitute a fake with the same methods."""

    def __init__(self, store: str) -> None:
        self.store = store

    def has(self, ref: str) -> bool:
        result = subprocess.run(
            ["oras", "manifest", "fetch", "--descriptor", ref], capture_output=True, text=True, check=False
        )
        return result.returncode == 0

    def pull(self, ref: str, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["oras", "pull", "--output", str(directory), ref], check=True)

    def push(self, ref: str, directory: Path, names: list[str]) -> bool:
        result = subprocess.run(
            ["oras", "push", "--artifact-type", ARTIFACT_TYPE, ref, *names], cwd=directory, check=False
        )
        return result.returncode == 0


def find(store: OrasStore, store_repo: str, namespace: str, project: str, fingerprint: str) -> str | None:
    """The first stored result for (project, fingerprint) this namespace may read."""
    for ns in lookup_namespaces(namespace):
        ref = tag(store_repo, ns, project, fingerprint)
        if store.has(ref):
            return ref
    return None


def push_built(store: OrasStore, store_repo: str, namespace: str, fingerprints: dict[str, str],
               projects: list[str], directory: Path) -> list[str]:
    """Push every listed project whose outputs are in `directory`.  Returns the refs pushed."""
    pushed = []
    for name in projects:
        try:
            files = output_files(PROJECTS[name], directory)
        except FileNotFoundError:
            print(f"artifact_store: {name}: outputs not in {directory}; not stored")
            continue
        ref = tag(store_repo, namespace, name, fingerprints[name])
        if store.push(ref, directory, [f.name for f in files]):
            pushed.append(ref)
            print(f"artifact_store: stored {name} -> {ref}")
        else:
            print(f"::warning::artifact store: failed to push {ref}; the next run rebuilds {name}")
    return pushed


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("exists", "fetch", "push"))
    parser.add_argument("--store", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--fingerprints", type=Path, required=True)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--projects", help="comma-separated; default: every project in --fingerprints")
    which.add_argument("--matrix", help="a job matrix of configure_artifact_builds.py: its projects")
    parser.add_argument("--dir", type=Path)
    args = parser.parse_args(argv)
    fingerprints: dict[str, str] = json.loads(args.fingerprints.read_text(encoding="utf-8"))
    if args.matrix is not None:
        projects = [p for entry in json.loads(args.matrix or "[]") for p in entry["projects"].split(",")]
    elif args.projects:
        projects = args.projects.split(",")
    else:
        projects = sorted(fingerprints)
    store = OrasStore(args.store)
    if args.command == "push":
        if args.dir is None:
            parser.error("push needs --dir")
        push_built(store, args.store, args.namespace, fingerprints, projects, args.dir)
        return 0
    missing = []
    for name in projects:
        ref = find(store, args.store, args.namespace, name, fingerprints[name])
        print(f"{name}: {ref or 'absent'}")
        if ref is None:
            missing.append(name)
        elif args.command == "fetch":
            if args.dir is None:
                parser.error("fetch needs --dir")
            store.pull(ref, args.dir)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
