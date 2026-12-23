#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Build rocm-aic's source-built projects (wheels and their companions).

Named and shaped after ROCm/TheRock's external-builds/pytorch/build_prod_wheels.py:
run it inside the build container, after `aic_repos.py checkout`, with
explicit arguments, so CI and a developer run the same command.

  build_prod_wheels.py build --manifest FILE --projects a,b --checkout-dir DIR \\
      --deps-dir DIR --output-dir DIR [--jobs N] [--ccache-dir DIR]
  build_prod_wheels.py fingerprints --manifest FILE

`build` builds the projects in registry order, each after checking that its
dependencies' outputs are present, and verifies each project's declared
outputs afterwards.  `fingerprints` prints {project: fingerprint} as JSON for
the projects the manifest's build images cover.
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from aic_build_utils import DEFAULT_CCACHE_DIR, BuildContext, log  # noqa: E402
from aic_fingerprint import compute_fingerprints  # noqa: E402
from aic_projects import PROJECTS, Project, output_files  # noqa: E402

REPO_ROOT = _HERE.parent
IMAGE_STAMP = Path("/etc/aic-build-image.json")


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1:
        raise SystemExit(f"{path}: unsupported manifest schema {manifest.get('schema')!r}")
    return manifest


def select(manifest: dict, projects: str) -> list[Project]:
    """The named projects, in registry order; each must belong to the manifest's variant."""
    names = [n for n in projects.split(",") if n]
    unknown = [n for n in names if n not in PROJECTS]
    if unknown or not names:
        raise SystemExit(f"unknown or empty --projects: {projects!r}")
    from aic_projects import VARIANTS

    foreign = [n for n in names if n not in VARIANTS[manifest["variant"]]]
    if foreign:
        raise SystemExit(f"not in variant {manifest['variant']}: {foreign}")
    return [p for name, p in PROJECTS.items() if name in names]


def load_module(project: Project) -> ModuleType:
    path = _HERE / "projects" / f"{project.module}.py"
    spec = importlib.util.spec_from_file_location(f"aic_project_{project.module}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_jobs() -> int:
    value = os.environ.get("BUILD_JOBS", "")
    return int(value) if value else (os.cpu_count() or 1)


def make_context(manifest: dict, project: Project, args: argparse.Namespace) -> BuildContext:
    return BuildContext(
        manifest=manifest,
        project=project,
        repo_root=REPO_ROOT,
        checkout_dir=(args.checkout_dir / project.name).resolve(),
        deps_dir=args.deps_dir.resolve() if getattr(args, "deps_dir", None) else args.checkout_dir.resolve(),
        output_dir=args.output_dir.resolve() if getattr(args, "output_dir", None) else args.checkout_dir.resolve(),
        jobs=getattr(args, "jobs", None) or default_jobs(),
        ccache_dir=getattr(args, "ccache_dir", None) or DEFAULT_CCACHE_DIR,
    )


def check_image(manifest: dict, project: Project) -> None:
    """A ROCm project must run in a build image of the manifest's ROCm version."""
    if project.image != "rocm":
        return
    if not IMAGE_STAMP.is_file():
        raise SystemExit(f"{IMAGE_STAMP} is missing: run this inside the build image ({manifest['build_images']['rocm']})")
    stamped = json.loads(IMAGE_STAMP.read_text(encoding="utf-8"))["ROCM_VERSION"]
    if stamped != manifest["args"]["ROCM_VERSION"]:
        raise SystemExit(f"build image is ROCm {stamped}, the manifest wants {manifest['args']['ROCM_VERSION']}")


def cmd_build(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.deps_dir.mkdir(parents=True, exist_ok=True)
    timings = []
    for project in select(manifest, args.projects):
        check_image(manifest, project)
        ctx = make_context(manifest, project, args)
        for dep in project.deps:
            dep_project = PROJECTS[dep]
            for pattern in dep_project.outputs:
                ctx.dep(pattern)  # raises when missing or ambiguous
        log(f"=== build {project.name} ({project.module}.py), {ctx.jobs} jobs")
        start = time.monotonic()
        load_module(project).build(ctx)
        timings.append((project.name, time.monotonic() - start))
        found = output_files(project, ctx.output_dir)
        log(f"=== {project.name}: " + ", ".join(p.name for p in found))
    for name, seconds in timings:
        log(f"[build] {name}: {seconds / 60:.1f} min")
    return 0


def cmd_checkout(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    args.checkout_dir.mkdir(parents=True, exist_ok=True)
    for project in select(manifest, args.projects):
        ctx = make_context(manifest, project, args)
        ctx.checkout_dir.mkdir(parents=True, exist_ok=True)
        log(f"=== checkout {project.name} into {ctx.checkout_dir}")
        load_module(project).checkout(ctx)
    return 0


def cmd_fingerprints(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    json.dump(compute_fingerprints(manifest, REPO_ROOT), sys.stdout, indent=2, sort_keys=True)
    print()
    return 0


def parser(prog_checkout_only: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    checkout = sub.add_parser("checkout", help="clone and patch the sources")
    checkout.set_defaults(func=cmd_checkout)
    if not prog_checkout_only:
        build = sub.add_parser("build", help="build checked-out projects")
        build.set_defaults(func=cmd_build)
        build.add_argument("--deps-dir", type=Path, required=True)
        build.add_argument("--output-dir", type=Path, required=True)
        build.add_argument("--jobs", type=int)
        build.add_argument("--ccache-dir", type=Path)
        fingerprints = sub.add_parser("fingerprints", help="print the fingerprints as JSON")
        fingerprints.set_defaults(func=cmd_fingerprints)
        fingerprints.add_argument("--manifest", type=Path, required=True)
        targets = (checkout, build)
    else:
        targets = (checkout,)
    for s in targets:
        s.add_argument("--manifest", type=Path, required=True)
        s.add_argument("--projects", required=True, help="comma-separated project names")
        s.add_argument("--checkout-dir", type=Path, required=True)
    return p


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
