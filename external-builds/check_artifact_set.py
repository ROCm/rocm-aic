#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Check that a directory holds exactly one artifact set, and nothing else.

  check_artifact_set.py DIR --manifest FILE [--projects a,b]

DIR must hold, for each project (default: every project of the manifest's
variant), exactly one file per `outputs` pattern and at most one per
`optional_outputs` pattern, and nothing besides those, build_manifest.json and
fingerprints.json.  A file over 2 GiB (GitHub's release-asset limit) fails.
For a whole variant, the wheels of the projects that take ROCM_ARCH must
carry code for every arch of the manifest (tools/check-wheel-arch.py).  That
check needs the whole set: check-wheel-arch.py passes only a set in which some
wheel positively carries the arch, and triton (JIT) or torch (whose kernels it
cannot read) alone carry none it can see.
Exit 1 on any problem, each one named.
"""

import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from aic_projects import PROJECTS, VARIANTS, Project  # noqa: E402

REPO_ROOT = _HERE.parent
ALLOWED_EXTRA = ("build_manifest.json", "fingerprints.json")
MAX_BYTES = 2 * 1024**3


def problems_in(directory: Path, manifest: dict, projects: list[Project], *, check_arch: bool = True) -> list[str]:
    files = sorted(p for p in directory.iterdir() if p.is_file())
    problems: list[str] = []
    claimed: set[Path] = set()
    for project in projects:
        for patterns, required in ((project.outputs, True), (project.optional_outputs, False)):
            for pattern in patterns:
                matches = [f for f in files if fnmatch.fnmatchcase(f.name, pattern)]
                if required and not matches:
                    problems.append(f"{project.name}: missing {pattern}")
                elif len(matches) > 1:
                    problems.append(f"{project.name}: {len(matches)} files match {pattern}: {[m.name for m in matches]}")
                claimed.update(matches)
    for f in files:
        if f not in claimed and f.name not in ALLOWED_EXTRA:
            problems.append(f"stray file: {f.name}")
        if f.stat().st_size > MAX_BYTES:
            problems.append(f"over 2 GiB: {f.name} ({f.stat().st_size} bytes)")
    if check_arch and not problems:
        problems += arch_problems(directory, manifest, projects)
    return problems


def built_for(wheel: str, arch: str) -> bool:
    """Whether `wheel` is expected to carry code for `arch`.  Two wheels
    leave archs of the list out, as the Dockerfile builds have too:
    FlashAttention is compiled for the gfx9* archs alone (docker/vllm/Dockerfile;
    gfx1250 and RDNA run Triton attention), and AITER builds nothing for
    gfx90a (the published nightly's amd_aiter carries gfx942, gfx950 and
    gfx1250 from the gfx90a;gfx942;gfx950;gfx1250 list)."""
    if fnmatch.fnmatchcase(wheel, "flash_attn-*.whl"):
        return arch.startswith("gfx9")
    if fnmatch.fnmatchcase(wheel, "amd_aiter-*.whl"):
        return arch != "gfx90a"
    return True


def arch_problems(directory: Path, manifest: dict, projects: list[Project]) -> list[str]:
    arches = [a for a in manifest["args"].get("ROCM_ARCH", "").split(";") if a]
    wheels = sorted(
        {f for p in projects if "ROCM_ARCH" in p.args
         for pattern in (*p.outputs, *p.optional_outputs) if pattern.endswith(".whl")
         for f in directory.glob(pattern)}
    )
    problems = []
    for arch in arches if wheels else []:
        checked = [w for w in wheels if built_for(w.name, arch)]
        result = subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "tools" / "check-wheel-arch.py"), *map(str, checked), "--expect", arch],
            check=False,
        )
        if result.returncode != 0:
            problems.append(f"a wheel lacks device code for {arch} (tools/check-wheel-arch.py above)")
    return problems


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--projects", help="comma-separated; default: the whole variant")
    parser.add_argument("--no-arch-check", action="store_true", help="skip the device-code check")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    names = args.projects.split(",") if args.projects else list(VARIANTS[manifest["variant"]])
    unknown = [n for n in names if n not in PROJECTS]
    if unknown:
        print(f"unknown projects: {unknown}", file=sys.stderr)
        return 2
    projects = [PROJECTS[n] for n in names]
    whole_variant = set(names) == set(VARIANTS[manifest["variant"]])
    problems = problems_in(args.directory, manifest, projects, check_arch=whole_variant and not args.no_arch_check)
    for problem in problems:
        print(f"check_artifact_set: {problem}", file=sys.stderr)
    if not problems:
        print(f"check_artifact_set: OK ({', '.join(names)})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
