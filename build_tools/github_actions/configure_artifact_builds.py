#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Decide which external-builds projects a run builds and which it reuses.

The setup job of rocm-aic-build-linux-wheels.yml, after write_build_manifest.py:

  configure_artifact_builds.py --manifest FILE --variant V --store REPO \\
      --namespace NS --reuse {reuse,off} --reused-dir DIR

Writes fingerprints.json and plan.json next to the manifest, fetches every
reusable result into --reused-dir, and sets the step outputs

  build_image   the variant's build image (from the manifest)
  base_matrix   JSON list of {"job", "projects", "tier": 1} to build first
  stack_matrix  JSON list of {"job", "projects", "tier": 2}, built after them

A job with nothing to build is absent; a reused project is fetched, never
rebuilt.  The step summary names each project as `reuse <tag>` or `build`.
"""

import argparse
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO_ROOT / "external-builds"))

from aic_fingerprint import compute_fingerprints  # noqa: E402
from aic_projects import PROJECTS, VARIANTS, job_tier  # noqa: E402
from artifact_store import OrasStore, find  # noqa: E402
from github_actions_api import gha_append_step_summary, gha_set_output  # noqa: E402


def plan_builds(variant: str, fingerprints: dict[str, str], store: OrasStore | None,
                store_repo: str, namespace: str) -> dict[str, str | None]:
    """{project: stored ref to reuse, or None to build}, in registry order."""
    return {
        name: (find(store, store_repo, namespace, name, fingerprints[name]) if store else None)
        for name in VARIANTS[variant]
    }


def matrices(plan: dict[str, str | None]) -> tuple[list[dict], list[dict]]:
    jobs: dict[str, list[str]] = {}
    for name, ref in plan.items():
        if ref is None:
            jobs.setdefault(PROJECTS[name].job, []).append(name)
    base, stack = [], []
    for job, names in jobs.items():
        tier = job_tier(job)
        (base if tier == 1 else stack).append({"job": job, "projects": ",".join(names), "tier": tier})
    return base, stack


def summary(variant: str, namespace: str, plan: dict[str, str | None]) -> str:
    lines = [f"### external-builds: variant `{variant}`, namespace `{namespace}`", "",
             "| Project | Decision |", "|---|---|"]
    lines += [f"| {name} | {'reuse `' + ref + '`' if ref else 'build'} |" for name, ref in plan.items()]
    return "\n".join(lines) + "\n"


def main(argv: list[str], store_factory=OrasStore) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--store", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--reuse", choices=("reuse", "off"), default="reuse")
    parser.add_argument("--reused-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest["variant"] != args.variant:
        raise SystemExit(f"manifest is for variant {manifest['variant']}, not {args.variant}")
    all_fps = compute_fingerprints(manifest, _REPO_ROOT)
    fingerprints = {name: all_fps[name] for name in VARIANTS[args.variant]}
    out_dir = args.manifest.parent
    (out_dir / "fingerprints.json").write_text(json.dumps(fingerprints, indent=2, sort_keys=True) + "\n")

    store = store_factory(args.store) if args.reuse == "reuse" else None
    plan = plan_builds(args.variant, fingerprints, store, args.store, args.namespace)
    args.reused_dir.mkdir(parents=True, exist_ok=True)
    for ref in plan.values():
        if ref and store:
            store.pull(ref, args.reused_dir)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    base, stack = matrices(plan)
    image = manifest["build_images"][args.variant]
    gha_set_output({
        "build_image": image,
        "base_matrix": json.dumps(base),
        "stack_matrix": json.dumps(stack),
    })
    gha_append_step_summary(summary(args.variant, args.namespace, plan))
    for name, ref in plan.items():
        print(f"{name}: {'reuse ' + ref if ref else 'build'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
