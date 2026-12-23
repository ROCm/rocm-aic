#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Write build_manifest.json: everything an external-builds/ run builds from.

  write_build_manifest.py --variant {rocm,emulate,emulate_image} [--rocm-arch 'gfx942;gfx950']
      [--build-image REF [--allow-unpinned]] --output FILE

The args are docker/docker-bake.hcl's resolved values
(docker/scripts/aic-bake-env.sh --json), so the pins have one owner.  The build
image is the digest bake pins for the variant (AIC_BUILD_IMAGE,
AIC_EMULATE_WHEELS_IMAGE, ...); --build-image replaces it, to try an image
change before it is pinned.  A reference without @sha256: is refused unless
--allow-unpinned, because the digest is part of every fingerprint.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "external-builds"))

from aic_projects import BUILD_IMAGE_VARIABLES, VARIANTS  # noqa: E402

SCHEMA = 1
BAKE_ENV = REPO_ROOT / "docker" / "scripts" / "aic-bake-env.sh"


def bake_values(rocm_arch: str | None) -> dict[str, str]:
    env = dict(os.environ)
    if rocm_arch is not None:
        env["ROCM_ARCH"] = rocm_arch
    result = subprocess.run(
        [str(BAKE_ENV), "--json"], env=env, check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise SystemExit(f"aic-bake-env.sh --json failed:\n{result.stderr}")
    return json.loads(result.stdout)


def build_manifest(variant: str, values: dict[str, str], build_image: str | None, allow_unpinned: bool) -> dict:
    variable = BUILD_IMAGE_VARIABLES[variant]
    image = build_image or values.get(variable, "")
    if not image:
        raise SystemExit(f"no build image: {variable} is empty in docker/docker-bake.hcl; pass --build-image")
    if "@sha256:" not in image and not allow_unpinned:
        raise SystemExit(f"build image {image!r} is not pinned by digest; pass --allow-unpinned to use it anyway")
    if variant == "rocm" and not values.get("ROCM_ARCH"):
        raise SystemExit("variant rocm needs an arch list: pass --rocm-arch or set ROCM_ARCH")
    return {"schema": SCHEMA, "variant": variant, "build_images": {variant: image}, "args": values}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--rocm-arch", help="arch list (';', ',' or space separated); default: bake's ROCM_ARCH")
    parser.add_argument("--build-image", help="override the pinned build image")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build_manifest(args.variant, bake_values(args.rocm_arch), args.build_image, args.allow_unpinned)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}: variant {args.variant}, build image {manifest['build_images'][args.variant]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
