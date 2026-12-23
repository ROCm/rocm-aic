#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Name the tag rocm-aic-publish-build-image.yml pushes the build image to.

The tag follows ROCm/TheRock's publish_dockerfile.yml:

  main                  -> <image>:latest
  stage/docker/<name>   -> <image>:stage-<name>
  any other branch      -> <image>:<branch with '/' replaced by '-'>

Consumers never use the tag: they pin the digest the workflow prints
(AIC_BUILD_IMAGE in docker/docker-bake.hcl).  The build args come from bake,
like every other rocm-aic image.

Usage:
  configure_build_image.py --ref-name <branch> --image ghcr.io/rocm/rocm-aic/aic_build_ubuntu26_04

Sets step output `tag`.
"""

import argparse
import re
import sys

from github_actions_api import gha_set_output

_TAG_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


def image_tag(ref_name: str) -> str:
    """The tag (without the image name) a push of `ref_name` publishes."""
    if not ref_name:
        raise ValueError("empty ref name")
    if ref_name == "main":
        return "latest"
    if ref_name.startswith("stage/docker/"):
        tag = "stage-" + ref_name.removeprefix("stage/docker/")
    else:
        tag = ref_name
    tag = _TAG_UNSAFE.sub("-", tag)
    # An OCI tag is at most 128 characters and cannot start with '.' or '-'.
    return tag.lstrip(".-")[:128]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref-name", required=True, help="branch the workflow runs on")
    parser.add_argument("--image", required=True, help="image name without a tag")
    args = parser.parse_args(argv)
    gha_set_output({"tag": f"{args.image}:{image_tag(args.ref_name)}"})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
