#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Fetch and patch the sources of rocm-aic's source-built projects.

Counterpart of ROCm/TheRock's external-builds/pytorch/pytorch_torch_repo.py
`checkout`, for every project at once:

  aic_repos.py checkout --manifest FILE --projects a,b --checkout-dir DIR

Each project's sources land in DIR/<project>/, cloned at the refs the manifest
pins and patched from the repo's patches/ tree.  Nothing is compiled.
"""

import sys

from build_prod_wheels import parser


def main(argv: list[str]) -> int:
    args = parser(prog_checkout_only=True).parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
