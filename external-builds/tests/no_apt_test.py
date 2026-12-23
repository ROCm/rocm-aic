# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""System packages belong in the build image (docker/build-image/), never in a build script."""

import unittest
from pathlib import Path

_EXTERNAL_BUILDS = Path(__file__).resolve().parents[1]


class NoAptTest(unittest.TestCase):
    def test_no_apt_get_in_external_builds(self) -> None:
        word = "apt" + "-get"  # spelled so this file does not match itself
        offenders = [
            str(p.relative_to(_EXTERNAL_BUILDS))
            for p in sorted(_EXTERNAL_BUILDS.rglob("*"))
            if p.is_file() and p.suffix in {".py", ".sh", ".md"} and word in p.read_text(encoding="utf-8")
        ]
        self.assertEqual(offenders, [], "add the package to docker/build-image/install_build_deps.sh")


if __name__ == "__main__":
    unittest.main()
