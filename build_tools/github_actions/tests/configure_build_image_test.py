# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import configure_build_image  # noqa: E402

IMAGE = "ghcr.io/rocm/rocm-aic/aic_build_ubuntu26_04"


class ImageTagTest(unittest.TestCase):
    def test_main_is_latest(self) -> None:
        self.assertEqual(configure_build_image.image_tag("main"), "latest")

    def test_stage_branch(self) -> None:
        self.assertEqual(configure_build_image.image_tag("stage/docker/aic-build"), "stage-aic-build")

    def test_user_branch(self) -> None:
        self.assertEqual(configure_build_image.image_tag("users/x/y"), "users-x-y")

    def test_unsafe_characters_and_length(self) -> None:
        self.assertEqual(configure_build_image.image_tag("-a+b"), "a-b")
        self.assertEqual(len(configure_build_image.image_tag("x" * 300)), 128)

    def test_empty_ref_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            configure_build_image.image_tag("")


class MainTest(unittest.TestCase):
    def test_writes_the_tag_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            old = os.environ.get("GITHUB_OUTPUT")
            os.environ["GITHUB_OUTPUT"] = str(output)
            try:
                rc = configure_build_image.main(["--ref-name", "main", "--image", IMAGE])
            finally:
                if old is None:
                    del os.environ["GITHUB_OUTPUT"]
                else:
                    os.environ["GITHUB_OUTPUT"] = old
            self.assertEqual(rc, 0)
            self.assertEqual(output.read_text(), f"tag={IMAGE}:latest\n")


if __name__ == "__main__":
    unittest.main()
