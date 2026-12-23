# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Build images are pinned in docker/docker-bake.hcl and reach the workflows
through the setup job; a workflow that names one itself bypasses the pin."""

import re
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_WORKFLOWS = _REPO / ".github" / "workflows"
# The publisher names the image it pushes; nothing else may.
_PUBLISHER = "rocm-aic-publish-build-image.yml"
_BUILD_IMAGE = re.compile(r"aic_build_ubuntu|aic-build:")


class PinnedBuildImagesTest(unittest.TestCase):
    def test_no_workflow_names_a_build_image(self) -> None:
        offenders = [
            f"{path.name}:{n}"
            for path in sorted(_WORKFLOWS.glob("*.yml"))
            if path.name != _PUBLISHER
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if _BUILD_IMAGE.search(line)
        ]
        self.assertEqual(offenders, [], "use the setup job's build_image output (pinned in docker/docker-bake.hcl)")


if __name__ == "__main__":
    unittest.main()
