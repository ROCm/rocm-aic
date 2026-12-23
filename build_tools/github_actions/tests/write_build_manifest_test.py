# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "build_tools" / "write_build_manifest.py"
sys.path.insert(0, str(REPO_ROOT / "external-builds"))

from aic_projects import PROJECTS, VARIANTS  # noqa: E402

PINNED = "ghcr.io/rocm/rocm-aic/aic_build_ubuntu26_04@sha256:" + "0" * 64


def _have_buildx() -> bool:
    try:
        return subprocess.run(["docker", "buildx", "version"], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


def _run(*args: str) -> tuple[subprocess.CompletedProcess[str], dict | None]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "m.json"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *args, "--output", str(out)],
            capture_output=True, text=True, check=False,
        )
        return result, json.loads(out.read_text()) if out.exists() else None


@unittest.skipUnless(_have_buildx(), "docker buildx is not available")
class WriteBuildManifestTest(unittest.TestCase):
    def test_rocm_manifest_holds_every_registry_arg(self) -> None:
        result, manifest = _run("--variant", "rocm", "--rocm-arch", "gfx942;gfx950", "--build-image", PINNED)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["build_images"], {"rocm": PINNED})
        self.assertEqual(manifest["args"]["ROCM_ARCH"], "gfx942;gfx950")
        needed = {arg for name in VARIANTS["rocm"] for arg in PROJECTS[name].args}
        self.assertEqual(sorted(needed - set(manifest["args"])), [])

    def test_emulate_manifest_uses_the_pinned_python_image(self) -> None:
        result, manifest = _run("--variant", "emulate")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("@sha256:", manifest["build_images"]["emulate"])
        self.assertEqual(manifest["build_images"]["emulate"], manifest["args"]["AIC_EMULATE_WHEELS_IMAGE"])

    def test_unpinned_image_is_refused(self) -> None:
        result, manifest = _run("--variant", "rocm", "--rocm-arch", "gfx950", "--build-image", "aic-build:local")
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNone(manifest)
        self.assertIn("not pinned", result.stderr)
        result, manifest = _run(
            "--variant", "rocm", "--rocm-arch", "gfx950", "--build-image", "aic-build:local", "--allow-unpinned"
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
