# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

_EXTERNAL_BUILDS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_EXTERNAL_BUILDS))

from aic_projects import PROJECTS, VARIANTS  # noqa: E402
import check_artifact_set  # noqa: E402
from check_artifact_set import problems_in  # noqa: E402

MANIFEST = {"variant": "rocm", "args": {"ROCM_ARCH": "gfx950"}}
ROCM_SET = (
    "triton-3.8.0-cp312-cp312-linux_x86_64.whl",
    "torch-2.16.0-cp312-cp312-linux_x86_64.whl",
    "torchvision-0.29.2-cp312-cp312-linux_x86_64.whl",
    "aic-ucx.tar.gz",
    "nixl_rocm-1.6.0-cp312-cp312-linux_x86_64.whl",
    "aic-nixl.tar.gz",
    "aic-amdhip64.tar.gz",
    "vllm-0.35.0+rocm-cp312-cp312-linux_x86_64.whl",
    "amd_aiter-0.1.32-cp312-cp312-linux_x86_64.whl",
    "llm_emu-0.1-py3-none-any.whl",
    "aic-vllm-extras.tar.gz",
    "lmcache-0.5.9-cp312-cp312-linux_x86_64.whl",
    "build_manifest.json",
    "fingerprints.json",
)


class CheckArtifactSetTest(unittest.TestCase):
    def check(self, names: list[str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            for name in names:
                (Path(tmp) / name).touch()
            projects = [PROJECTS[n] for n in VARIANTS["rocm"]]
            return problems_in(Path(tmp), MANIFEST, projects, check_arch=False)

    def test_complete_set_passes_with_and_without_flash_attn(self) -> None:
        self.assertEqual(self.check(list(ROCM_SET)), [])
        self.assertEqual(self.check([*ROCM_SET, "flash_attn-2.8-cp312-cp312-linux_x86_64.whl"]), [])

    def test_missing_output_is_named(self) -> None:
        problems = self.check([n for n in ROCM_SET if not n.startswith("aic-ucx")])
        self.assertEqual(problems, ["ucx: missing aic-ucx.tar.gz"])

    def test_duplicate_is_named(self) -> None:
        problems = self.check([*ROCM_SET, "torch-2.16.1-cp312-cp312-linux_x86_64.whl"])
        self.assertEqual(len(problems), 1)
        self.assertIn("2 files match torch-*.whl", problems[0])

    def test_stray_file_is_named(self) -> None:
        self.assertEqual(self.check([*ROCM_SET, "notes.txt"]), ["stray file: notes.txt"])


class ArchProblemsTest(unittest.TestCase):
    """Runs the real tools/check-wheel-arch.py on wheels with offload-bundle IDs."""

    def problems(self, vllm_targets: tuple[str, ...]) -> list[str]:
        def wheel(directory: Path, name: str, targets: tuple[str, ...]) -> None:
            with zipfile.ZipFile(directory / name, "w") as zf:
                zf.writestr("pkg/_C.so", b"\0".join(b"hipv4-amdgcn-amd-amdhsa--" + t.encode() for t in targets))

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            wheel(d, "vllm-0.35.0+rocm-cp312-cp312-linux_x86_64.whl", vllm_targets)
            wheel(d, "flash_attn-2.8-cp312-cp312-linux_x86_64.whl", ("gfx942", "gfx950"))
            manifest = {"variant": "rocm", "args": {"ROCM_ARCH": "gfx942;gfx950;gfx1250"}}
            return check_artifact_set.arch_problems(d, manifest, [PROJECTS["vllm"]])

    def test_flash_attn_is_checked_for_gfx9_archs_only(self) -> None:
        self.assertEqual(self.problems(("gfx942", "gfx950", "gfx1250")), [])

    def test_known_omissions(self) -> None:
        self.assertFalse(check_artifact_set.built_for("flash_attn-2.8-cp312-cp312-linux_x86_64.whl", "gfx1250"))
        self.assertTrue(check_artifact_set.built_for("flash_attn-2.8-cp312-cp312-linux_x86_64.whl", "gfx90a"))
        self.assertFalse(check_artifact_set.built_for("amd_aiter-0.1-cp312-cp312-linux_x86_64.whl", "gfx90a"))
        self.assertTrue(check_artifact_set.built_for("amd_aiter-0.1-cp312-cp312-linux_x86_64.whl", "gfx942"))
        self.assertTrue(check_artifact_set.built_for("vllm-0.35.0-cp312-cp312-linux_x86_64.whl", "gfx90a"))

    def test_missing_arch_is_named(self) -> None:
        self.assertEqual(
            self.problems(("gfx942", "gfx950")),
            ["a wheel lacks device code for gfx1250 (tools/check-wheel-arch.py above)"],
        )


class ArchCheckScopeTest(unittest.TestCase):
    """The device-code check needs the whole set: a job's subset (triton
    alone) has no wheel check-wheel-arch.py can see code in."""

    def run_main(self, names: list[str], projects: str | None) -> list[bool]:
        calls: list[bool] = []
        real = check_artifact_set.problems_in

        def spy(directory, manifest, projects_, check_arch):
            calls.append(check_arch)
            return real(directory, manifest, projects_, check_arch=False)

        with tempfile.TemporaryDirectory() as tmp:
            for name in names:
                (Path(tmp) / name).touch()
            manifest = Path(tmp) / "build_manifest.json"
            manifest.write_text(json.dumps(MANIFEST))
            with mock.patch.object(check_artifact_set, "problems_in", spy):
                argv = [tmp, "--manifest", str(manifest), *(["--projects", projects] if projects else [])]
                self.assertEqual(check_artifact_set.main(argv), 0)
        return calls

    def test_subset_skips_the_arch_check(self) -> None:
        self.assertEqual(self.run_main(["triton-3.8.0-cp312-cp312-linux_x86_64.whl"], "triton"), [False])

    def test_whole_variant_runs_it(self) -> None:
        self.assertEqual(self.run_main(list(ROCM_SET), None), [True])


if __name__ == "__main__":
    unittest.main()
