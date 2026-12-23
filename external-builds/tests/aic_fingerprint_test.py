# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Which changes rebuild which projects."""

import copy
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_EXTERNAL_BUILDS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_EXTERNAL_BUILDS))

from aic_fingerprint import COMMON_FILES, compute_fingerprints
from aic_projects import PROJECTS, VARIANTS, job_tier, module_path

REPO_ROOT = Path(os.environ.get("AIC_REPO_ROOT", _EXTERNAL_BUILDS.parent))

MANIFEST = {
    "build_images": {
        "rocm": "ghcr.io/rocm/rocm-aic/aic_build_ubuntu26_04@sha256:" + "a" * 64,
        "emulate": "python:3.12-bookworm@sha256:" + "b" * 64,
        "emulate_image": "python:3.14-bookworm@sha256:" + "c" * 64,
    },
    "args": {
        arg: f"value-of-{arg}" for p in PROJECTS.values() for arg in p.args
    },
}

ROCM = set(VARIANTS["rocm"])


class FingerprintTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        for rel in ("patches", "docker/scripts", "docker/lmcache", "docker/base"):
            shutil.copytree(REPO_ROOT / rel, self.root / rel)
        shutil.copytree(_EXTERNAL_BUILDS, self.root / "external-builds")
        # The registry may be ahead of the ports while the series is in flight.
        for rel in (*COMMON_FILES, *(module_path(p).as_posix() for p in PROJECTS.values())):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).touch()
        self.base = compute_fingerprints(MANIFEST, self.root)

    def changed(self, manifest=MANIFEST) -> set[str]:
        after = compute_fingerprints(manifest, self.root)
        return {name for name in after if after[name] != self.base[name]}

    def with_arg(self, name: str, value: str) -> dict:
        manifest = copy.deepcopy(MANIFEST)
        manifest["args"][name] = value
        return manifest

    def test_is_deterministic_and_covers_every_project(self):
        self.assertEqual(self.changed(), set())
        self.assertEqual(set(self.base), set(PROJECTS))

    def test_vllm_pin_rebuilds_only_the_vllm_family(self):
        self.assertEqual(
            self.changed(self.with_arg("VLLM_REF", "v9")),
            {"vllm", "emulate", "emulate_image"},
        )

    def test_torch_pin_rebuilds_torch_and_its_dependents(self):
        self.assertEqual(
            self.changed(self.with_arg("PYTORCH_REF", "0" * 40)),
            {"torch", "vllm", "lmcache"},
        )

    def test_arch_list_leaves_arch_independent_projects_alone(self):
        self.assertEqual(
            self.changed(self.with_arg("ROCM_ARCH", "gfx950")) & ROCM,
            ROCM - {"ucx", "amdhip64"} - {"nixl"},
        )

    def test_nixl_patch_rebuilds_nixl_and_vllm_but_not_ucx(self):
        patch = next((self.root / "patches/nixl").glob("*.patch"))
        patch.write_bytes(patch.read_bytes() + b"\n")
        self.assertEqual(self.changed(), {"nixl", "vllm"})

    def test_new_patch_file_is_an_input(self):
        (self.root / "patches/pytorch/99-new.patch").write_text("x\n")
        self.assertEqual(self.changed(), {"torch", "vllm", "lmcache"})

    def test_build_image_rebuilds_everything_built_in_it(self):
        manifest = copy.deepcopy(MANIFEST)
        manifest["build_images"]["rocm"] = "other@sha256:" + "d" * 64
        self.assertEqual(self.changed(manifest), ROCM)

    def test_common_script_rebuilds_everything(self):
        (self.root / COMMON_FILES[0]).write_text("# changed\n")
        self.assertEqual(self.changed(), set(PROJECTS))

    def test_missing_declared_file_is_an_error(self):
        (self.root / "docker/base/nixl_rocm_shim.py").unlink()
        with self.assertRaises(FileNotFoundError):
            compute_fingerprints(MANIFEST, self.root)

    def test_a_variant_needs_only_its_own_build_image(self):
        manifest = copy.deepcopy(MANIFEST)
        del manifest["build_images"]["emulate"], manifest["build_images"]["emulate_image"]
        self.assertEqual(set(compute_fingerprints(manifest, self.root)), ROCM)


class RegistryTest(unittest.TestCase):
    def test_build_jobs_is_not_an_input(self):
        for project in PROJECTS.values():
            self.assertNotIn("BUILD_JOBS", project.args, project.name)

    def test_deps_exist_and_stay_inside_the_variant(self):
        for variant, names in VARIANTS.items():
            for name in names:
                self.assertLessEqual(set(PROJECTS[name].deps), set(names), (variant, name))

    def test_job_tiers(self):
        tiers = {job: job_tier(job) for job in {p.job for p in PROJECTS.values()}}
        self.assertEqual(
            tiers,
            {"triton": 1, "torch": 1, "nixl": 1, "amdhip64": 1, "vllm": 2,
             "lmcache": 2, "emulate": 1, "emulate_image": 1},
        )

    def test_a_job_lists_a_dependency_before_its_dependent(self):
        order = list(PROJECTS)
        for project in PROJECTS.values():
            for dep in project.deps:
                self.assertLess(order.index(dep), order.index(project.name))


if __name__ == "__main__":
    unittest.main()
