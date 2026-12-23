# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import artifact_store  # noqa: E402
import configure_artifact_builds  # noqa: E402
from aic_projects import VARIANTS  # noqa: E402

STORE = "ghcr.io/rocm/rocm-aic/aic-artifacts"
FPS = {name: f"{i:x}" * 64 for i, name in enumerate(VARIANTS["rocm"], start=1)}


class FakeStore:
    """Holds refs; `pull` writes a marker file per ref."""

    def __init__(self, refs: set[str]) -> None:
        self.refs = set(refs)
        self.pulled: list[str] = []
        self.pushed: list[tuple[str, list[str]]] = []

    def has(self, ref: str) -> bool:
        return ref in self.refs

    def pull(self, ref: str, directory: Path) -> None:
        self.pulled.append(ref)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ref.rsplit(":", 1)[1]).touch()

    def push(self, ref: str, directory: Path, names: list[str]) -> bool:
        self.pushed.append((ref, names))
        return True


def stored(ns: str, *projects: str) -> set[str]:
    return {artifact_store.tag(STORE, ns, p, FPS[p]) for p in projects}


class ConfigureTest(unittest.TestCase):
    def run_configure(self, refs: set[str], *, namespace: str = "pr7", reuse: str = "reuse") -> tuple[dict, FakeStore]:
        fake = FakeStore(refs)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest = tmp_path / "build_manifest.json"
            manifest.write_text(json.dumps({
                "schema": 1, "variant": "rocm",
                "build_images": {"rocm": "img@sha256:" + "0" * 64}, "args": {},
            }))
            output = tmp_path / "out"
            with mock.patch.object(configure_artifact_builds, "compute_fingerprints", return_value=dict(FPS)), \
                    mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(tmp_path / "s")}):
                rc = configure_artifact_builds.main(
                    ["--manifest", str(manifest), "--variant", "rocm", "--store", STORE,
                     "--namespace", namespace, "--reuse", reuse, "--reused-dir", str(tmp_path / "reused")],
                    store_factory=lambda _: fake,
                )
            self.assertEqual(rc, 0)
            outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
            self.assertEqual(json.loads((tmp_path / "fingerprints.json").read_text()), FPS)
        return {k: (json.loads(v) if k.endswith("matrix") else v) for k, v in outputs.items()}, fake

    def test_all_miss_builds_every_job(self) -> None:
        out, _ = self.run_configure(set())
        self.assertEqual(
            out["base_matrix"],
            [{"job": "triton", "projects": "triton", "tier": 1},
             {"job": "torch", "projects": "torch", "tier": 1},
             {"job": "nixl", "projects": "ucx,nixl", "tier": 1},
             {"job": "amdhip64", "projects": "amdhip64", "tier": 1}],
        )
        self.assertEqual(
            out["stack_matrix"],
            [{"job": "vllm", "projects": "vllm", "tier": 2},
             {"job": "lmcache", "projects": "lmcache", "tier": 2}],
        )
        self.assertEqual(out["build_image"], "img@sha256:" + "0" * 64)

    def test_all_hit_builds_nothing_and_fetches_everything(self) -> None:
        out, fake = self.run_configure(stored("pr7", *VARIANTS["rocm"]))
        self.assertEqual((out["base_matrix"], out["stack_matrix"]), ([], []))
        self.assertEqual(len(fake.pulled), len(VARIANTS["rocm"]))

    def test_only_vllm_missing(self) -> None:
        out, _ = self.run_configure(stored("main", *(p for p in VARIANTS["rocm"] if p != "vllm")))
        self.assertEqual(out["base_matrix"], [])
        self.assertEqual(out["stack_matrix"], [{"job": "vllm", "projects": "vllm", "tier": 2}])

    def test_ucx_hit_nixl_miss_builds_nixl_alone(self) -> None:
        refs = stored("pr7", *(p for p in VARIANTS["rocm"] if p not in {"nixl", "vllm"}))
        out, _ = self.run_configure(refs)
        self.assertEqual(out["base_matrix"], [{"job": "nixl", "projects": "nixl", "tier": 1}])
        self.assertEqual(out["stack_matrix"], [{"job": "vllm", "projects": "vllm", "tier": 2}])

    def test_reuse_off_ignores_hits(self) -> None:
        out, fake = self.run_configure(stored("pr7", *VARIANTS["rocm"]), reuse="off")
        self.assertEqual(len(out["base_matrix"]) + len(out["stack_matrix"]), 6)
        self.assertEqual(fake.pulled, [])

    def test_other_pr_namespace_is_not_read(self) -> None:
        out, fake = self.run_configure(stored("pr8", *VARIANTS["rocm"]) | stored("dev", *VARIANTS["rocm"]))
        self.assertEqual(fake.pulled, [])
        self.assertEqual(len(out["base_matrix"]) + len(out["stack_matrix"]), 6)


class PushTest(unittest.TestCase):
    def test_push_stores_only_complete_projects_in_own_namespace(self) -> None:
        fake = FakeStore(set())
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "torch-2.16-cp312-cp312-linux_x86_64.whl").touch()
            (d / "torchvision-0.29-cp312-cp312-linux_x86_64.whl").touch()
            (d / "triton-3.8-cp312-cp312-linux_x86_64.whl").touch()
            pushed = artifact_store.push_built(fake, STORE, "dev", FPS, ["torch", "triton", "ucx"], d)
        self.assertEqual(pushed, [artifact_store.tag(STORE, "dev", "torch", FPS["torch"]),
                                  artifact_store.tag(STORE, "dev", "triton", FPS["triton"])])
        self.assertEqual(sorted(fake.pushed[0][1]),
                         ["torch-2.16-cp312-cp312-linux_x86_64.whl", "torchvision-0.29-cp312-cp312-linux_x86_64.whl"])

    def test_lookup_order(self) -> None:
        self.assertEqual(artifact_store.lookup_namespaces("pr7"), ["pr7", "main"])
        self.assertEqual(artifact_store.lookup_namespaces("main"), ["main"])


if __name__ == "__main__":
    unittest.main()
