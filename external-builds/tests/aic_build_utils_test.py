# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

_EXTERNAL_BUILDS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_EXTERNAL_BUILDS))

from aic_build_utils import BuildContext, apply_patches, make_tarball, run, strip_tree  # noqa: E402
from aic_projects import PROJECTS  # noqa: E402

REPO_ROOT = _EXTERNAL_BUILDS.parent


def context(name: str, tmp: Path) -> BuildContext:
    project = PROJECTS[name]
    return BuildContext(
        manifest={"args": {arg: f"v-{arg}" for arg in project.args}},
        project=project,
        repo_root=REPO_ROOT,
        checkout_dir=tmp / "src" / name,
        deps_dir=tmp / "deps",
        output_dir=tmp / "out",
        jobs=1,
    )


class BuildContextTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "deps").mkdir()
        (self.tmp / "out").mkdir()

    def test_undeclared_arg_is_refused(self) -> None:
        ctx = context("triton", self.tmp)
        self.assertEqual(ctx.arg("TRITON_REF"), "v-TRITON_REF")
        with self.assertRaises(KeyError):
            ctx.arg("PYTORCH_REF")

    def test_undeclared_context_file_is_refused(self) -> None:
        ctx = context("torch", self.tmp)
        with self.assertRaises(ValueError):
            ctx.context_file("patches/vllm/01-anything.patch")
        with self.assertRaises(ValueError):
            ctx.context_glob("patches/vllm/*.patch")
        self.assertIsInstance(ctx.context_glob("patches/pytorch/*.patch"), list)

    def test_dep_needs_exactly_one_match(self) -> None:
        ctx = context("vllm", self.tmp)
        with self.assertRaises(FileNotFoundError):
            ctx.dep("torch-*.whl")
        (self.tmp / "deps" / "torch-1-x.whl").touch()
        self.assertEqual(ctx.dep("torch-*.whl").name, "torch-1-x.whl")
        (self.tmp / "out" / "torch-2-x.whl").touch()
        with self.assertRaises(FileNotFoundError):
            ctx.dep("torch-*.whl")

    def test_same_dir_for_deps_and_outputs_counts_once(self) -> None:
        ctx = context("vllm", self.tmp)
        ctx.output_dir = ctx.deps_dir
        (self.tmp / "deps" / "torch-1-x.whl").touch()
        self.assertEqual(ctx.dep("torch-*.whl").name, "torch-1-x.whl")

    def test_rocm_arch_is_a_list(self) -> None:
        ctx = context("torch", self.tmp)
        ctx.manifest["args"]["ROCM_ARCH"] = "gfx942;gfx950"
        self.assertEqual(ctx.rocm_arch, ["gfx942", "gfx950"])


class MakeTarballTest(unittest.TestCase):
    def test_links_modes_and_owner_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            lib = root / "opt" / "x" / "lib"
            lib.mkdir(parents=True)
            (lib / "lib.so.1.2").write_bytes(b"\x7fELF")
            os.symlink("lib.so.1.2", lib / "lib.so.1")
            os.symlink("lib.so.1", lib / "lib.so")
            tool = root / "opt" / "x" / "bin" / "tool"
            tool.parent.mkdir()
            tool.write_text("#!/bin/sh\n")
            tool.chmod(0o755)
            out = Path(tmp) / "aic-x.tar.gz"
            make_tarball(out, root, ["opt/x"])
            with tarfile.open(out) as tar:
                members = {m.name: m for m in tar.getmembers()}
            self.assertEqual(members["opt/x/lib/lib.so"].linkname, "lib.so.1")
            self.assertEqual(members["opt/x/lib/lib.so.1"].linkname, "lib.so.1.2")
            self.assertEqual(members["opt/x/bin/tool"].mode & 0o777, 0o755)
            self.assertTrue(all(m.uid == 0 and m.gid == 0 and m.uname == "" for m in members.values()))

    def test_missing_member_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                make_tarball(Path(tmp) / "a.tar.gz", Path(tmp), ["nope"])


@unittest.skipUnless(shutil.which("git"), "git is not available")
class ApplyPatchesTest(unittest.TestCase):
    def test_stops_at_and_names_the_failing_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            (repo / "f.txt").write_text("a\n")
            good = Path(tmp) / "01-good.patch"
            good.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\n+b\n")
            bad = Path(tmp) / "02-bad.patch"
            bad.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-zzz\n+c\n")
            never = Path(tmp) / "03-never.patch"
            never.write_text("--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-b\n+d\n")
            with self.assertRaisesRegex(RuntimeError, "02-bad.patch"):
                apply_patches(repo, [good, bad, never], tool="git-apply")
            self.assertEqual((repo / "f.txt").read_text(), "b\n")


class RunTest(unittest.TestCase):
    def test_env_is_added_and_unset_is_removed(self) -> None:
        probe = [sys.executable, "-c", "import os; print(os.environ.get('A'), os.environ.get('B'))"]
        old = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(old)))
        os.environ["B"] = "inherited"
        self.assertEqual(run(probe, env={"A": "1"}, capture=True), "1 inherited\n")
        self.assertEqual(run(probe, env={"A": "1", "B": "2"}, unset=("B",), capture=True), "1 None\n")
        self.assertEqual(os.environ["B"], "inherited")


class StripTreeTest(unittest.TestCase):
    def test_strips_libraries_and_executables_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            (root / "lib").mkdir(parents=True)
            for name in ("lib/a.so", "lib/b.so.1.2", "lib/c.txt", "lib/d.a"):
                (root / name).write_text("x")
            (root / "tool").write_text("x")
            (root / "tool").chmod(0o755)
            (root / "user-x").write_text("x")
            (root / "user-x").chmod(0o744)  # -perm -111 needs every x bit
            (root / "lib/link.so").symlink_to("a.so")
            log = Path(tmp) / "log"
            strip = Path(tmp) / "strip"
            strip.write_text(f'#!/bin/sh\necho "${{2#{root}/}}" >> {log}\nexit 1\n')
            strip.chmod(0o755)
            strip_tree(root, strip)  # a failing strip is ignored
            self.assertEqual(sorted(log.read_text().split()), ["lib/a.so", "lib/b.so.1.2", "tool"])


if __name__ == "__main__":
    unittest.main()
