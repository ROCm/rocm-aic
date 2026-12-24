# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""tools/check-wheel-arch.py reads the gfx targets of a wheel's offload bundles."""

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "check-wheel-arch.py"
_spec = importlib.util.spec_from_file_location("check_wheel_arch", _TOOL)
check_wheel_arch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_wheel_arch)


def make_wheel(directory: Path, name: str, payload: bytes) -> str:
    path = directory / name
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("pkg/_C.so", payload)
    return str(path)


class WheelTargetsTest(unittest.TestCase):
    def test_reads_every_cdna_and_rdna_target(self) -> None:
        targets = ("gfx90a", "gfx942", "gfx950", "gfx1250", "gfx1151", "gfx1201")
        payload = b"\0".join(b"__CLANG_OFFLOAD_BUNDLE__hipv4-amdgcn-amd-amdhsa--" + t.encode() for t in targets)
        with tempfile.TemporaryDirectory() as tmp:
            wheel = make_wheel(Path(tmp), "a-1-py3-none-any.whl", payload)
            self.assertEqual(check_wheel_arch.wheel_targets(wheel), set(targets))

    def test_feature_suffix_is_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = make_wheel(Path(tmp), "a-1-py3-none-any.whl", b"hipv4-amdgcn-amd-amdhsa--gfx90a:xnack-\0")
            self.assertEqual(check_wheel_arch.wheel_targets(wheel), {"gfx90a"})

    def test_a_bare_target_name_is_not_device_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = make_wheel(Path(tmp), "a-1-py3-none-any.whl", b"llvm target table gfx90a gfx1250\0")
            self.assertEqual(check_wheel_arch.wheel_targets(wheel), set())

    def test_expect_gfx90a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wheel = make_wheel(Path(tmp), "a-1-py3-none-any.whl", b"hipv4-amdgcn-amd-amdhsa--gfx90a\0")
            self.assertEqual(check_wheel_arch.main([wheel, "--expect", "gfx90a"]), 0)
            self.assertEqual(check_wheel_arch.main([wheel, "--expect", "gfx942"]), 1)


if __name__ == "__main__":
    unittest.main()
