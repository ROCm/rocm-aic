#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Compare two directories of wheels built from the same pins.

Usage: compare_wheel_sets.py <reference-dir> <candidate-dir>

For every wheel (matched by distribution name) reports differences in:
  - the member list (hash-suffixed names normalised),
  - Requires-Dist / Requires-Python / the wheel tag,
  - per ELF member: DT_NEEDED, DT_SONAME, DT_RUNPATH/RPATH (from `readelf -d`).
Compiled code is expected to differ byte for byte; none of the above is.
Exits 1 on any difference.
"""

import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

_HASH = re.compile(r"[0-9a-f]{8,}")
_DYN = re.compile(r"\((NEEDED|SONAME|RUNPATH|RPATH)\)\s+.*\[(.*)\]")


def dist_name(wheel: Path) -> str:
    return wheel.name.split("-")[0].lower()


def describe(wheel: Path) -> dict[str, object]:
    out: dict[str, object] = {"tag": "-".join(wheel.stem.split("-")[2:])}
    with zipfile.ZipFile(wheel) as zf, tempfile.TemporaryDirectory() as tmp:
        names = zf.namelist()
        out["members"] = sorted({_HASH.sub("H", n) for n in names})
        meta = next(n for n in names if n.endswith(".dist-info/METADATA"))
        lines = zf.read(meta).decode(errors="replace").splitlines()
        out["requires"] = sorted(
            l for l in lines if l.startswith(("Requires-Dist:", "Requires-Python:"))
        )
        elf: dict[str, list[str]] = {}
        for name in names:
            with zf.open(name) as fh:
                if fh.read(4) != b"\x7fELF":
                    continue
            path = Path(zf.extract(name, tmp))
            dyn = subprocess.run(
                ["readelf", "-d", str(path)], capture_output=True, text=True
            ).stdout
            elf[_HASH.sub("H", name)] = sorted(
                f"{kind}={_HASH.sub('H', value)}" for kind, value in _DYN.findall(dyn)
            )
            path.unlink()
        out["elf"] = elf
    return out


def main(argv: list[str]) -> int:
    ref_dir, cand_dir = Path(argv[0]), Path(argv[1])
    ref = {dist_name(p): p for p in sorted(ref_dir.glob("*.whl"))}
    cand = {dist_name(p): p for p in sorted(cand_dir.glob("*.whl"))}
    failed = False
    for only, side in ((ref.keys() - cand.keys(), "reference"), (cand.keys() - ref.keys(), "candidate")):
        if only:
            failed = True
            print(f"only in {side}: {sorted(only)}")
    for name in sorted(ref.keys() & cand.keys()):
        a, b = describe(ref[name]), describe(cand[name])
        diffs = []
        for key in ("tag", "requires"):
            if a[key] != b[key]:
                diffs.append(f"  {key}: {a[key]} != {b[key]}")
        for key in ("members",):
            gone, new = set(a[key]) - set(b[key]), set(b[key]) - set(a[key])
            if gone or new:
                diffs.append(f"  members: -{len(gone)} +{len(new)} e.g. {sorted(gone)[:5]} / {sorted(new)[:5]}")
        for member in sorted(set(a["elf"]) & set(b["elf"])):
            if a["elf"][member] != b["elf"][member]:
                diffs.append(f"  elf {member}: {a['elf'][member]} != {b['elf'][member]}")
        print(f"{name}: {'DIFFERENT' if diffs else 'same'} ({len(a['members'])} members, {len(a['elf'])} ELF)")
        print("\n".join(diffs), end="\n" if diffs else "")
        failed = failed or bool(diffs)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
