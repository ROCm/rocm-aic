# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Until the Dockerfiles stop compiling, every compile stage exists twice: in
its Dockerfile and in the external-builds/ script ported from it.  This test
fails when a stage's text changes, so the change gets ported too.

PORTED_FROM.json lists each ported stage with the sha256 of its text: the
lines from its `FROM ... AS <stage>` up to the next `FROM`, less the comments
and blank lines just above that next `FROM`.
"""

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

_EXTERNAL_BUILDS = Path(__file__).resolve().parents[1]
_REPO = _EXTERNAL_BUILDS.parent
_PORTED_FROM = _EXTERNAL_BUILDS / "PORTED_FROM.json"
_FROM = re.compile(r"^FROM\s", re.IGNORECASE)


def stage_text(dockerfile: Path, stage: str) -> str:
    """The lines of `stage`, from its FROM line up to the next FROM."""
    header = re.compile(rf"^FROM\s+\S+\s+AS\s+{re.escape(stage)}\s*$", re.IGNORECASE)
    lines = dockerfile.read_text(encoding="utf-8").splitlines(keepends=True)
    for start, line in enumerate(lines):
        if header.match(line):
            end = next((i for i in range(start + 1, len(lines)) if _FROM.match(lines[i])), len(lines))
            # Comments and blank lines just above the next FROM describe it.
            while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
                end -= 1
            return "".join(lines[start:end])
    raise LookupError(f"{dockerfile}: no stage {stage!r}")


def stage_digest(dockerfile: Path, stage: str) -> str:
    return hashlib.sha256(stage_text(dockerfile, stage).encode("utf-8")).hexdigest()


class StageTextTest(unittest.TestCase):
    def test_stage_runs_to_the_next_from(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "Dockerfile"
            f.write_text("ARG X\nFROM a AS one\nRUN 1\n\n# two\nFROM one AS two\nRUN 2\n", encoding="utf-8")
            self.assertEqual(stage_text(f, "one"), "FROM a AS one\nRUN 1\n")
            self.assertEqual(stage_text(f, "two"), "FROM one AS two\nRUN 2\n")
            with self.assertRaises(LookupError):
                stage_text(Path(f), "three")


class PortedFromTest(unittest.TestCase):
    def test_ported_stages_are_unchanged(self) -> None:
        entries = json.loads(_PORTED_FROM.read_text(encoding="utf-8"))["stages"]
        stale = []
        for e in entries:
            for target in e["ported_to"]:
                self.assertTrue((_REPO / target).is_file(), f"PORTED_FROM.json: {target} does not exist")
            actual = stage_digest(_REPO / e["dockerfile"], e["stage"])
            if actual != e["sha256"]:
                stale.append(
                    f"{e['dockerfile']} stage {e['stage']} changed: port the change to "
                    f"{', '.join(e['ported_to'])}, then set its sha256 in "
                    f"external-builds/PORTED_FROM.json to {actual}"
                )
        self.assertEqual(stale, [], "\n".join(stale))


if __name__ == "__main__":
    unittest.main()
