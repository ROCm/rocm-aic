# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
"""GitHub Actions workflow commands: step outputs and the step summary.

Same names and behaviour as ROCm/TheRock's
build_tools/github_actions/github_actions_api.py, stdlib only.  Outside a
workflow (the variables unset) each call logs what it would have written.
"""

import json
import os
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def gha_set_output(values: Mapping[str, str | Path]) -> None:
    """Append each value to $GITHUB_OUTPUT; multi-line values use the heredoc form."""
    _log(f"Setting github output:\n{json.dumps({k: str(v) for k, v in values.items()}, indent=2)}")
    path = os.getenv("GITHUB_OUTPUT")
    if not path:
        _log("  GITHUB_OUTPUT is not set; not writing outputs")
        return
    with open(path, "a", encoding="utf-8") as f:
        for key, value in values.items():
            text = str(value)
            if "\n" in text:
                delimiter = f"EOF_{uuid.uuid4().hex}"
                f.write(f"{key}<<{delimiter}\n{text}\n{delimiter}\n")
            else:
                f.write(f"{key}={text}\n")


def gha_append_step_summary(markdown: str) -> None:
    """Append markdown to $GITHUB_STEP_SUMMARY."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        _log(f"GITHUB_STEP_SUMMARY is not set; summary:\n{markdown}")
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(markdown.rstrip("\n") + "\n")
