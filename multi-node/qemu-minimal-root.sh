#!/usr/bin/env bash
# Print the qemu-minimal checkout the installed qemu-tool runs from, or
# nothing when there is none.
#
# fleet-devices.yml uses that checkout's ansible roles, which qemu-tool does
# not install.  `uv tool install -e <checkout>/qemu` leaves the package in the
# checkout, so its location is found from qemu-tool's own interpreter.
set -euo pipefail

tool="$(command -v qemu-tool 2>/dev/null)" || exit 0
py="$(sed -n '1s/^#! *//p' "$tool")"
[ -x "${py%% *}" ] || exit 0

$py - <<'EOF' 2>/dev/null || true
import pathlib
import qemu_tool

here = pathlib.Path(qemu_tool.__file__).resolve()
for root in here.parents:
    if (root / "ansible/playbooks/roles/rocjitsu_setup/tasks/firmware.yml").is_file():
        print(root)
        break
EOF
