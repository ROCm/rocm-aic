#!/bin/bash
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Emit make assignments for every build variable whose authoritative default
# lives in docker/docker-bake.hcl, so the Makefile carries no second copy of a
# pin and cannot drift from the file the build actually reads.
#
# One `docker buildx bake --print` resolves all of them; overrides work exactly
# as they do for a direct bake invocation, because bake reads variables from the
# environment:
#
#   ROCM_VERSION=8.7.6 aic-bake-vars.sh   # every emitted value reflects it
#
# Output is make syntax on stdout, ending with `AIC_BAKE_OK := 1` -- the
# Makefile tests that variable to tell a successful resolve from a failed one:
#
#   $(eval $(shell docker/scripts/aic-bake-vars.sh 2>/dev/null))
#
# Exits non-zero with a diagnostic on stderr if the HCL is unreadable or bake
# cannot resolve it.  `make check-bake` re-runs it for exactly that message.
#
# Usage:  aic-bake-vars.sh
set -Eeuo pipefail
# errexit exits without saying where; report it.  Only the line number and
# function call stack are printed, never the command text, which can carry
# secret values.
_on_err() {
  # set -E carries this trap into $(...), where errexit is off.
  [[ $- == *e* ]] || return 0
  # || : so a failed write cannot replace the exit status.
  printf '%s: command failed (exit %s, pipeline status %s) at line %s%s\n' \
    "${0##*/}" "$1" "$2" "$3" "${4:+ in ${4// / <- }}" >&2 || :
}
trap '_on_err "$?" "${PIPESTATUS[*]}" "$LINENO" "${FUNCNAME[*]-}"' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BAKE_FILE="${REPO_ROOT}/docker/docker-bake.hcl"

[[ -r "${BAKE_FILE}" ]] || {
  echo "aic-bake-vars: cannot read ${BAKE_FILE}" >&2
  echo "aic-bake-vars: it is the source of truth for every version pin; the" >&2
  echo "               build cannot proceed without it." >&2
  exit 1
}

# VERSION owns AIC_VERSION; forward it so a bumped VERSION is reflected without
# editing the HCL default.  An explicit AIC_VERSION in the environment wins.
if [[ -z "${AIC_VERSION:-}" && -r "${REPO_ROOT}/VERSION" ]]; then
  AIC_VERSION="$(<"${REPO_ROOT}/VERSION")"
  export AIC_VERSION
fi

# Every target that carries a value the Makefile needs.  Keep this list in sync
# with the extraction below, not with the bake groups: `default` does not
# include kvbench, whose pins the Makefile also exports to compose.
TARGETS=(base vllm lmcache kvbench nvme-exporter rdma-exporter)

# Keep bake's stderr off stdout, but show it on failure: it is the only clue
# when buildx is missing or the HCL does not parse.
bake_err="$(mktemp)"
trap 'rm -f "${bake_err}"' EXIT
if ! bake_json="$(docker buildx bake -f "${BAKE_FILE}" "${TARGETS[@]}" --print 2>"${bake_err}")"; then
  echo "aic-bake-vars: docker buildx bake --print failed:" >&2
  cat "${bake_err}" >&2
  exit 1
fi

python3 -c '
import json, sys

d = json.load(sys.stdin)["target"]

def arg(target, name):
    try:
        return d[target]["args"][name]
    except KeyError:
        sys.exit("aic-bake-vars: %s not found in bake target %s" % (name, target))

def tag(target):
    try:
        return d[target]["tags"][0].split(":", 1)[1]
    except (KeyError, IndexError):
        sys.exit("aic-bake-vars: bake target %s has no tag" % target)

out = {
    # The image tag every aic-* image carries.  Derived in the HCL, which is
    # also what docker/scripts/aic-image-tag.sh reports.
    "IMAGE_TAG":              tag("base"),
    "ROCM_VERSION":           arg("base", "ROCM_VERSION"),
    "LMCACHE_REF":            arg("lmcache", "LMCACHE_REF"),
    "NVME_EXPORTER_VERSION":  arg("nvme-exporter", "NVME_EXPORTER_VERSION"),
    "RDMA_EXPORTER_VERSION":  arg("rdma-exporter", "RDMA_EXPORTER_VERSION"),
    "KVBENCH_GIT_URL":        arg("kvbench", "KVBENCH_GIT_URL"),
    "KVBENCH_REF":            arg("kvbench", "KVBENCH_REF"),
    "KVBENCH_IMAGE_TAG":      tag("kvbench"),
}

for k, v in out.items():
    if not v:
        sys.exit("aic-bake-vars: bake resolved %s to an empty value" % k)
    # A "#" would start a make comment and a "$" would start an expansion;
    # neither occurs in a ref, URL or tag, so reject rather than quote.
    if "#" in v or "$" in v or "\n" in v:
        sys.exit("aic-bake-vars: %s=%r contains a character make cannot carry" % (k, v))
    print("%s := %s" % (k, v))

print("AIC_BAKE_OK := 1")
' <<<"${bake_json}"
