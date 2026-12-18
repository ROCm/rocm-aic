#!/usr/bin/env python3
"""Check that installing LMCache's client requirements left vLLM's intact.

aic-vllm installs the lmcache wheel with --no-deps and then the list in
client-requirements.txt.  Several of those packages are vLLM's requirements
too, and pip resolves the list without looking at what vLLM asked for, so a
bound in it can move a package out of the range vLLM declares.  That is what
happened with the wheel's own requirements: its opentelemetry-api cap put
vLLM's below the floor.

For every package named in the list that vLLM also requires, fail unless the
installed version satisfies vLLM.  torch is left out: the stack's torch is
aic-base's own build, whatever vLLM's metadata asks for.

usage: check_client_requirements.py <client-requirements.txt>
"""
import re
import sys
from importlib.metadata import requires, version

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

mine = {
    canonicalize_name(re.split(r"[^A-Za-z0-9._-]", line.strip(), maxsplit=1)[0])
    for line in open(sys.argv[1])
    if line.strip() and not line.lstrip().startswith("#")
} - {"torch"}

shared = [
    req
    for req in map(Requirement, requires("vllm") or [])
    if canonicalize_name(req.name) in mine
    and (req.marker is None or req.marker.evaluate({"extra": ""}))
]
if not shared:
    sys.exit("vllm requires none of the LMCache client packages: nothing to check")

broken = [
    f"{req} but {version(req.name)} is installed"
    for req in shared
    if not req.specifier.contains(version(req.name), prereleases=True)
]
if broken:
    sys.exit(f"the LMCache client requirements broke vLLM's: {broken}")
print(
    "vLLM's requirements still hold for:",
    ", ".join(f"{req.name} {version(req.name)}" for req in shared),
)
