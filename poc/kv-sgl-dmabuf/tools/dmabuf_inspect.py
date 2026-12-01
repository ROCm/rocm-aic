#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""List the dma-bufs in a system: what backs each, who holds it, where it is.

For every dma-buf the kernel knows about:

  what      size, exporter, name, reference count (debugfs dma_buf/bufinfo)
  backing   system memory, or memory a device driver allocated: from the
            exporter's name and, for DRM buffers, the amdgpu debugfs file that
            ties a buffer object to the dma-buf's inode and says whether it is
            in VRAM or in system memory the driver manages (GTT)
  holders   every process with an fd for it (/proc/PID/fdinfo)
  attached  the devices that have attached to it, such as an NVMe controller
            it is registered with (bufinfo)
  physical  with --phys, the physical addresses under it: the tool takes a
            duplicate of the fd from a holder (pidfd_getfd), maps the buffer
            and touches its pages, with bpftrace probes on the kernel
            functions an exporter installs page frames with, then reports
            the extents and which PCI BAR they fall in

    sudo dmabuf_inspect.py [--phys | --layout] [--pid PID] [--exporter NAME] [--name TEXT] [--json]

--layout prints the same physical extents as one table in address order: the
map of where a set of buffers, a KV cache's say, lies in a GPU's VRAM.

Everything here needs root: debugfs, other processes' fds, and frame numbers.
Without debugfs the list is built from the processes' fds alone.

--phys maps the buffer and reads a byte of each sampled page. For GPU memory
that needs the driver to allow a CPU mapping, and the address is the buffer's
place at that moment: an exporter may move a buffer nothing has pinned.
/proc/PID/pagemap cannot be used instead: every exporter maps with
VM_PFNMAP, which the page-table walker behind pagemap skips. --phys needs
bpftrace, and kprobes, but no BTF.

Standard library only.
"""

import argparse
import ctypes
import glob
import json
import mmap
import os
import re
import struct
import subprocess
import sys

PAGE = mmap.PAGESIZE
DEBUGFS = "/sys/kernel/debug"
SYS_pidfd_open, SYS_pidfd_getfd = 434, 438
# Exporters whose pages are ordinary system memory.
SYSTEM_EXPORTERS = {"udmabuf": "a memfd (udmabuf)"}


def read(path):
    try:
        with open(path) as handle:
            return handle.read()
    except OSError:
        return None


def comm(pid):
    return (read(f"/proc/{pid}/comm") or "?").strip()


def bufinfo():
    """dma-bufs by inode, from debugfs; None if it cannot be read."""
    text = read(f"{DEBUGFS}/dma_buf/bufinfo")
    if text is None:
        return None
    buffers = {}
    current = None
    in_attached = False
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) >= 6 and re.fullmatch(r"\d+", fields[0].strip() or "x"):
            current = {
                "size": int(fields[0]),
                "count": int(fields[3], 16) - 1,  # bufinfo's own reference
                "exporter": fields[4].strip(),
                "ino": int(fields[5]),
                "name": (fields[6].strip() if len(fields) > 6 else "").replace("<none>", ""),
                "attached": [],
                "holders": [],
            }
            buffers[current["ino"]] = current
            in_attached = False
        elif "Attached Devices:" in line:
            in_attached = True
        elif line.startswith("Total "):
            in_attached = False
        elif current and in_attached and line.strip():
            # Fences of the reservation object are listed above this block.
            current["attached"].append(line.strip())
    return buffers


def holders(buffers, complete):
    """Add (pid, comm, fd) for every fd on a dma-buf; make entries for
    buffers debugfs did not list when it was not available."""
    for fdinfo in glob.glob("/proc/[0-9]*/fdinfo/[0-9]*"):
        text = read(fdinfo)
        if not text or "exp_name:" not in text:
            continue
        fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
        ino = int(fields["ino"])
        pid, fd = int(fdinfo.split("/")[2]), int(fdinfo.split("/")[4])
        if ino not in buffers:
            if complete:
                continue  # went away, or appeared, since bufinfo was read
            buffers[ino] = {
                "size": int(fields["size"]),
                "count": int(fields["count"]),
                "exporter": fields["exp_name"].strip(),
                "ino": ino,
                "name": fields.get("name", "").strip(),
                "attached": None,
                "holders": [],
            }
        buffers[ino]["holders"].append({"pid": pid, "comm": comm(pid), "fd": fd})


def amdgpu_objects():
    """amdgpu buffer objects exported as dma-bufs, by inode."""
    objects = {}
    for path in glob.glob(f"{DEBUGFS}/dri/*/amdgpu_gem_info"):
        device = path.split("/")[-2]
        if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]", device):
            continue  # the same device again, under its minor number
        pid = None
        for line in (read(path) or "").splitlines():
            match = re.match(r"pid\s+(\d+) command (.*):", line)
            if match:
                pid = int(match.group(1))
                continue
            match = re.search(r"(\d+) byte\s+(\S+)(.*?)exported as ino:(\d+)(.*)", line)
            if match:
                objects[int(match.group(4))] = {
                    "device": device,
                    "placement": match.group(2),
                    "cpu_visible": "VISIBLE" in match.group(3),
                    "flags": match.group(5).split(),
                    "owner_pid": pid,
                }
    return objects


def classify(buffer, objects, heaps):
    exporter = buffer["exporter"]
    if exporter in SYSTEM_EXPORTERS:
        return "system", f"system memory: {SYSTEM_EXPORTERS[exporter]}"
    if exporter in heaps:
        return "system", f"system memory: dma-heap '{exporter}'"
    gem = objects.get(buffer["ino"])
    if gem:
        buffer["gem"] = gem
        where = gem["placement"]
        if where == "VRAM":
            visible = "" if gem["cpu_visible"] else ", not CPU visible"
            return "device", f"device memory: VRAM of amdgpu {gem['device']}{visible}"
        return "driver-system", f"system memory the driver manages: amdgpu {gem['device']} {where}"
    if exporter == "drm":
        return "driver", "a DRM driver's buffer (no amdgpu object names it)"
    return "driver", f"allocated by the '{exporter}' exporter"


def pci_bars():
    """(start, end, bdf, bar index, PCI class) of every memory BAR."""
    bars = []
    for device in glob.glob("/sys/bus/pci/devices/*"):
        pci_class = (read(f"{device}/class") or "").strip()
        for index, line in enumerate((read(f"{device}/resource") or "").splitlines()[:6]):
            start, end, flags = (int(value, 16) for value in line.split())
            if end > start and flags & 0x200:  # IORESOURCE_MEM
                bars.append((start, end, os.path.basename(device), index, pci_class))
    return bars


class Mapping:
    """A read-only mapping of an fd, at a known address."""

    def __init__(self, fd, size):
        libc = self.libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.size = size
        self.address = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if self.address in (None, ctypes.c_void_p(-1).value):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    def close(self):
        self.libc.munmap(self.address, self.size)


def borrow_fd(pid, fd):
    """A duplicate, in this process, of another process's fd."""
    libc = ctypes.CDLL(None, use_errno=True)
    pidfd = libc.syscall(SYS_pidfd_open, pid, 0)
    if pidfd < 0:
        raise OSError(ctypes.get_errno(), f"pidfd_open({pid})")
    try:
        ours = libc.syscall(SYS_pidfd_getfd, pidfd, fd, 0)
        if ours < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"pidfd_getfd({pid}, {fd}): {os.strerror(error)}")
        return ours
    finally:
        os.close(pidfd)


# Every way an exporter's mmap or fault handler hands the kernel a frame
# number for a user address: (probe, argument holding the address, the frame
# number, and a page count if it maps more than one).
_PROBES = (
    ("vmf_insert_pfn_prot", "arg1", "arg2", None),
    ("vmf_insert_pfn", "arg1", "arg2", None),
    ("vmf_insert_mixed", "arg1", "arg2", None),
    ("remap_pfn_range", "arg1", "arg2", "arg3 / 4096"),
)


class FrameTrace:
    """bpftrace, recording the page frames installed in this process.

    The frames are kept in BPF maps and printed when tracing stops: printed
    as they happen, most of a large buffer's events are dropped."""

    def __init__(self):
        body = ""
        for probe, address, frame, count in _PROBES:
            body += f"kprobe:{probe} /pid == {os.getpid()}/ {{ @frames[{address}] = ({frame}, {count or 1}); }}\n"
        body += 'BEGIN { printf("ready\\n"); }'
        self.process = subprocess.Popen(
            ["bpftrace", "-q", "-e", body],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={**os.environ, "BPFTRACE_MAX_MAP_KEYS": "4000000"},
        )
        line = self.process.stdout.readline()
        if line.strip() != "ready":
            raise OSError(f"bpftrace did not start: {line}{self.process.stderr.read()}")

    def finish(self):
        """Stop tracing; returns {user address: frame number}."""
        self.process.send_signal(2)
        out, _ = self.process.communicate(timeout=120)
        frames = {}
        for match in re.finditer(r"@frames\[(\d+)\]: \((\d+), (\d+)\)", out):
            address, frame, count = (int(value) for value in match.groups())
            for page in range(count):
                frames[address + page * PAGE] = frame + page
        return frames


def touch(buffer, max_samples):
    """Map a dma-buf and read a byte of each sampled page.

    Returns the mapping, left in place, and the sampling stride in pages."""
    if not buffer["holders"]:
        raise OSError("no process holds an fd for it")
    holder = buffer["holders"][0]
    fd = borrow_fd(holder["pid"], holder["fd"])
    try:
        mapping = Mapping(fd, buffer["size"])
    finally:
        os.close(fd)
    pages = buffer["size"] // PAGE
    stride = max(1, -(-pages // max_samples))
    for page in range(0, pages, stride):
        ctypes.string_at(mapping.address + page * PAGE, 1)
    return mapping, stride


def extents_of(mapping, stride, size, frames):
    """Physical extents under a mapping: [(offset, physical address, length)].

    Sampled pages that continue one another physically are taken as one
    extent, which ends at the last page seen: with a stride above one, an
    extent may run on for up to a stride more than is reported."""
    extents = []
    for address in sorted(a for a in frames if mapping.address <= a < mapping.address + size):
        offset = address - mapping.address
        phys = frames[address] * PAGE
        last = extents[-1] if extents else None
        if last and last[1] + (offset - last[0]) == phys:
            last[2] = offset - last[0] + PAGE
        else:
            extents.append([offset, phys, PAGE])
    return extents


def describe_extent(phys, length, bars):
    for start, end, bdf, index, pci_class in bars:
        if start <= phys and phys + length - 1 <= end:
            kind = "GPU " if pci_class.startswith("0x03") else ""
            return f"BAR {index} of {kind}{bdf} + {phys - start:#x}"
    return "system RAM"


def size_text(nbytes):
    for unit, shift in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if nbytes >= 1 << shift:
            return f"{nbytes / (1 << shift):.4g} {unit}"
    return f"{nbytes} B"


def collect(phys=False, samples=1024, pid=None, exporter=None, name=None):
    """Every dma-buf in the system, as a list of dicts; see the module docstring.

    Each has size, count, exporter, ino, name, attached, holders, class
    (system, driver-system, device or driver) and backing, and with phys
    either extents and sampled_every_pages or phys_error."""
    buffers = bufinfo()
    complete = buffers is not None
    if not complete:
        print(f"{DEBUGFS}/dma_buf/bufinfo is not readable: listing only buffers a process holds an fd for", file=sys.stderr)
        buffers = {}
    holders(buffers, complete)
    objects = amdgpu_objects()
    heaps = set(os.listdir("/dev/dma_heap")) if os.path.isdir("/dev/dma_heap") else set()
    bars = pci_bars() if phys else []

    chosen = []
    for buffer in sorted(buffers.values(), key=lambda b: b["ino"]):
        if pid is not None and pid not in [h["pid"] for h in buffer["holders"]]:
            continue
        if exporter and buffer["exporter"] != exporter:
            continue
        if name and name not in buffer["name"]:
            continue
        buffer["class"], buffer["backing"] = classify(buffer, objects, heaps)
        chosen.append(buffer)

    if phys:
        trace = FrameTrace()
        mapped = []
        for buffer in chosen:
            try:
                mapped.append((buffer, *touch(buffer, samples)))
            except OSError as error:
                buffer["phys_error"] = f"cannot map it: {error}"
        frames = trace.finish()
        for buffer, mapping, stride in mapped:
            extents = extents_of(mapping, stride, buffer["size"], frames)
            mapping.close()
            if not extents:
                buffer["phys_error"] = "no page frame was seen being installed for its mapping"
                continue
            buffer["extents"] = [
                {"offset": o, "phys": p, "length": n, "where": describe_extent(p, n, bars)} for o, p, n in extents
            ]
            buffer["sampled_every_pages"] = stride
            if buffer["class"] == "driver":
                # No driver file says where it is, but its addresses do: a
                # buffer exported through KFD, or one whose owner has exited.
                places = {extent["where"].split(" + ")[0] for extent in buffer["extents"]}
                if places == {"system RAM"}:
                    buffer["class"] = "driver-system"
                    buffer["backing"] = f"system memory under the '{buffer['exporter']}' exporter, by its addresses"
                elif "system RAM" not in places:
                    buffer["class"] = "device"
                    buffer["backing"] = f"device memory, by its addresses: {', '.join(sorted(places))}"
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--phys", action="store_true", help="find the physical addresses under each buffer")
    parser.add_argument("--layout", action="store_true", help="--phys, as one table in physical address order")
    parser.add_argument("--samples", type=int, default=1024, help="pages to sample per buffer for --phys")
    parser.add_argument("--pid", type=int, help="only buffers this process holds")
    parser.add_argument("--exporter", help="only buffers from this exporter")
    parser.add_argument("--name", help="only buffers whose name contains this")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    chosen = collect(
        phys=args.phys or args.layout, samples=args.samples, pid=args.pid, exporter=args.exporter, name=args.name
    )

    if args.json:
        json.dump(chosen, sys.stdout, indent=1)
        print()
        return 0

    if args.layout:
        rows = sorted(
            (extent["phys"], extent, buffer) for buffer in chosen for extent in buffer.get("extents", [])
        )
        previous_end = None
        print(f"{'physical':>25}  {'size':>10}  {'gap before':>10}  where, and the buffer's bytes that are there")
        for phys, extent, buffer in rows:
            gap = "" if previous_end is None or phys <= previous_end else size_text(phys - previous_end)
            label = buffer["name"] or f"ino {buffer['ino']}"
            print(
                f"{phys:#14x}..{phys + extent['length'] - 1:#x}  {size_text(extent['length']):>10}  {gap:>10}  "
                f"{extent['where']}: {label} +{extent['offset']:#x}"
            )
            previous_end = phys + extent["length"]
        for buffer in chosen:
            if "phys_error" in buffer:
                print(f"{buffer['name'] or buffer['ino']}: {buffer['phys_error']}")
        return 0

    for buffer in chosen:
        name = f" '{buffer['name']}'" if buffer["name"] else ""
        print(f"dma-buf ino {buffer['ino']}{name}: {size_text(buffer['size'])}, exporter '{buffer['exporter']}', {buffer['count']} references")
        print(f"  backing : {buffer['backing']}")
        by_process = {}
        for holder in buffer["holders"]:
            by_process.setdefault((holder["comm"], holder["pid"]), []).append(holder["fd"])
        who = ", ".join(
            f"{name}[{pid}] " + (f"fd {', '.join(map(str, fds))}" if len(fds) <= 4 else f"{len(fds)} fds ({fds[0]}..{fds[-1]})")
            for (name, pid), fds in by_process.items()
        ) or "no process (kernel references only)"
        print(f"  holders : {who}")
        if buffer["attached"] is not None:
            print(f"  attached: {', '.join(buffer['attached']) or 'no device'}")
        if "phys_error" in buffer:
            print(f"  physical: not available: {buffer['phys_error']}")
        elif "extents" in buffer:
            extents = buffer["extents"]
            note = "" if buffer["sampled_every_pages"] == 1 else f", from a page in every {buffer['sampled_every_pages']}"
            print(f"  physical: {len(extents)} extent{'s' if len(extents) != 1 else ''}{note}")
            for extent in extents[:8]:
                print(
                    f"    +{extent['offset']:#x}: {extent['phys']:#x}..{extent['phys'] + extent['length'] - 1:#x} "
                    f"({size_text(extent['length'])}), {extent['where']}"
                )
            if len(extents) > 8:
                print(f"    ... and {len(extents) - 8} more")
    counts = {}
    for buffer in chosen:
        counts[buffer["class"]] = counts.get(buffer["class"], 0) + buffer["size"]
    labels = {"system": "system memory", "driver-system": "system memory under a driver", "device": "device memory", "driver": "other driver buffers"}
    summary = ", ".join(f"{size_text(n)} {labels[c]}" for c, n in counts.items())
    print(f"{len(chosen)} dma-buf{'s' if len(chosen) != 1 else ''}: {summary or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
