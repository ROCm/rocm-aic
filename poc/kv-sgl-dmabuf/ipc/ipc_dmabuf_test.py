#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Two Python processes, one dma-buf: VRAM to NVMe and back by fd passing.

The owner stands in for vLLM. It allocates GPU memory through the HIP VMM
API, exports it as a file descriptor, and sends that descriptor to a second
process over a Unix socket (SCM_RIGHTS). It never touches the disk.

The I/O process stands in for LMCache. It never maps the memory: it registers
the descriptor it received with io_uring against an NVMe device and issues
fixed-buffer reads and writes, which the kernel turns into NVMe commands
whose data pointers are addresses in the GPU's VRAM BAR. A request with
several ranges becomes one command with an SGL descriptor per range.

Each step is checked from the side that did not do the transfer: disk
contents through an ordinary O_DIRECT descriptor, VRAM through hipMemcpy.

    sudo python3 ipc_dmabuf_test.py /dev/nvme0n1 [--iouring PATH/_iouring.py]

The device's first 256 MiB are overwritten. The io_uring binding is the one
LMCache's iouring_dmabuf backend uses (patches/lmcache/18); it is found in an
installed LMCache unless --iouring names the file.

Standard library and the ROCm runtime only.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import mmap
import os
import random
import socket
import stat
import subprocess
import sys

KIB, MIB = 1 << 10, 1 << 20
BUF_BYTES = 64 * MIB
DISK_BASE = 16 * MIB  # where on the device the test's extents start
GUARD = 1 * MIB  # checked-untouched bytes either side of an extent


def pattern(seed, nbytes):
    return random.Random(seed).randbytes(nbytes)


def sha(data):
    return hashlib.sha256(data).hexdigest()[:16]


def load_iouring(path):
    if path is None:
        tail = os.path.join("lmcache", "v1", "gpu_connector", "gds_backends", "_iouring.py")
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(here, "_iouring.py")] + [os.path.join(p, tail) for p in sys.path if p]
        path = next((c for c in candidates if os.path.exists(c)), None)
        if path is None:
            sys.exit("no _iouring.py: install the patched LMCache or pass --iouring")
    spec = importlib.util.spec_from_file_location("kv_iouring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# The I/O process: holds the device and the ring, never maps the buffer.


class AlignedBuffer:
    """Page-aligned host memory for O_DIRECT."""

    def __init__(self, nbytes):
        self.map = mmap.mmap(-1, nbytes)
        self.view = memoryview(self.map)


def block_device_stat(fd):
    """(read commands, write commands) the block device has completed."""
    st = os.fstat(fd)
    if not stat.S_ISBLK(st.st_mode):
        return None
    path = f"/sys/dev/block/{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}/stat"
    fields = open(path).read().split()
    return int(fields[0]), int(fields[4])


def io_process(sock_fd, target, iouring_path):
    iouring = load_iouring(iouring_path)
    sock = socket.socket(fileno=sock_fd)
    _, fds, _, _ = socket.recv_fds(sock, 16, 1)
    dmabuf_fd = fds[0]
    lines = sock.makefile("rw")

    disk = os.open(target, os.O_RDWR | os.O_DIRECT)
    ring = iouring.DmabufRing(disk, 1)

    def reply(**fields):
        lines.write(json.dumps(fields) + "\n")
        lines.flush()

    info = open(f"/proc/self/fdinfo/{dmabuf_fd}").read()
    reply(
        pid=os.getpid(),
        fd=dmabuf_fd,
        inode=os.fstat(dmabuf_fd).st_ino,
        is_dmabuf="exp_name:" in info,
        exporter=next((ln.split(":", 1)[1].strip() for ln in info.splitlines() if ln.startswith("exp_name")), ""),
        size=os.lseek(dmabuf_fd, 0, os.SEEK_END),
    )

    for line in lines:
        request = json.loads(line)
        op = request["op"]
        try:
            if op == "register":
                ring.register_dmabuf(0, dmabuf_fd)
                reply(ok=True)
            elif op in ("to_disk", "from_disk"):
                before = block_device_stat(disk)
                moved = ring.transfer(0, op == "to_disk", [tuple(r) for r in request["ranges"]], request["offset"])
                after = block_device_stat(disk)
                commands = None if before is None else (after[0] - before[0]) + (after[1] - before[1])
                reply(ok=True, moved=moved, commands=commands)
            elif op == "disk_fill":
                data = pattern(request["seed"], request["length"])
                buffer = AlignedBuffer(len(data))
                buffer.view[:] = data
                os.pwritev(disk, [buffer.view], request["offset"])
                reply(ok=True)
            elif op == "disk_sha":
                buffer = AlignedBuffer(request["length"])
                got = os.preadv(disk, [buffer.view], request["offset"])
                reply(ok=True, sha=sha(buffer.view[:got]))
            elif op == "quit":
                ring.unregister(0)
                reply(ok=True)
                return 0
            else:
                reply(ok=False, error=f"unknown op {op}")
        except OSError as error:
            reply(ok=False, error=f"{op}: {error}")
    return 0


# --------------------------------------------------------------------------
# The owner: allocates the GPU memory and exports it.


class Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class AllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte), ("usage", ctypes.c_ushort)]


class AllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", Location),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", AllocFlags),
    ]


class AccessDesc(ctypes.Structure):
    _fields_ = [("location", Location), ("flags", ctypes.c_int)]


PINNED, POSIX_FD, DEVICE, READ_WRITE = 1, 1, 1, 3
HOST_TO_DEVICE, DEVICE_TO_HOST = 1, 2


class VramBuffer:
    """GPU memory from the HIP VMM API, with the fd its handle exports."""

    def __init__(self, nbytes):
        hip = self.hip = ctypes.CDLL("libamdhip64.so")
        hip.hipGetErrorString.restype = ctypes.c_char_p
        hip.hipMemCreate.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong]
        hip.hipMemAddressReserve.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong]
        hip.hipMemMap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong]
        hip.hipMemSetAccess.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        hip.hipMemExportToShareableHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
        hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

        self.call("hipInit", 0)
        prop = AllocationProp(type=PINNED, requestedHandleTypes=POSIX_FD, location=Location(DEVICE, 0))
        granularity = ctypes.c_size_t()
        self.call("hipMemGetAllocationGranularity", ctypes.byref(granularity), ctypes.byref(prop), 0)
        self.nbytes = -(-nbytes // granularity.value) * granularity.value
        handle = ctypes.c_void_p()
        self.call("hipMemCreate", ctypes.byref(handle), self.nbytes, ctypes.byref(prop), 0)
        va = ctypes.c_void_p()
        self.call("hipMemAddressReserve", ctypes.byref(va), self.nbytes, 0, None, 0)
        self.call("hipMemMap", va, self.nbytes, 0, handle, 0)
        access = AccessDesc(location=prop.location, flags=READ_WRITE)
        self.call("hipMemSetAccess", va, self.nbytes, ctypes.byref(access), 1)
        fd = ctypes.c_int(-1)
        self.call("hipMemExportToShareableHandle", ctypes.byref(fd), handle, POSIX_FD, 0)
        self.va, self.fd = va.value, fd.value

    def call(self, name, *args):
        error = getattr(self.hip, name)(*args)
        if error != 0:
            raise RuntimeError(f"{name}: {self.hip.hipGetErrorString(error).decode()}")

    def put(self, data):
        self.call("hipMemcpy", self.va, data, len(data), HOST_TO_DEVICE)
        self.call("hipDeviceSynchronize")

    def get(self):
        host = ctypes.create_string_buffer(self.nbytes)
        self.call("hipDeviceSynchronize")
        self.call("hipMemcpy", host, self.va, self.nbytes, DEVICE_TO_HOST)
        return host.raw


def owner(target, iouring_path):
    results = []

    def check(name, passed):
        results.append(bool(passed))
        print(f"  {'PASS' if passed else 'FAIL'}: {name}", flush=True)

    vram = VramBuffer(BUF_BYTES)
    info = open(f"/proc/self/fdinfo/{vram.fd}").read()
    print(f"owner pid {os.getpid()}: {vram.nbytes >> 20} MiB of VRAM at {vram.va:#x}, exported as fd {vram.fd}")
    check("the HIP VMM handle exports a dma-buf", "exp_name:" in info)

    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    command = [sys.executable, os.path.abspath(__file__), target, "--io-process", str(theirs.fileno())]
    if iouring_path:
        command += ["--iouring", iouring_path]
    child = subprocess.Popen(command, pass_fds=[theirs.fileno()])
    theirs.close()
    socket.send_fds(ours, [b"f"], [vram.fd])
    lines = ours.makefile("rw")

    def ask(**request):
        lines.write(json.dumps(request) + "\n")
        lines.flush()
        answer = json.loads(lines.readline())
        if not answer.get("ok", True):
            print(f"  I/O process: {answer['error']}")
        return answer

    hello = json.loads(lines.readline())
    print(f"I/O process pid {hello['pid']}: received it as fd {hello['fd']}, {hello['size'] >> 20} MiB, exporter {hello['exporter']!r}")
    check("the fd crossed the socket to another process as a dma-buf", hello["is_dmabuf"] and hello["pid"] != os.getpid())
    check("it is the same buffer (inode and size)", hello["inode"] == os.fstat(vram.fd).st_ino and hello["size"] == vram.nbytes)
    check("io_uring registers it against the NVMe device", ask(op="register").get("ok"))

    def disk_sha(offset, length):
        return ask(op="disk_sha", offset=offset, length=length)["sha"]

    def run(title, ranges, seed):
        """Store the ranges, then load them back, checking both from outside."""
        total = sum(length for _, length in ranges)
        extent = DISK_BASE + seed * 64 * MIB
        expect_commands = f"{len(ranges)} range{'s' if len(ranges) > 1 else ''}, {total >> 10} KiB"
        print(f"{title}: {expect_commands}")

        # VRAM -> disk.  The extent and its surroundings start as a guard pattern.
        guard = pattern(1000 + seed, GUARD + total + GUARD)
        ask(op="disk_fill", seed=1000 + seed, offset=extent - GUARD, length=len(guard))
        source = pattern(seed, vram.nbytes)
        vram.put(source)
        answer = ask(op="to_disk", ranges=ranges, offset=extent)
        check(f"store moved {total} bytes", answer.get("moved") == total)
        gathered = b"".join(source[offset : offset + length] for offset, length in ranges)
        check("the disk extent holds the ranges' bytes, in range order", disk_sha(extent, total) == sha(gathered))
        check(
            "the disk either side of the extent is untouched",
            disk_sha(extent - GUARD, GUARD) == sha(guard[:GUARD]) and disk_sha(extent + total, GUARD) == sha(guard[-GUARD:]),
        )
        store_commands = answer.get("commands")

        # disk -> VRAM.  New bytes on disk, a different pattern in VRAM.
        ask(op="disk_fill", seed=2000 + seed, offset=extent, length=total)
        fresh = pattern(2000 + seed, total)
        background = pattern(3000 + seed, vram.nbytes)
        vram.put(background)
        answer = ask(op="from_disk", ranges=ranges, offset=extent)
        check(f"load moved {total} bytes", answer.get("moved") == total)
        expected = bytearray(background)
        position = 0
        for offset, length in ranges:
            expected[offset : offset + length] = fresh[position : position + length]
            position += length
        got = vram.get()
        check("each range of VRAM holds its part of the extent", all(got[o : o + n] == expected[o : o + n] for o, n in ranges))
        check("VRAM outside the ranges is untouched", got == bytes(expected))
        if store_commands is not None:
            commands = (store_commands, answer.get("commands"))
            print(f"  NVMe commands: {commands[0]} to store, {commands[1]} to load")
            if len(ranges) > 1:
                check(
                    f"fewer commands than ranges, so one command carried several ({len(ranges)} ranges)",
                    max(commands) < len(ranges),
                )

    run("one range", [(4 * MIB, 4 * MIB)], seed=1)
    run("scattered ranges, out of order", [(offset * MIB, 256 * KIB) for offset in (40, 3, 17, 29, 8, 50, 22, 61)], seed=2)
    # The shape of a KV chunk: the same slice of many equally spaced blocks.
    run("64 strided ranges", [(index * 768 * KIB + 128 * KIB, 128 * KIB) for index in range(64)], seed=3)

    ask(op="quit")
    child.wait(timeout=30)
    print("ALL PASS" if all(results) else "FAILED", f"({sum(results)}/{len(results)})")
    return 0 if all(results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("target", help="NVMe block device; its first 256 MiB are overwritten")
    parser.add_argument("--iouring", help="path to LMCache's gds_backends/_iouring.py")
    parser.add_argument("--io-process", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.io_process is not None:
        return io_process(args.io_process, args.target, args.iouring)
    return owner(args.target, args.iouring)


if __name__ == "__main__":
    sys.exit(main())
