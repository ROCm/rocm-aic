# SPDX-License-Identifier: Apache-2.0
"""Drive the iouring_dmabuf backend through LMCache's own backend loader.

Run in the guest, against an LMCache v0.5.8 source tree with the repository's
``patches/lmcache`` applied, which is where the backend lives:

    PYTHONPATH=<lmcache tree> python test_backend.py /dev/nvme1n1   # or a directory on XFS

The guest has no ROCm PyTorch, and the backend does not need one: it takes a
base pointer and a size from the tensor and does the rest with the ROCm
libraries.  So the GPU buffer here is a ``hipMalloc`` allocation behind the
four tensor attributes the backend reads, and PyTorch is the CPU build with
``torch.version.hip`` set so the backend's environment check passes.

Every transfer is checked from outside the backend: slab contents through an
ordinary O_DIRECT descriptor, GPU memory with ``hipMemcpy``.
"""

# Standard
import ctypes
import mmap
import os
import stat
import sys

# Third Party
import torch

MIB = 1 << 20
SLAB_BYTES = 64 * MIB
BUF_BYTES = 8 * MIB

hip = ctypes.CDLL("libamdhip64.so")
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMemcpy.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
HOST_TO_DEVICE, DEVICE_TO_HOST = 1, 2


def pattern(seed: int, nbytes: int) -> bytes:
    """Deterministic bytes that differ for every seed."""
    out = bytearray()
    state = seed * 2654435761 % (1 << 32) or 1
    while len(out) < nbytes:
        state = (state * 1103515245 + 12345) % (1 << 31)
        out += state.to_bytes(4, "little")
    return bytes(out[:nbytes])


class DeviceBuffer:
    """GPU memory with the tensor attributes a GDS backend reads."""

    is_cuda = True

    def __init__(self, nbytes: int) -> None:
        ptr = ctypes.c_void_p()
        if hip.hipMalloc(ctypes.byref(ptr), nbytes) != 0 or not ptr.value:
            raise RuntimeError("hipMalloc failed")
        self._ptr = ptr.value
        self._nbytes = nbytes

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._nbytes

    def element_size(self) -> int:
        return 1

    def put(self, offset: int, data: bytes) -> None:
        src = ctypes.create_string_buffer(data, len(data))
        if hip.hipMemcpy(self._ptr + offset, src, len(data), HOST_TO_DEVICE) != 0:
            raise RuntimeError("hipMemcpy to the device failed")

    def get(self, offset: int, nbytes: int) -> bytes:
        dst = ctypes.create_string_buffer(nbytes)
        if hip.hipMemcpy(dst, self._ptr + offset, nbytes, DEVICE_TO_HOST) != 0:
            raise RuntimeError("hipMemcpy from the device failed")
        return dst.raw


class HostIO:
    """The slab through O_DIRECT and host memory, for checking."""

    def __init__(self, path: str) -> None:
        self._fd = os.open(path, os.O_RDWR | os.O_DIRECT)

    @staticmethod
    def _round(nbytes: int) -> int:
        return (nbytes + 4095) & ~4095

    def read(self, offset: int, nbytes: int) -> bytes:
        buf = mmap.mmap(-1, self._round(nbytes))
        os.preadv(self._fd, [buf], offset)
        return buf[:nbytes]

    def write(self, offset: int, data: bytes) -> None:
        buf = mmap.mmap(-1, self._round(len(data)))
        buf[: len(data)] = data
        os.pwritev(self._fd, [buf], offset)


def check(name: str, ok: bool) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}: {name}")
    return ok


def main(target: str) -> int:
    # The CPU build of PyTorch; see the module docstring.
    if torch.version.hip is None:
        torch.version.hip = "emulated"

    # First Party
    from lmcache.v1.gpu_connector._gds_backends import (
        available_backends,
        create_backend,
    )

    ok = check(
        "LMCache's loader lists the backend", "iouring_dmabuf" in available_backends()
    )
    backend = create_backend("iouring_dmabuf")
    slab = backend.open_slab(target, SLAB_BYTES, True)
    print(f"  slab {slab.path}, block size {slab.block_size}")
    host = HostIO(slab.path)

    buf = DeviceBuffer(BUF_BYTES)
    backend.register_buffer(buf)
    base = buf.data_ptr()
    backend.register_stream(0)

    # Whole blocks, device to slab.
    data = pattern(1, MIB)
    buf.put(4096, data)
    sub = slab.write_async(base, MIB, 8 * MIB, 4096, 0)
    ok &= check(
        "write_async: 1 MiB of GPU memory is in the slab at its offset",
        sub.bytes_done == MIB and host.read(8 * MIB, MIB) == data,
    )

    # Whole blocks, slab to device.
    data = pattern(2, MIB)
    host.write(16 * MIB, data)
    sub = slab.read_async(base, MIB, 16 * MIB, 2 * MIB, 0)
    ok &= check(
        "read_async: 1 MiB of the slab is in GPU memory at its offset",
        sub.bytes_done == MIB and buf.get(2 * MIB, MIB) == data,
    )

    # A size that is not whole blocks: the tail goes through host memory.
    odd = 3 * 4096 + 904
    data = pattern(3, odd)
    buf.put(5 * MIB, data)
    sub = slab.write_async(base, odd, 20 * MIB, 5 * MIB, 0)
    ok &= check(
        f"write_async: {odd} bytes, with a partial last block",
        sub.bytes_done == odd and host.read(20 * MIB, odd) == data,
    )
    data = pattern(4, odd)
    host.write(22 * MIB, data + bytes(4096))
    sub = slab.read_async(base, odd, 22 * MIB, 6 * MIB, 0)
    ok &= check(
        f"read_async: {odd} bytes, with a partial last block",
        sub.bytes_done == odd and buf.get(6 * MIB, odd) == data,
    )

    # One slab extent scattered into, and gathered from, 64 ranges that are
    # neither adjacent nor block sized: the blocks of one KV chunk.
    piece = 5000 if slab.block_size == 512 else 5120
    count = 64 if slab.block_size == 512 else 128
    ranges = [(MIB + i * 20480 + 8, piece) for i in range(count)]
    total = piece * count
    # The vectored calls take any dma-buf, by offsets into it: here the
    # registered buffer's own, as the direct path passes the engine's.
    region = backend.region(base)
    dmabuf_ranges = [(region.offset + offset, size) for offset, size in ranges]
    try:
        background = pattern(5, 4 * MIB)
        buf.put(MIB, background)
        data = pattern(6, total)
        host.write(32 * MIB, data)
        done = slab.readv_dmabuf("kv", region.fd, dmabuf_ranges, 32 * MIB, 0)
        after = buf.get(MIB, 4 * MIB)
        expect = bytearray(background)
        for i, (offset, size) in enumerate(ranges):
            expect[offset - MIB : offset - MIB + size] = data[i * piece : (i + 1) * piece]
        ok &= check(
            f"readv_dmabuf: {count} ranges of {piece} bytes in their places, "
            "nothing between them touched",
            done == total and after == bytes(expect),
        )

        for i, (offset, size) in enumerate(ranges):
            buf.put(offset, pattern(100 + i, size))
        done = slab.writev_dmabuf("kv", region.fd, dmabuf_ranges, 40 * MIB, 0)
        expect_slab = b"".join(pattern(100 + i, piece) for i in range(count))
        ok &= check(
            f"writev_dmabuf: {count} ranges of {piece} bytes gathered in order",
            done == total and host.read(40 * MIB, total) == expect_slab,
        )
    except OSError as error:
        ok &= check(f"vectored IO ({error}): needs the vectored dma-buf kernel", False)

    backend.deregister_stream(0)
    backend.deregister_buffer(buf)
    slab.close()
    backend.close_driver()
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: test_backend.py BLOCK_DEVICE_OR_DIRECTORY")
    if not (
        os.path.isdir(sys.argv[1]) or stat.S_ISBLK(os.stat(sys.argv[1]).st_mode)
    ):
        sys.exit(f"{sys.argv[1]} is neither a block device nor a directory")
    sys.exit(main(sys.argv[1]))
