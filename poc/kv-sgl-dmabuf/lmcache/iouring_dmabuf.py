# SPDX-License-Identifier: Apache-2.0
"""io_uring dma-buf GDS backend: NVMe DMA into GPU memory through the kernel.

A proof of concept, written against LMCache v0.5.8's ``gds_backends``
interface.  It is not part of LMCache: copy it into
``lmcache/v1/gpu_connector/gds_backends/`` to try it, where the loader finds
a backend by module name (``backend: iouring_dmabuf``).

Where hipFile and uGDS bring their own driver, this one needs none.  A
registered GPU buffer is exported as a dma-buf and registered with io_uring
as a fixed buffer against the slab; reads and writes are then ordinary
``READ_FIXED``/``WRITE_FIXED`` requests and the NVMe driver points the
command's data pointer at VRAM.  It needs a kernel with the io_uring dma-buf
read/write series.

The slab is a directory on XFS, as for hipFile, or a raw NVMe block device,
as for uGDS.

Beyond the interface, a handle has :meth:`AsyncHandle.readv_async` and
:meth:`AsyncHandle.writev_async`: one request that scatters a contiguous slab
extent into, or gathers it from, several byte ranges of one registered
buffer.  With the vectored dma-buf kernel patch that is a single NVMe command
with one SGL data descriptor per range, which is what loading a chunk
straight into the blocks of a paged KV cache needs.

Limits of the proof of concept:

- IO is synchronous.  A call returns when the device has finished, after
  waiting for the stream, which keeps stream order but gives up the overlap
  the interface allows.
- A transfer that is not a whole number of logical blocks moves its tail
  through a host buffer.
"""

# Standard
from typing import Optional, Sequence
import ctypes
import ctypes.util
import errno
import fcntl
import mmap
import os
import stat
import struct
import threading
import weakref

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.gpu_connector.gds_backends._file import (
    FDGDSHandle,
    FileGDSBackend,
)
from lmcache.v1.gpu_connector.gds_backends.base import Submission

logger = init_logger(__name__)

_RING_LIB_ENV = "LMCACHE_KVSGL_RING_LIB"
_RING_LIB_SONAME = "libkvsgl_ring.so"
_HIP_SONAME = "libamdhip64.so"
_HSA_SONAME = "libhsa-runtime64.so.1"

# Fixed-buffer slots of one slab's ring: registered buffers in use at once.
_RING_SLOTS = 64
# ioctl(BLKSSZGET): logical block size of a block device.
_BLKSSZGET = 0x1268
_HIP_MEMCPY_HOST_TO_DEVICE = 1
_HIP_MEMCPY_DEVICE_TO_HOST = 2
_HSA_STATUS_SUCCESS = 0


class _IoVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


class _Region:
    """One registered GPU buffer: its dma-buf and where it starts in it."""

    __slots__ = ("fd", "offset", "nbytes")

    def __init__(self, fd: int, offset: int, nbytes: int) -> None:
        self.fd = fd
        self.offset = offset
        self.nbytes = nbytes


def _declare_ring(lib: ctypes.CDLL) -> None:
    lib.kvsgl_ring_open.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.kvsgl_ring_open.restype = ctypes.c_void_p
    lib.kvsgl_ring_close.argtypes = [ctypes.c_void_p]
    lib.kvsgl_ring_close.restype = None
    lib.kvsgl_ring_register.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int]
    lib.kvsgl_ring_register.restype = ctypes.c_int
    lib.kvsgl_ring_unregister.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.kvsgl_ring_unregister.restype = ctypes.c_int
    lib.kvsgl_ring_rwv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(_IoVec),
        ctypes.c_uint,
        ctypes.c_longlong,
    ]
    lib.kvsgl_ring_rwv.restype = ctypes.c_longlong


def _raise_errno(code: int, op: str) -> None:
    raise OSError(code, f"{op}: {os.strerror(code)}")


class Backend(FileGDSBackend):
    """Export registered GPU buffers as dma-bufs and drive IO with io_uring."""

    name = "iouring_dmabuf"

    def __init__(self) -> None:
        super().__init__()
        self._ring_lib: Optional[ctypes.CDLL] = None
        self._hip: Optional[ctypes.CDLL] = None
        self._hsa: Optional[ctypes.CDLL] = None
        self._lock = threading.Lock()
        # Registered buffers by base pointer.
        self._regions: dict[int, _Region] = {}
        # Open slabs, to drop a buffer's slot when it is deregistered.
        self._handles: "weakref.WeakSet[AsyncHandle]" = weakref.WeakSet()

    def validate_environment(self) -> None:
        if torch.version.hip is None:
            raise ValueError("iouring_dmabuf requires a ROCm PyTorch build")

    def open_slab(self, location: str, size: int, direct_io: bool) -> "AsyncHandle":
        """Open a raw block device, or create a slab file in a directory.

        A block device is used from its start, as uGDS uses its device; size
        must fit it.  Anything else is a directory, handled as for hipFile.
        """
        if not direct_io:
            logger.warning("iouring_dmabuf always uses O_DIRECT")
        if os.path.exists(location) and stat.S_ISBLK(os.stat(location).st_mode):
            fd = os.open(location, os.O_RDWR | os.O_DIRECT)
            try:
                capacity = os.lseek(fd, 0, os.SEEK_END)
                if size > capacity:
                    raise ValueError(
                        f"GDS L1 slab size ({size} bytes) exceeds backing device "
                        f"capacity ({capacity} bytes): {location}"
                    )
            except Exception:
                os.close(fd)
                raise
            return self.open_handle(fd, location)
        handle = super().open_slab(location, size, True)
        assert isinstance(handle, AsyncHandle)
        return handle

    def open_handle(self, fd: int, path: str) -> "AsyncHandle":
        try:
            ring = self.register_handle(fd)
        except Exception:
            os.close(fd)
            raise
        handle = AsyncHandle(self, fd, ring, path)
        with self._lock:
            self._handles.add(handle)
        return handle

    def register_handle(self, fd: int) -> int:
        """Create the io_uring for a slab descriptor; returns the ring."""
        ring = self.ring_library().kvsgl_ring_open(fd, _RING_SLOTS)
        if not ring:
            _raise_errno(ctypes.get_errno() or errno.ENOMEM, "kvsgl_ring_open")
        return ring

    def deregister_handle(self, handle: int) -> None:
        self.ring_library().kvsgl_ring_close(ctypes.c_void_p(handle))

    def register_buffer(self, buf: torch.Tensor) -> None:
        """Export the buffer as a dma-buf; a slab's ring takes it on first use."""
        if not buf.is_cuda:
            raise ValueError("register_buffer: tensor must be on the GPU")
        base = buf.data_ptr()
        nbytes = buf.numel() * buf.element_size()
        fd = ctypes.c_int(-1)
        offset = ctypes.c_uint64(0)
        status = self._hsa_library().hsa_amd_portable_export_dmabuf(
            ctypes.c_void_p(base),
            ctypes.c_size_t(nbytes),
            ctypes.byref(fd),
            ctypes.byref(offset),
        )
        if status != _HSA_STATUS_SUCCESS:
            raise RuntimeError(
                f"hsa_amd_portable_export_dmabuf failed with status 0x{status:x}"
            )
        with self._lock:
            self._regions[base] = _Region(fd.value, offset.value, nbytes)

    def deregister_buffer(self, buf: torch.Tensor) -> None:
        base = buf.data_ptr()
        with self._lock:
            region = self._regions.pop(base, None)
            handles = list(self._handles)
        if region is None:
            return
        try:
            for handle in handles:
                handle.forget_buffer(base)
        finally:
            os.close(region.fd)

    def register_stream(self, raw_stream: int) -> None:
        """Nothing to prepare: every transfer waits for its stream itself."""
        return None

    def deregister_stream(self, raw_stream: int) -> None:
        return None

    # --- used by AsyncHandle ------------------------------------------

    def region(self, base: int) -> _Region:
        with self._lock:
            region = self._regions.get(base)
        if region is None:
            raise ValueError(f"GDS buffer at 0x{base:x} is not registered")
        return region

    def synchronize_stream(self, raw_stream: int) -> None:
        """Wait for the GPU work already queued on the stream."""
        err = self.hip_library().hipStreamSynchronize(ctypes.c_void_p(raw_stream))
        if err != 0:
            raise RuntimeError(f"hipStreamSynchronize failed: {err}")

    def ring_library(self) -> ctypes.CDLL:
        if self._ring_lib is None:
            path = os.environ.get(_RING_LIB_ENV) or (
                ctypes.util.find_library("kvsgl_ring") or _RING_LIB_SONAME
            )
            lib = ctypes.CDLL(path, use_errno=True)
            _declare_ring(lib)
            self._ring_lib = lib
        return self._ring_lib

    def hip_library(self) -> ctypes.CDLL:
        if self._hip is None:
            lib = ctypes.CDLL(_HIP_SONAME)
            lib.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
            lib.hipStreamSynchronize.restype = ctypes.c_int
            lib.hipMemcpy.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.hipMemcpy.restype = ctypes.c_int
            self._hip = lib
        return self._hip

    def _hsa_library(self) -> ctypes.CDLL:
        if self._hsa is None:
            lib = ctypes.CDLL(_HSA_SONAME)
            lib.hsa_init.restype = ctypes.c_int
            lib.hsa_amd_portable_export_dmabuf.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.hsa_amd_portable_export_dmabuf.restype = ctypes.c_int
            # The runtime is reference counted; HIP already holds it.
            lib.hsa_init()
            self._hsa = lib
        return self._hsa


class AsyncHandle(FDGDSHandle):
    """An owning slab handle; IO completes before the call returns."""

    _backend: Backend

    def __init__(self, backend: Backend, fd: int, handle: int, path: str) -> None:
        super().__init__(backend, fd, handle, path)
        self._lock = threading.Lock()
        # Registered buffers this slab's ring holds: base pointer -> slot.
        self._slots: dict[int, int] = {}
        self._block_size = self._logical_block_size(fd)
        # One block of page-aligned host memory for the tail of a transfer.
        self._bounce = mmap.mmap(-1, max(self._block_size, mmap.PAGESIZE))

    @staticmethod
    def _logical_block_size(fd: int) -> int:
        """Logical block size of the device, or of the file's filesystem."""
        if stat.S_ISBLK(os.fstat(fd).st_mode):
            raw = fcntl.ioctl(fd, _BLKSSZGET, struct.pack("i", 0))
            return struct.unpack("i", raw)[0]
        return os.fstatvfs(fd).f_bsize

    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        return self._rw(False, buf_base, size, file_offset, buf_offset, raw_stream)

    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        return self._rw(True, buf_base, size, file_offset, buf_offset, raw_stream)

    def readv_async(
        self,
        buf_base: int,
        ranges: Sequence[tuple[int, int]],
        file_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Scatter one slab extent into several ranges of a registered buffer.

        Args:
            buf_base: Base pointer of the registered buffer.
            ranges: ``(buf_offset, size)`` pairs, in the order their bytes
                lie in the slab.  Their total must be whole logical blocks.
            file_offset: Slab offset of the extent.
            raw_stream: Stream to order the transfer on.

        Returns:
            A completed Submission; ``buf_offset`` is the first range's.
        """
        return self._rwv(False, buf_base, ranges, file_offset, raw_stream)

    def writev_async(
        self,
        buf_base: int,
        ranges: Sequence[tuple[int, int]],
        file_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Gather several ranges of a registered buffer into one slab extent.

        The counterpart of :meth:`readv_async`, with the same arguments.
        """
        return self._rwv(True, buf_base, ranges, file_offset, raw_stream)

    def forget_buffer(self, base: int) -> None:
        """Release the ring slot of a buffer being deregistered."""
        with self._lock:
            slot = self._slots.pop(base, None)
        if slot is None or self._fd < 0:
            return
        ret = self._backend.ring_library().kvsgl_ring_unregister(
            ctypes.c_void_p(self._handle), slot
        )
        if ret < 0:
            _raise_errno(-ret, "kvsgl_ring_unregister")

    def close(self) -> None:
        if self._fd >= 0:
            self._bounce.close()
        super().close()

    # --- internals ----------------------------------------------------

    def _slot(self, base: int, region: _Region) -> int:
        """The ring slot holding the buffer, registering it on first use."""
        with self._lock:
            slot = self._slots.get(base)
            if slot is not None:
                return slot
            used = set(self._slots.values())
            slot = next((i for i in range(_RING_SLOTS) if i not in used), -1)
            if slot < 0:
                raise RuntimeError(
                    f"more than {_RING_SLOTS} GPU buffers in use on one slab"
                )
            ret = self._backend.ring_library().kvsgl_ring_register(
                ctypes.c_void_p(self._handle), slot, region.fd
            )
            if ret < 0:
                _raise_errno(-ret, "register the dma-buf with io_uring")
            self._slots[base] = slot
            return slot

    def _ring_rwv(
        self,
        is_write: bool,
        slot: int,
        region: _Region,
        ranges: Sequence[tuple[int, int]],
        file_offset: int,
    ) -> int:
        vec = (_IoVec * len(ranges))()
        for i, (buf_offset, size) in enumerate(ranges):
            if buf_offset < 0 or buf_offset + size > region.nbytes:
                raise ValueError("transfer runs outside the registered buffer")
            vec[i].iov_base = region.offset + buf_offset
            vec[i].iov_len = size
        done = self._backend.ring_library().kvsgl_ring_rwv(
            ctypes.c_void_p(self._handle),
            slot,
            1 if is_write else 0,
            vec,
            len(ranges),
            file_offset,
        )
        if done < 0:
            _raise_errno(-done, "dma-buf " + ("write" if is_write else "read"))
        return done

    def _rw(
        self,
        is_write: bool,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        sub = Submission(size=size, file_offset=file_offset, buf_offset=buf_offset)
        region = self._backend.region(buf_base)
        slot = self._slot(buf_base, region)
        self._backend.synchronize_stream(raw_stream)

        tail = size % self._block_size
        whole = size - tail
        done = 0
        if whole:
            done = self._ring_rwv(
                is_write, slot, region, [(buf_offset, whole)], file_offset
            )
        if tail and done == whole:
            done += self._tail(
                is_write, buf_base + buf_offset + whole, tail, file_offset + whole
            )
        sub.result.value = done
        return sub

    def _rwv(
        self,
        is_write: bool,
        buf_base: int,
        ranges: Sequence[tuple[int, int]],
        file_offset: int,
        raw_stream: int,
    ) -> Submission:
        total = sum(size for _, size in ranges)
        if total % self._block_size:
            raise ValueError(
                f"a vectored transfer must be whole {self._block_size}-byte "
                f"blocks, not {total} bytes"
            )
        first = ranges[0][0] if ranges else 0
        sub = Submission(size=total, file_offset=file_offset, buf_offset=first)
        region = self._backend.region(buf_base)
        slot = self._slot(buf_base, region)
        self._backend.synchronize_stream(raw_stream)
        sub.result.value = self._ring_rwv(is_write, slot, region, ranges, file_offset)
        return sub

    def _tail(self, is_write: bool, dev_ptr: int, size: int, file_offset: int) -> int:
        """Move the last partial block through host memory.

        A write stores the whole block, zero padded: slab allocations are
        block aligned, so the padding lies inside the object's own space.
        """
        hip = self._backend.hip_library()
        host = (ctypes.c_char * len(self._bounce)).from_buffer(self._bounce)
        try:
            block = memoryview(self._bounce)[: self._block_size]
            if is_write:
                ctypes.memset(host, 0, self._block_size)
                err = hip.hipMemcpy(host, dev_ptr, size, _HIP_MEMCPY_DEVICE_TO_HOST)
                if err != 0:
                    raise RuntimeError(f"hipMemcpy failed: {err}")
                os.pwritev(self._fd, [block], file_offset)
            else:
                os.preadv(self._fd, [block], file_offset)
                err = hip.hipMemcpy(dev_ptr, host, size, _HIP_MEMCPY_HOST_TO_DEVICE)
                if err != 0:
                    raise RuntimeError(f"hipMemcpy failed: {err}")
            block.release()
        finally:
            del host
        return size
