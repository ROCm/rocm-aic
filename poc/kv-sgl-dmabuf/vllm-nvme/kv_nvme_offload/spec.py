# SPDX-License-Identifier: Apache-2.0
"""An offloading spec whose medium is an NVMe device written from VRAM.

vLLM's OffloadingConnector moves KV blocks between the GPU and an offloaded
medium that a spec provides. The specs vLLM ships put the blocks in host
memory first (``CPUOffloadingSpec``) and tier out to storage from there. This
one has no host tier: its worker exports the KV cache's memory as dma-bufs,
registers them with io_uring against an NVMe device, and stores and loads
blocks with fixed-buffer I/O, so the device's commands carry addresses in the
GPU's VRAM. A chunk's blocks go out as vectored requests, which a kernel with
vectored dma-buf I/O turns into NVMe commands with one SGL descriptor a block.

It is loaded out of tree, with nothing in vLLM changed::

    --kv-transfer-config '{
      "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "spec_name": "NvmeDmabufOffloadingSpec",
        "spec_module_path": "kv_nvme_offload.spec",
        "nvme_path": "/dev/nvme0n1",
        "nvme_bytes_to_use": 68719476736,
        "block_size": 256}}'

``nvme_path`` is a raw NVMe block device or a preallocated file on XFS, and
its first ``nvme_bytes_to_use`` bytes are overwritten.

``vectored`` (default true) sends a chunk's scattered blocks as one request.
That needs the vectored dma-buf kernel patch and, as that patch stands, a
controller with SGL support. Without either, or with ``"vectored": false``,
every contiguous run of blocks is a request of its own, which the dma-buf
I/O in the kernel serves on any controller; the worker falls back to that by
itself the first time a vectored request is refused.

``verify`` (default false) checks every transfer after it is made: the
worker reads the device extent back through host memory, copies the VRAM
ranges out with hipMemcpy, and compares the two. It is for testing: it makes
every transfer several times slower.

The index of what is stored, and its eviction, are ``CPUOffloadingSpec``'s:
that manager hands out chunk numbers, and here a chunk number is a slot on
the device instead of a row of a host tensor.

Limits, this being a proof of concept: one worker (no tensor or pipeline
parallelism), the direct layout only, pages that are whole 512-byte sectors,
and an index that does not survive the process.
"""

from __future__ import annotations

import bisect
import ctypes
import dataclasses
import errno
import fcntl
import mmap
import os
import stat
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

from .ring import DmabufRing

# Under vLLM's logger, so that its configuration applies.
logger = init_logger("vllm.kv_nvme_offload")

_SECTOR = 512
# dma-bufs registered with the ring at once: the KV cache is one allocation,
# or one a layer.
_RING_SLOTS = 256
# Ranges in one vectored request; the kernel takes 1024.
_RANGES_PER_REQUEST = 512
_DMA_BUF_SET_NAME = 0x40086201  # _IOW('b', 1, const char *)


class _VramDmabufs:
    """dma-bufs of this process's device memory, found by address.

    Each allocation is exported once and registered in a slot of the ring.
    An ordinary allocation, such as vLLM's plain KV cache, is exported by
    address through the ROCm runtime. Memory from the HIP virtual memory API,
    such as vLLM's extensible KV cache, is not known to that call; its
    allocation handle is looked up and exported instead, which needs the
    cache to have been created exportable (see ``connector.py``).
    """

    def __init__(self, ring: DmabufRing) -> None:
        self._ring = ring
        self._lock = threading.Lock()
        self._bases: list[int] = []
        # (base address, size, ring slot, dma-buf fd), sorted by base.
        self._regions: list[tuple[int, int, int, int]] = []
        hsa = self._hsa = ctypes.CDLL("libhsa-runtime64.so.1")
        hsa.hsa_amd_portable_export_dmabuf.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        status = hsa.hsa_init()
        if status != 0:
            raise RuntimeError(f"hsa_init failed: 0x{status:x}")
        hip = self._hip = ctypes.CDLL("libamdhip64.so")
        hip.hipMemRetainAllocationHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        hip.hipMemExportToShareableHandle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_ulonglong,
        ]
        hip.hipMemGetAddressRange.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        hip.hipMemRelease.argtypes = [ctypes.c_void_p]

    def _export(self, address: int, size: int) -> tuple[int, int, int, str]:
        """Export the allocation behind an address.

        Returns:
            The dma-buf, the address of its first byte, its size, and how it
            was exported.
        """
        fd = ctypes.c_int(-1)
        offset = ctypes.c_uint64(0)
        status = self._hsa.hsa_amd_portable_export_dmabuf(
            address, size, ctypes.byref(fd), ctypes.byref(offset)
        )
        if status == 0:
            nbytes = os.lseek(fd.value, 0, os.SEEK_END)
            return fd.value, address - offset.value, nbytes, "exported by address"

        hip = self._hip
        handle = ctypes.c_void_p()
        base = ctypes.c_void_p()
        nbytes_ = ctypes.c_size_t()
        if hip.hipMemRetainAllocationHandle(ctypes.byref(handle), address) != 0:
            raise RuntimeError(
                f"no dma-buf for the device memory at 0x{address:x}: the ROCm "
                f"runtime does not export it (0x{status:x}) and it has no "
                "virtual memory allocation handle"
            )
        try:
            # 1: hipMemHandleTypePosixFileDescriptor
            error = hip.hipMemExportToShareableHandle(ctypes.byref(fd), handle, 1, 0)
            if error != 0:
                raise RuntimeError(
                    f"the allocation at 0x{address:x} is not exportable ({error}): "
                    "the KV cache has to be created for export, which "
                    "kv_nvme_offload.connector.NvmeOffloadingConnector asks for"
                )
            error = hip.hipMemGetAddressRange(
                ctypes.byref(base), ctypes.byref(nbytes_), address
            )
            if error != 0:
                os.close(fd.value)
                raise RuntimeError(f"hipMemGetAddressRange(0x{address:x}): {error}")
        finally:
            hip.hipMemRelease(handle)
        return fd.value, int(base.value or 0), nbytes_.value, "its VMM handle exported"

    def locate(self, address: int, size: int) -> tuple[int, int]:
        """The ring slot and offset in its dma-buf of a device address."""
        with self._lock:
            index = bisect.bisect_right(self._bases, address) - 1
            if index >= 0:
                base, nbytes, slot, _ = self._regions[index]
                if address + size <= base + nbytes:
                    return slot, address - base
            fd, base, nbytes, how = self._export(address, size)
            if not (base <= address and address + size <= base + nbytes):
                os.close(fd)
                raise RuntimeError(
                    f"0x{address:x}+{size} is not inside its allocation "
                    f"0x{base:x}+{nbytes}"
                )
            slot = len(self._regions)
            if slot >= _RING_SLOTS:
                os.close(fd)
                raise RuntimeError("the KV cache spans more dma-bufs than ring slots")
            try:
                # Shows in /proc/PID/fdinfo and debugfs dma_buf/bufinfo.
                fcntl.ioctl(fd, _DMA_BUF_SET_NAME, f"vllm-kv-{slot}".encode() + b"\0")
            except OSError:
                pass
            self._ring.register_dmabuf(slot, fd)
            index = bisect.bisect_right(self._bases, base)
            self._bases.insert(index, base)
            self._regions.insert(index, (base, nbytes, slot, fd))
            logger.info(
                "KV cache memory at 0x%x (%d MiB) is dma-buf slot %d, %s",
                base,
                nbytes >> 20,
                slot,
                how,
            )
            return slot, address - base

    def close(self) -> None:
        with self._lock:
            for _, _, slot, fd in self._regions:
                self._ring.unregister(slot)
                os.close(fd)
            self._regions.clear()
            self._bases.clear()


class NvmeDmabufWorker(OffloadingWorker):
    """Stores and loads KV blocks between VRAM and an NVMe device.

    A chunk owns ``slot_bytes`` of the device. Inside the slot each
    (group, data reference) has a run of ``blocks_per_chunk`` pages, in the
    order vLLM lists them, so one chunk is one extent and its blocks, wherever
    they are in VRAM, can go out or come back in one vectored request per
    dma-buf.
    """

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_chunks: int,
        slot_bytes: int,
        path: str,
        vectored: bool = True,
        verify: bool = False,
    ) -> None:
        self._vectored = vectored
        self._verify = verify
        self._blocks_per_chunk = blocks_per_chunk
        self._slot_bytes = slot_bytes
        # Offset inside a chunk's slot, and page size, of each (group, ref).
        self._ref_offsets: list[list[tuple[int, int]]] = []
        offset = 0
        for refs in kv_caches.group_data_refs:
            row = []
            for ref in refs:
                if ref.page_size_bytes % _SECTOR:
                    raise ValueError(
                        f"a KV page of {ref.page_size_bytes} bytes is not whole "
                        f"{_SECTOR}-byte sectors"
                    )
                row.append((offset, ref.page_size_bytes))
                offset += ref.page_size_bytes * blocks_per_chunk
            self._ref_offsets.append(row)
        if offset > slot_bytes:
            raise ValueError(
                f"a chunk is {offset} bytes and its slot {slot_bytes}: tensor "
                "and pipeline parallelism are not supported"
            )

        self._fd = os.open(path, os.O_RDWR | os.O_DIRECT)
        capacity = os.lseek(self._fd, 0, os.SEEK_END)
        if num_chunks * slot_bytes > capacity:
            os.close(self._fd)
            raise ValueError(
                f"{path} holds {capacity} bytes, fewer than the "
                f"{num_chunks * slot_bytes} asked for"
            )
        kind = "block device" if stat.S_ISBLK(os.fstat(self._fd).st_mode) else "file"
        self._ring = DmabufRing(self._fd, _RING_SLOTS)
        self._dmabufs = _VramDmabufs(self._ring)
        # A thread a direction, and one for loads a step is waiting on.
        self._store_pool = ThreadPoolExecutor(1, thread_name_prefix="kv-nvme-store")
        self._load_pool = ThreadPoolExecutor(1, thread_name_prefix="kv-nvme-load")
        self._expedited_pool = ThreadPoolExecutor(1, thread_name_prefix="kv-nvme-fast")
        self._lock = threading.Lock()
        self._jobs: dict[int, Future] = {}
        self.stats = {"stores": 0, "loads": 0, "bytes": 0, "requests": 0, "ranges": 0}
        self.stats["vectored"] = vectored
        if verify:
            self.stats.update(verified_bytes=0, verify_failures=0)
            hip = self._hip = ctypes.CDLL("libamdhip64.so")
            hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        logger.info(
            "NVMe KV offload: %d chunks of %d bytes (%d blocks each) on %s %s",
            num_chunks,
            slot_bytes,
            blocks_per_chunk,
            kind,
            path,
        )

    def _pieces(
        self, device_ptrs: DevicePointers, chunk_ids: np.ndarray
    ) -> list[tuple[int, int, int]]:
        """(device offset, VRAM address, size) of every page of a transfer."""
        per_chunk = self._blocks_per_chunk
        pieces = []
        first_chunk = 0
        for group in iter_pointer_groups(device_ptrs, per_chunk):
            chunks = chunk_ids[first_chunk : first_chunk + group.n_chunks]
            for ref_index, (ref_offset, page) in enumerate(
                self._ref_offsets[group.group_idx]
            ):
                start = group.dev_ptr_offset + ref_index * group.group_size
                for block in range(group.group_size):
                    position = group.skip + block
                    chunk = int(chunks[position // per_chunk])
                    pieces.append(
                        (
                            chunk * self._slot_bytes
                            + ref_offset
                            + (position % per_chunk) * page,
                            int(device_ptrs.ptrs[start + block]),
                            page,
                        )
                    )
            first_chunk += group.n_chunks
        if first_chunk != len(chunk_ids):
            raise ValueError("the transfer's chunks and blocks do not match")
        pieces.sort()
        return pieces

    def _requests(
        self, pieces: list[tuple[int, int, int]], is_store: bool, vectored: bool
    ) -> list[tuple[int, bool, list[tuple[int, int]], int]]:
        """Cut a transfer into requests: one device extent and the ranges of
        one dma-buf that fill it, or a single range if not vectored."""
        requests: list[tuple[int, bool, list[tuple[int, int]], int]] = []
        ranges: list[tuple[int, int]] = []
        slot = start = end = -1
        for device_offset, address, size in pieces:
            piece_slot, offset = self._dmabufs.locate(address, size)
            adjacent = bool(ranges) and ranges[-1][0] + ranges[-1][1] == offset
            if ranges and (
                piece_slot != slot
                or device_offset != end
                or len(ranges) >= _RANGES_PER_REQUEST
                or (not vectored and not adjacent)
            ):
                requests.append((slot, is_store, ranges, start))
                ranges = []
            if not ranges:
                slot, start, end = piece_slot, device_offset, device_offset
            if ranges and ranges[-1][0] + ranges[-1][1] == offset:
                # Adjacent in VRAM as well as on the device: one range.
                ranges[-1] = (ranges[-1][0], ranges[-1][1] + size)
            else:
                ranges.append((offset, size))
            end += size
        if ranges:
            requests.append((slot, is_store, ranges, start))
        return requests

    def _check(
        self, pieces: list[tuple[int, int, int]], job_id: int, is_store: bool
    ) -> None:
        """Compare what is on the device with what is in VRAM, piece by piece."""
        wrong = checked = 0
        for device_offset, address, size in pieces:
            padded = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
            with mmap.mmap(-1, padded) as disk:  # page aligned, for O_DIRECT
                os.preadv(self._fd, [memoryview(disk)[:size]], device_offset)
                vram = ctypes.create_string_buffer(size)
                # 2: hipMemcpyDeviceToHost
                if self._hip.hipMemcpy(vram, address, size, 2) != 0:
                    raise RuntimeError("hipMemcpy failed while verifying")
                if disk[:size] != vram.raw:
                    wrong += 1
            checked += size
        with self._lock:
            self.stats["verified_bytes"] += checked
            self.stats["verify_failures"] += wrong
        if wrong:
            logger.error(
                "NVMe KV %s job %d: %d of %d pieces differ between the device and VRAM",
                "store" if is_store else "load",
                job_id,
                wrong,
                len(pieces),
            )

    def _run(
        self,
        job_id: int,
        is_store: bool,
        device_ptrs: DevicePointers,
        chunk_ids: np.ndarray,
        ready: torch.cuda.Event,
    ) -> TransferResult:
        try:
            # A store reads KV the model may still be writing, and a load
            # writes blocks whose zeroing may still be queued: both follow
            # the work that was on the compute stream at submission.
            ready.synchronize()
            began = time.monotonic()
            pieces = self._pieces(device_ptrs, chunk_ids)
            requests = self._requests(pieces, is_store, self._vectored)
            try:
                moved = sum(self._ring.transfer_many(requests))
            except OSError as error:
                refused = error.errno in (errno.EOPNOTSUPP, errno.EINVAL)
                if not (self._vectored and refused):
                    raise
                # No vectored dma-buf I/O in this kernel, or none on this
                # controller. A partly moved transfer is moved again, whole.
                logger.warning(
                    "NVMe KV offload: a vectored request was refused (%s); "
                    "sending every contiguous run as its own request from here on",
                    error,
                )
                self._vectored = False
                self.stats["vectored"] = False
                requests = self._requests(pieces, is_store, False)
                moved = sum(self._ring.transfer_many(requests))
            elapsed = time.monotonic() - began
            if self._verify:
                self._check(pieces, job_id, is_store)
            with self._lock:
                self.stats["stores" if is_store else "loads"] += 1
                self.stats["bytes"] += moved
                self.stats["requests"] += len(requests)
                self.stats["ranges"] += sum(len(r[2]) for r in requests)
            if (self.stats["stores"] + self.stats["loads"]) % 8 == 0:
                logger.info("NVMe KV offload: %s", self.stats)
            logger.debug(
                "NVMe KV %s job %d: %d bytes, %d requests, %d ranges",
                "store" if is_store else "load",
                job_id,
                moved,
                len(requests),
                sum(len(r[2]) for r in requests),
            )
            return TransferResult(job_id, True, moved, elapsed)
        except Exception:
            logger.exception(
                "NVMe KV %s job %d failed", "store" if is_store else "load", job_id
            )
            return TransferResult(job_id, False)

    def _submit(
        self,
        pool: ThreadPoolExecutor,
        job_id: int,
        is_store: bool,
        device_ptrs: DevicePointers,
        spec: LoadStoreSpec,
    ) -> bool:
        assert isinstance(spec, BlockIDsLoadStoreSpec)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
        # The caller reuses its arrays; the job keeps its own.
        device_ptrs = dataclasses.replace(
            device_ptrs, ptrs=device_ptrs.ptrs.copy(), sizes=device_ptrs.sizes.copy()
        )
        future = pool.submit(
            self._run, job_id, is_store, device_ptrs, spec.block_ids.copy(), ready
        )
        with self._lock:
            self._jobs[job_id] = future
        return True

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        return self._submit(self._store_pool, job_id, True, device_ptrs, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        pool = self._expedited_pool if expedited else self._load_pool
        return self._submit(pool, job_id, False, device_ptrs, src_spec)

    def get_finished(self) -> list[TransferResult]:
        with self._lock:
            done = [job_id for job_id, future in self._jobs.items() if future.done()]
            futures = [self._jobs.pop(job_id) for job_id in done]
        return [future.result() for future in futures]

    def wait(self, job_ids: set[int]) -> None:
        with self._lock:
            futures = [self._jobs[j] for j in job_ids if j in self._jobs]
        wait_futures(futures)

    def shutdown(self) -> None:
        for pool in (self._store_pool, self._load_pool, self._expedited_pool):
            pool.shutdown(wait=True)
        logger.info("NVMe KV offload: %s", self.stats)
        self._dmabufs.close()
        self._ring.close()
        os.close(self._fd)


class NvmeDmabufOffloadingSpec(CPUOffloadingSpec):
    """``CPUOffloadingSpec`` with an NVMe device where its host memory was."""

    BLOCK_SIZE_ALIGNMENT = 4096

    def __init__(self, config: OffloadingConfig):
        extra = dict(config.extra_config)
        self.nvme_path = extra.get("nvme_path")
        nvme_bytes = extra.get("nvme_bytes_to_use")
        if not self.nvme_path or not nvme_bytes:
            raise ValueError(
                "nvme_path and nvme_bytes_to_use must be specified in "
                "kv_connector_extra_config"
            )
        if config.parallel.world_size > 1:
            raise ValueError("NvmeDmabufOffloadingSpec supports one worker only")
        # The chunk table is CPUOffloadingSpec's, sized from the device.
        extra["cpu_bytes_to_use"] = int(nvme_bytes)
        super().__init__(dataclasses.replace(config, extra_config=extra))

    def _uses_shared_region(self) -> bool:
        return False

    def create_worker(self, kv_caches: CanonicalKVCaches) -> NvmeDmabufWorker:  # type: ignore[override]
        return NvmeDmabufWorker(
            kv_caches,
            self.blocks_per_chunk,
            self.num_chunks,
            self.kv_bytes_per_chunk,
            self.nvme_path,
            vectored=bool(self.extra_config.get("vectored", True)),
            verify=bool(self.extra_config.get("verify", False)),
        )

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if not self._worker:
            self._worker = self.create_worker(kv_caches)  # type: ignore[assignment]
        assert self._worker is not None
        return self._worker
