# SPDX-License-Identifier: Apache-2.0
"""A minimal io_uring for dma-buf registered buffers, on raw system calls.

A ring whose fixed-buffer slots hold dma-bufs registered against one storage
target, and reads and writes of byte ranges of such a buffer. It is written
against the system calls so that it needs neither liburing nor a compiled
extension.

This is the file patches/lmcache/18 adds to LMCache as
``gds_backends/_iouring.py``, copied so that this package depends on nothing
but vLLM.

The dma-buf registration and the vectored fixed-buffer opcodes on a dma-buf
are not in every kernel; a kernel without them fails the registration with
``EOPNOTSUPP`` or ``EINVAL``, or the vectored request with ``EOPNOTSUPP``.
"""

# Standard
from typing import Sequence
import ctypes
import errno
import mmap
import os
import struct
import threading

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long

# The io_uring system calls have the same numbers on every architecture.
_NR_IO_URING_SETUP = 425
_NR_IO_URING_ENTER = 426
_NR_IO_URING_REGISTER = 427

_IORING_OFF_SQ_RING = 0
_IORING_OFF_CQ_RING = 0x8000000
_IORING_OFF_SQES = 0x10000000
_IORING_ENTER_GETEVENTS = 1

_IORING_REGISTER_BUFFERS2 = 15
_IORING_REGISTER_BUFFERS_UPDATE = 16
_IORING_RSRC_REGISTER_SPARSE = 1
_IORING_RSRC_UPDATE_EXTENDED = 1 << 1
_IO_REGBUF_TYPE_EMPTY = 0
_IO_REGBUF_TYPE_DMABUF = 2

_IORING_OP_READ_FIXED = 4
_IORING_OP_WRITE_FIXED = 5
_IORING_OP_READV_FIXED = 60
_IORING_OP_WRITEV_FIXED = 61

# struct io_uring_params: seven u32, three reserved u32, then the two offset
# structs of eight u32 and one u64 each.
_PARAMS = struct.Struct("=10I" + "8IQ" + "8IQ")
# struct io_uring_sqe, the fields a fixed-buffer read or write uses.
_SQE = struct.Struct("=BBHiQQIIQHHiQQ")
_CQE = struct.Struct("=QiI")
# struct io_uring_rsrc_register / io_uring_rsrc_update2 / io_uring_regbuf_desc.
_RSRC_REGISTER = struct.Struct("=IIQQQ")
_RSRC_UPDATE2 = struct.Struct("=IIQQII")
_REGBUF_DESC = struct.Struct("=IIQQii6Q")
_IOVEC = struct.Struct("=QQ")

_ENTRIES = 128
# The dma-buf series documents a spurious -EAGAIN; such a request is reissued.
_EAGAIN_RETRIES = 8


def _syscall(number: int, *args: object) -> int:
    ret = _libc.syscall(ctypes.c_long(number), *args)
    if ret < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return ret


class DmabufRing:
    """An io_uring bound to one storage target, with dma-buf buffer slots.

    Every transfer is synchronous. The ring is safe to share between threads;
    transfers on one ring run one at a time.
    """

    def __init__(self, target_fd: int, nr_slots: int) -> None:
        """Create the ring and an empty table of ``nr_slots`` buffer slots.

        Args:
            target_fd: Descriptor of the block device or file transfers go
                to. The caller keeps it open for the life of the ring.
            nr_slots: Number of buffers that can be registered at once.

        Raises:
            OSError: If the kernel refuses the ring or the buffer table.
        """
        self._target_fd = target_fd
        self._nr_slots = nr_slots
        self._lock = threading.Lock()

        params = ctypes.create_string_buffer(_PARAMS.size)
        self._fd = _syscall(_NR_IO_URING_SETUP, ctypes.c_uint(_ENTRIES), params)
        try:
            fields = _PARAMS.unpack_from(params)
            sq_entries, cq_entries = fields[0], fields[1]
            self._sq_entries = sq_entries
            sq_off, cq_off = fields[10:19], fields[19:28]
            self._sq_head_off, self._sq_tail_off, self._sq_mask_off = sq_off[0:3]
            self._sq_array_off = sq_off[6]
            self._cq_head_off, self._cq_tail_off, self._cq_mask_off = cq_off[0:3]
            self._cq_cqes_off = cq_off[5]
            self._sq = self._map(
                self._sq_array_off + sq_entries * 4, _IORING_OFF_SQ_RING
            )
            self._cq = self._map(
                self._cq_cqes_off + cq_entries * _CQE.size, _IORING_OFF_CQ_RING
            )
            self._sqes = self._map(sq_entries * _SQE.size, _IORING_OFF_SQES)
            self._sq_mask = struct.unpack_from("=I", self._sq, self._sq_mask_off)[0]
            self._cq_mask = struct.unpack_from("=I", self._cq, self._cq_mask_off)[0]

            sparse = _RSRC_REGISTER.pack(nr_slots, _IORING_RSRC_REGISTER_SPARSE, 0, 0, 0)
            _syscall(
                _NR_IO_URING_REGISTER,
                ctypes.c_int(self._fd),
                ctypes.c_uint(_IORING_REGISTER_BUFFERS2),
                ctypes.c_char_p(sparse),
                ctypes.c_uint(len(sparse)),
            )
        except BaseException:
            os.close(self._fd)
            raise

    def _map(self, size: int, offset: int) -> mmap.mmap:
        return mmap.mmap(
            self._fd,
            size,
            flags=mmap.MAP_SHARED | mmap.MAP_POPULATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            offset=offset,
        )

    def close(self) -> None:
        """Release the ring and with it every buffer registration."""
        with self._lock:
            if self._fd < 0:
                return
            for ring_map in (self._sq, self._cq, self._sqes):
                ring_map.close()
            os.close(self._fd)
            self._fd = -1

    def _update_slot(self, slot: int, regbuf_type: int, dmabuf_fd: int) -> None:
        if not 0 <= slot < self._nr_slots:
            raise ValueError(f"buffer slot {slot} out of range")
        target_fd = self._target_fd if regbuf_type == _IO_REGBUF_TYPE_DMABUF else 0
        desc = ctypes.create_string_buffer(
            _REGBUF_DESC.pack(regbuf_type, 0, 0, 0, dmabuf_fd, target_fd, *([0] * 6))
        )
        update = _RSRC_UPDATE2.pack(
            slot, _IORING_RSRC_UPDATE_EXTENDED, ctypes.addressof(desc), 0, 1, 0
        )
        with self._lock:
            _syscall(
                _NR_IO_URING_REGISTER,
                ctypes.c_int(self._fd),
                ctypes.c_uint(_IORING_REGISTER_BUFFERS_UPDATE),
                ctypes.c_char_p(update),
                ctypes.c_uint(len(update)),
            )

    def register_dmabuf(self, slot: int, dmabuf_fd: int) -> None:
        """Register a dma-buf in ``slot`` against the ring's storage target.

        Args:
            slot: The buffer slot to fill.
            dmabuf_fd: The dma-buf. The registration holds its own reference.

        Raises:
            OSError: ``EOPNOTSUPP`` or ``EINVAL`` from a kernel or a storage
                target without dma-buf I/O; whatever the exporter or the
                storage driver returns otherwise.
        """
        self._update_slot(slot, _IO_REGBUF_TYPE_DMABUF, dmabuf_fd)

    def unregister(self, slot: int) -> None:
        """Empty ``slot``, dropping the registration it held."""
        self._update_slot(slot, _IO_REGBUF_TYPE_EMPTY, 0)

    def transfer(
        self,
        slot: int,
        is_write: bool,
        ranges: Sequence[tuple[int, int]],
        file_offset: int,
    ) -> int:
        """Move byte ranges of a registered dma-buf to or from the target.

        The ranges' bytes, in order, are one contiguous extent of the target
        starting at ``file_offset``. One range is a plain fixed-buffer read or
        write; several are one vectored request, which the kernel turns into
        storage commands that scatter or gather across the ranges.

        Args:
            slot: The slot the dma-buf is registered in.
            is_write: True moves the dma-buf's bytes to the target.
            ranges: ``(offset into the dma-buf, length)`` pairs.
            file_offset: Offset of the extent in the target.

        Returns:
            The number of bytes moved.

        Raises:
            OSError: The request's error, with ``EOPNOTSUPP`` for a vectored
                request on a kernel without vectored dma-buf I/O.
        """
        return self.transfer_many([(slot, is_write, ranges, file_offset)])[0]

    def transfer_many(
        self,
        requests: Sequence[tuple[int, bool, Sequence[tuple[int, int]], int]],
    ) -> list[int]:
        """Run several transfers at once and wait for all of them.

        The requests are queued together, so the storage device sees them
        side by side instead of one after another.

        Args:
            requests: ``(slot, is_write, ranges, file_offset)`` per transfer,
                as for :meth:`transfer`.

        Returns:
            The number of bytes each request moved, in request order.

        Raises:
            OSError: The error of the first request that failed, once every
                request has completed.
        """
        keep: list[ctypes.Array] = []
        sqes: list[bytes] = []
        for slot, is_write, ranges, file_offset in requests:
            if not ranges:
                sqes.append(b"")
                continue
            if len(ranges) == 1:
                opcode = _IORING_OP_WRITE_FIXED if is_write else _IORING_OP_READ_FIXED
                addr, length = ranges[0]
            else:
                opcode = (
                    _IORING_OP_WRITEV_FIXED if is_write else _IORING_OP_READV_FIXED
                )
                iovecs = ctypes.create_string_buffer(_IOVEC.size * len(ranges))
                for index, (offset, size) in enumerate(ranges):
                    _IOVEC.pack_into(iovecs, index * _IOVEC.size, offset, size)
                keep.append(iovecs)
                addr, length = ctypes.addressof(iovecs), len(ranges)
            sqes.append(
                _SQE.pack(
                    opcode, 0, 0, self._target_fd, file_offset, addr, length, 0,
                    len(sqes), slot, 0, 0, 0, 0,
                )  # fmt: skip
            )

        results = [0] * len(sqes)
        pending = [index for index, sqe in enumerate(sqes) if sqe]
        with self._lock:
            for _ in range(_EAGAIN_RETRIES):
                for first in range(0, len(pending), self._sq_entries):
                    window = pending[first : first + self._sq_entries]
                    done = self._submit_and_wait([sqes[index] for index in window])
                    for index in window:
                        results[index] = done[index]
                pending = [i for i in pending if results[i] == -errno.EAGAIN]
                if not pending:
                    break
        del keep
        for result in results:
            if result < 0:
                raise OSError(-result, os.strerror(-result))
        return results

    def _submit_and_wait(self, sqes: Sequence[bytes]) -> dict[int, int]:
        """Queue requests, wait for all of them; results by user data."""
        count = len(sqes)
        tail = struct.unpack_from("=I", self._sq, self._sq_tail_off)[0]
        for sqe in sqes:
            index = tail & self._sq_mask
            self._sqes[index * _SQE.size : (index + 1) * _SQE.size] = sqe
            struct.pack_into("=I", self._sq, self._sq_array_off + index * 4, index)
            tail = (tail + 1) & 0xFFFFFFFF
        struct.pack_into("=I", self._sq, self._sq_tail_off, tail)

        results: dict[int, int] = {}
        to_submit = count
        while len(results) < count:
            try:
                _syscall(
                    _NR_IO_URING_ENTER,
                    ctypes.c_int(self._fd),
                    ctypes.c_uint(to_submit),
                    ctypes.c_uint(count - len(results)),
                    ctypes.c_uint(_IORING_ENTER_GETEVENTS),
                    None,
                    ctypes.c_size_t(0),
                )
            except InterruptedError:
                # The requests are queued; wait again without resubmitting.
                pass
            to_submit = 0
            head = struct.unpack_from("=I", self._cq, self._cq_head_off)[0]
            ready = struct.unpack_from("=I", self._cq, self._cq_tail_off)[0]
            while head != ready:
                offset = self._cq_cqes_off + (head & self._cq_mask) * _CQE.size
                user_data, result, _ = _CQE.unpack_from(self._cq, offset)
                results[user_data] = result
                head = (head + 1) & 0xFFFFFFFF
            struct.pack_into("=I", self._cq, self._cq_head_off, head)
        return results
