#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Make dma-bufs of several kinds and hand them to a second process.

Something for dmabuf_inspect.py to look at: a udmabuf over a memfd and a
dma-heap allocation, both system memory, and GPU memory from the HIP virtual
memory API, each named and each passed over a Unix socket (SCM_RIGHTS) to a
child that just holds them. Both processes then sleep.

    sudo python3 dmabuf_zoo.py [SECONDS]
"""

import ctypes
import fcntl
import os
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ipc"))

MIB = 1 << 20
UDMABUF_CREATE = 0x40187542  # _IOW('u', 0x42, struct udmabuf_create)
DMA_HEAP_IOCTL_ALLOC = 0xC0184800  # _IOWR('H', 0, struct dma_heap_allocation_data)
DMA_BUF_SET_NAME = 0x40086201  # _IOW('b', 1, const char *)
F_ADD_SEALS, F_SEAL_SHRINK = 1033, 2


def set_name(fd, name):
    fcntl.ioctl(fd, DMA_BUF_SET_NAME, name.encode() + b"\0")


def udmabuf(nbytes):
    memfd = os.memfd_create("zoo", os.MFD_ALLOW_SEALING)
    os.ftruncate(memfd, nbytes)
    fcntl.fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK)
    # The new fd is the ioctl's return value, which fcntl.ioctl drops when it
    # is given a buffer.
    libc = ctypes.CDLL(None, use_errno=True)
    request = ctypes.create_string_buffer(struct.pack("=IIQQ", memfd, 0, 0, nbytes))
    with open("/dev/udmabuf", "rb") as dev:
        fd = libc.ioctl(dev.fileno(), ctypes.c_ulong(UDMABUF_CREATE), request)
    if fd < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return fd


def heap(nbytes, name="system"):
    with open(f"/dev/dma_heap/{name}", "rb") as dev:
        data = bytearray(struct.pack("=QIIQ", nbytes, 0, os.O_RDWR | os.O_CLOEXEC, 0))
        fcntl.ioctl(dev, DMA_HEAP_IOCTL_ALLOC, data)
        return struct.unpack("=QIIQ", data)[1]


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    made = {}
    for name, make in (("zoo-udmabuf", lambda: udmabuf(8 * MIB)), ("zoo-heap", lambda: heap(16 * MIB))):
        try:
            made[name] = make()
        except OSError as error:
            print(f"{name}: {error}")
    try:
        from ipc_dmabuf_test import VramBuffer

        vram = VramBuffer(64 * MIB)
        vram.put(bytes(range(256)) * (vram.nbytes // 256))
        made["zoo-vram-vmm"] = vram.fd
    except Exception as error:  # no GPU, or no ROCm runtime
        print(f"zoo-vram-vmm: {error}")
    for name, fd in made.items():
        try:
            set_name(fd, name)
        except OSError as error:
            print(f"naming {name}: {error}")

    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    child = os.fork() if "zoo-vram-vmm" not in made else None
    if child is None:
        # The GPU runtime does not survive a fork: start the holder afresh.
        import subprocess

        holder = subprocess.Popen(
            [sys.executable, "-c", "import socket,sys,time; s=socket.socket(fileno=int(sys.argv[1])); "
             "m,f,_,_=socket.recv_fds(s,64,16); print('holder',__import__('os').getpid(),'holds fds',f,flush=True); time.sleep(float(sys.argv[2]))",
             str(theirs.fileno()), str(seconds)],
            pass_fds=[theirs.fileno()],
        )
    elif child == 0:
        _, fds, _, _ = socket.recv_fds(theirs, 64, 16)
        print("holder", os.getpid(), "holds fds", fds, flush=True)
        time.sleep(seconds)
        os._exit(0)
    socket.send_fds(ours, [b"fds"], list(made.values()))
    print("owner", os.getpid(), "made", {name: fd for name, fd in made.items()}, flush=True)
    time.sleep(seconds)
    if child is None:
        holder.wait()


if __name__ == "__main__":
    main()
