#!/bin/bash
# Inside the guest, after every boot: mount the host share, load amdgpu on
# the emulated GPU, take NVMe multipath out of the way and build the
# micro-test from the share.
#
#   sudo ./guest-setup.sh
set -euo pipefail

share=/mnt/host
if ! mountpoint -q "$share"; then
    mkdir -p "$share"
    mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576,cache=mmap,nosuid,nodev hostfs "$share"
fi

# The discovery blob belongs to the rocjitsu build serving the GPU, so it is
# staged from the host: see README.md.
if [ ! -e /lib/firmware/amdgpu/ip_discovery.bin ]; then
    install -m 644 "$share/ip_discovery.bin" /lib/firmware/amdgpu/
fi
if [ ! -e /dev/kfd ]; then
    amdgpu-probe
    for _ in $(seq 60); do [ -e /dev/kfd ] && break; sleep 1; done
fi
[ -e /dev/kfd ] || { echo "amdgpu did not come up" >&2; exit 1; }

# A multipath head device has no dma-buf I/O support, and the SPDK controller
# reports itself multipath capable, so its namespace would refuse the
# registration.  The guest's root is not on NVMe, so the drivers can reload.
if [ "$(cat /sys/module/nvme_core/parameters/multipath 2>/dev/null)" = Y ]; then
    modprobe -r nvme nvme_rdma nvme_tcp nvme_fabrics 2> /dev/null || true
    modprobe -r nvme_core
    modprobe nvme_core multipath=N
    modprobe nvme
    udevadm settle
fi

mkdir -p /opt/kvsgl
cp "$share"/poc/*.cpp "$share"/poc/*.h "$share"/poc/*.sh "$share"/poc/Makefile /opt/kvsgl/
cp -r "$share"/poc/lmcache /opt/kvsgl/
make -C /opt/kvsgl > /dev/null
echo "ready: $(uname -r), $(ls /dev/kfd), multipath=$(cat /sys/module/nvme_core/parameters/multipath)," \
     "built /opt/kvsgl/build"
