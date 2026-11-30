#!/bin/bash
# Inside the guest, after every boot with a passed-through GPU: mount the host
# share, load amdgpu on the real GPU and take NVMe multipath out of the way.
#
#   sudo ./guest-setup.sh
#
# The guest image is built for the emulated GPU and carries no GPU firmware.
# Stage the host's in the share first, decompressed, as fw-amdgpu/:
#
#   for f in /lib/firmware/amdgpu/*.zst; do
#       zstd -dq "$f" -o "$SHARE/fw-amdgpu/$(basename "${f%.zst}")"
#   done
set -euo pipefail

share=/mnt/host
if ! mountpoint -q "$share"; then
    mkdir -p "$share"
    mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576,cache=mmap,nosuid,nodev hostfs "$share"
fi

if [ ! -e /dev/kfd ]; then
    # The emulated GPU's discovery blob must not sit beside real firmware.
    if [ -e /lib/firmware/amdgpu/ip_discovery.bin ]; then
        mkdir -p /lib/firmware/amdgpu-emulated
        mv /lib/firmware/amdgpu/ip_discovery.bin /lib/firmware/amdgpu-emulated/
    fi
    cp -n "$share"/fw-amdgpu/*.bin /lib/firmware/amdgpu/
    modprobe amdgpu
    for _ in $(seq 60); do [ -e /dev/kfd ] && break; sleep 1; done
fi
[ -e /dev/kfd ] || { echo "amdgpu did not come up" >&2; exit 1; }

# As in ../guest-setup.sh: a multipath head device has no dma-buf I/O support.
if [ "$(cat /sys/module/nvme_core/parameters/multipath 2>/dev/null)" = Y ]; then
    modprobe -r nvme nvme_rdma nvme_tcp nvme_fabrics 2> /dev/null || true
    modprobe -r nvme_core
    modprobe nvme_core multipath=N
    modprobe nvme
    udevadm settle
fi

vram=$(cat /sys/class/drm/card*/device/mem_info_vis_vram_total 2> /dev/null | sort -n | tail -1)
echo "ready: $(uname -r), /dev/kfd, $((vram >> 20)) MiB of CPU-visible VRAM," \
     "multipath=$(cat /sys/module/nvme_core/parameters/multipath)"
