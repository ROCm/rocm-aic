#!/bin/bash
# On the host: boot the PoC guest with a real GPU passed through, and a QEMU
# NVMe whose vram-dev is that GPU, so NVMe commands with data pointers in the
# GPU's VRAM BAR are served out of real VRAM.
#
#   GPU_BDF=0000:10:00.0 ./host-run-vm.sh [qemu-tool run-vm options]
#
# First give the GPU to vfio-pci and let this user open its IOMMU group:
#
#   sudo driverctl --nosave set-override "$GPU_BDF" vfio-pci
#   group=$(basename "$(readlink /sys/bus/pci/devices/$GPU_BDF/iommu_group)")
#   sudo chgrp kvm /dev/vfio/$group && sudo chmod 660 /dev/vfio/$group
#
# and afterwards give it back: sudo driverctl --nosave unset-override "$GPU_BDF"
#
# Environment:
#   GPU_BDF      the GPU's PCI address (required)
#   QEMU_DIR     directory of the fork's qemu-system-x86_64 with qemu/0001
#   QEMU_SHARE   that build's data directory (BIOS images), if not its default
#   IMAGES       qemu-tool's image directory (default /var/lib/qemu-tool/images)
#   VM_NAME      guest whose disk IMAGES holds (default kvsgl-1)
#   SHARE        host directory the guest mounts as hostfs
#   SSH_PORT, VCPUS, VMEM
set -euo pipefail

gpu=${GPU_BDF:?set GPU_BDF to the PCI address of the GPU to pass through}
qemu_dir=${QEMU_DIR:?set QEMU_DIR to the directory holding the patched qemu-system-x86_64}
images=${IMAGES:-/var/lib/qemu-tool/images}
name=${VM_NAME:-kvsgl-1}
share=${SHARE:?set SHARE to the host directory to share with the guest}

args=()
[ -n "${QEMU_SHARE:-}" ] && args+=(--qemu-arg=-L "--qemu-arg=$QEMU_SHARE")

# The NVMe is added by hand rather than with --nvme, which opens the image
# with cache.direct=on.  QEMU serves a command into VRAM by handing the block
# layer a pointer into its mmap of the GPU's BAR, and O_DIRECT cannot pin a
# VFIO BAR mapping (it has no struct pages), so every such command fails with
# a media error.  Buffered I/O copies through the mapping instead.
nvme_image=$images/$name-nvme1.qcow2
[ -e "$nvme_image" ] || qemu-img create -q -f qcow2 "$nvme_image" "${NVME_SIZE:-64G}"
drive="file=$nvme_image,format=qcow2,if=none,id=nvme-1,aio=threads,cache.direct=off,discard=unmap,detect-zeroes=unmap"
device="nvme,serial=$name-nvme1,id=nvme-1-dev,vram-dev=vfio-host1,vram-bar=${VRAM_BAR:-0}"
args+=(--qemu-arg=-drive "--qemu-arg=$drive" --qemu-arg=-device "--qemu-arg=$device"
    --qemu-arg=-device "--qemu-arg=nvme-ns,drive=nvme-1,bus=nvme-1-dev,nsid=1")

exec qemu-tool run-vm --images "$images" --vm-name "$name" --ssh-port "${SSH_PORT:-2222}" \
    --vcpus "${VCPUS:-16}" --vmem "${VMEM:-32768}" --nvme 0 --filesystem "$share" \
    --pci-hostdev "$gpu" --qemu-path "$qemu_dir" "${args[@]}" "$@"
