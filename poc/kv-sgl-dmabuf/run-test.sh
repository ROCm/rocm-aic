#!/bin/bash
# Run one micro-test inside the guest, as root: start the I/O process, start
# the exporter, and for NVMe report from the kernel's own trace how many
# commands the transfers took and whether their data pointers were SGLs or
# PRPs.
#
#   sudo ./run-test.sh [--mode sqe|vec|rdma] [--layers N] [--num-blocks N]
#                      [--block-bytes N] [--chunk-blocks N] [--max-segs N]
#                      [--dev /dev/nvme0n1 | --dev qemu | --dev spdk]
#                      [--disk-off BYTES] [--sgl-threshold BYTES]
#                      [--export hsa|vmm]
#
# --dev qemu and --dev spdk pick the namespace of QEMU's emulated controller
# and of the SPDK vfio-user one by model, as their names swap between boots.
# --mode rdma uses the RDMA NIC instead of NVMe; --max-segs is then the SGEs
# of one work request.  --export vmm has the exporter allocate and export
# through the HIP virtual memory API, as vLLM and LMCache do, in place of
# hipMalloc and hsa_amd_portable_export_dmabuf.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
mode=sqe layers=4 num_blocks=256 block_bytes=5120 chunk_blocks=16 max_segs=64
dev=qemu disk_off=$((1 << 30)) sgl_threshold='' export=hsa

while [ $# -gt 0 ]; do
    case "$1" in
    --mode) mode=$2 ;;
    --layers) layers=$2 ;;
    --num-blocks) num_blocks=$2 ;;
    --block-bytes) block_bytes=$2 ;;
    --chunk-blocks) chunk_blocks=$2 ;;
    --max-segs) max_segs=$2 ;;
    --dev) dev=$2 ;;
    --disk-off) disk_off=$2 ;;
    --sgl-threshold) sgl_threshold=$2 ;;
    --export) export=$2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift 2
done

[ -e /dev/kfd ] || { echo "no /dev/kfd: load amdgpu first (sudo ./guest-setup.sh)" >&2; exit 1; }

sock=/dev/shm/kvsgl_fd.sock
exporter=("$here/build/kv_exporter" --layers "$layers" --num-blocks "$num_blocks" --block-bytes "$block_bytes")
[ "$export" = hsa ] || exporter+=(--vmm)

wait_for_channel() {
    for _ in $(seq 100); do
        [ -S "$sock" ] && return 0
        sleep 0.1
    done
    echo "the I/O process did not open $sock" >&2
    return 1
}

if [ "$mode" = rdma ]; then
    rm -f "$sock"
    "$here/build/kv_rdma" --chunk-blocks "$chunk_blocks" --max-sge "$max_segs" &
    io_pid=$!
    wait_for_channel
    "${exporter[@]}"
    wait "$io_pid"
    exit
fi

case "$dev" in
qemu) dev=/dev/$(lsblk -d -n -o NAME,MODEL | awk '/QEMU NVMe/ { print $1; exit }') ;;
spdk) dev=/dev/$(lsblk -d -n -o NAME,MODEL | awk '/SPDK/ { print $1; exit }') ;;
esac
[ -e "$dev" ] || { echo "no storage target $dev" >&2; exit 1; }
[ -z "$sgl_threshold" ] || echo "$sgl_threshold" > /sys/module/nvme/parameters/sgl_threshold

tracing=/sys/kernel/tracing
# The target is a block device, or a file on a filesystem on one.
blk=$dev
[ -b "$blk" ] || blk=$(df --output=source "$dev" | tail -1)
ctrl=$(basename "$(readlink -f "/sys/block/$(basename "$blk")/device")")

echo "kernel $(uname -r), $dev on $ctrl ($(cat "/sys/class/nvme/$ctrl/model" 2>/dev/null | xargs))," \
     "SGLS=$(nvme id-ctrl "/dev/$ctrl" 2>/dev/null | awk '/^sgls/ {print $3}')," \
     "sgl_threshold=$(cat /sys/module/nvme/parameters/sgl_threshold)"

# nvme-pci builds the data pointer of a dma-buf request in one of two
# functions; probing them says which kind each command got, and how many SGL
# descriptors.  (The nvme_setup_cmd tracepoint fires before the data pointer
# is built, so its flags field cannot tell.)
echo 0 > $tracing/tracing_on
echo > $tracing/trace
echo > $tracing/kprobe_events 2>/dev/null || true
echo 'p:kvsgl/sgl nvme_rq_setup_dmabuf_sgl descriptors=%dx:u32' >> $tracing/kprobe_events
echo 'p:kvsgl/prp nvme_rq_setup_dmabuf_map' >> $tracing/kprobe_events
echo 1 > $tracing/events/kvsgl/enable
echo 1 > $tracing/tracing_on

rm -f "$sock"
"$here/build/kv_io" --dev "$dev" --mode "$mode" --chunk-blocks "$chunk_blocks" --max-segs "$max_segs" \
    --disk-off "$disk_off" &
io_pid=$!
wait_for_channel
"${exporter[@]}"
rc=0
wait "$io_pid" || rc=$?

echo 0 > $tracing/tracing_on
echo 0 > $tracing/events/kvsgl/enable

echo "--- NVMe commands issued on the dma-buf, by data pointer type ---"
prp=$(grep -c " prp: (" $tracing/trace || true)
echo "  PRP: $prp command(s)"
if grep -q "descriptors=" $tracing/trace; then
    grep -o "descriptors=[0-9]*" $tracing/trace | sort -t '=' -k 2 -n | uniq -c |
        awk '{ split($2, d, "="); printf "  SGL: %d command(s) with %d data descriptor(s)\n", $1, d[2] }'
else
    echo "  SGL: 0 command(s)"
fi
echo > $tracing/kprobe_events
exit "$rc"
