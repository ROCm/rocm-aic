#!/bin/bash
# Run the whole micro-test matrix inside the guest, as root, and print one
# line per case.  A case passes when run-test.sh exits the way the case
# expects: some cases are there to show what cannot work.
#
#   sudo ./run-all.sh [LOG_DIR]
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
logs=${1:-/tmp/kvsgl-logs}
mkdir -p "$logs"
vec_kernel=no
grep -q io_readv_fixed /proc/kallsyms && vec_kernel=yes

failed=0
n=0

# case NAME EXPECT ARGS...   EXPECT is ok, or refused for a case that must fail
case_() {
    local name=$1 expect=$2
    shift 2
    n=$((n + 1))
    local log
    log=$(printf '%s/%02d.log' "$logs" "$n")
    local got=ok
    "$here/run-test.sh" "$@" > "$log" 2>&1 || got=refused
    local verdict=PASS
    [ "$got" = "$expect" ] || { verdict=FAIL; failed=$((failed + 1)); }
    local detail
    detail=$(grep -E "^  (PRP|SGL): [1-9]|work request\(s\)" "$log" | sed -E 's/^ +//; s/, [0-9]+ bytes in .*//' |
        sort -u | paste -sd ';' | sed 's/;/; /g')
    printf '%-4s %-52s %-8s %s\n' "$verdict" "$name" "$got" "${detail:-}"
}

echo "kernel $(uname -r), vectored dma-buf I/O: $vec_kernel"
printf '%-4s %-52s %-8s %s\n' "" "case" "result" "commands"

# --- QEMU's emulated NVMe, 512-byte LBAs ---------------------------------------
case_ "qemu: block per SQE, PRP"                    ok      --dev qemu --mode sqe --sgl-threshold 32768
case_ "qemu: block per SQE, SGL forced"             ok      --dev qemu --mode sqe --sgl-threshold 1
case_ "qemu: block per SQE, 5000-byte blocks"       refused --dev qemu --mode sqe --block-bytes 5000 --sgl-threshold 32768
if [ "$vec_kernel" = yes ]; then
    case_ "qemu: vectored, 64 x 5120 bytes"         ok      --dev qemu --mode vec
    case_ "qemu: vectored, 64 x 5000 bytes"         ok      --dev qemu --mode vec --block-bytes 5000
    case_ "qemu: vectored, 128 x 100 bytes"         ok      --dev qemu --mode vec --block-bytes 100 --chunk-blocks 64 \
        --layers 2 --num-blocks 4096 --max-segs 1024
    case_ "qemu: vectored, 400 x 512 bytes, one SQE" ok     --dev qemu --mode vec --block-bytes 512 --chunk-blocks 200 \
        --layers 2 --num-blocks 4096 --max-segs 1024
    case_ "qemu: vectored, 28 layers x 16 x 32 KiB, one SQE" ok --dev qemu --mode vec --block-bytes 32768 --layers 28 \
        --chunk-blocks 16 --num-blocks 512 --max-segs 1024
    case_ "qemu: vectored, 64 x 5000 bytes, HIP VMM export" ok --dev qemu --mode vec --block-bytes 5000 --export vmm
    case_ "qemu: vectored, 5002-byte blocks (not dword)" refused --dev qemu --mode vec --block-bytes 5002 \
        --chunk-blocks 128 --layers 2 --num-blocks 1024
fi
case_ "qemu: 28 layers x 16 x 32 KiB, block per SQE" ok     --dev qemu --mode sqe --block-bytes 32768 --layers 28 \
    --chunk-blocks 16 --num-blocks 512

# --- SPDK vfio-user NVMe, 4096-byte LBAs ----------------------------------------
if lsblk -d -n -o MODEL | grep -q SPDK; then
    spdk=(--dev spdk --disk-off $((64 << 20)))
    case_ "spdk: block per SQE, 8192-byte blocks"   ok      "${spdk[@]}" --mode sqe --block-bytes 8192
    case_ "spdk: block per SQE, 5120-byte blocks"   refused "${spdk[@]}" --mode sqe
    if [ "$vec_kernel" = yes ]; then
        case_ "spdk: vectored, 64 x 5120 bytes"     ok      "${spdk[@]}" --mode vec
        case_ "spdk: vectored, 512 x 5000 bytes, one SQE" ok "${spdk[@]}" --mode vec --block-bytes 5000 \
            --chunk-blocks 128 --num-blocks 512 --max-segs 1024
    fi
fi

# --- RDMA NIC, dma-buf memory region ---------------------------------------------
if [ -d /sys/class/infiniband ] && [ -n "$(ls /sys/class/infiniband)" ]; then
    case_ "rdma: 64 x 5120 bytes, 8 SGEs a work request" ok --mode rdma --max-segs 8
    case_ "rdma: 64 x 5000 bytes, 8 SGEs a work request" ok --mode rdma --max-segs 8 --block-bytes 5000
    case_ "rdma: 64 x 5120 bytes, 1 SGE a work request"  ok --mode rdma --max-segs 1
    case_ "rdma: 64 x 5000 bytes, HIP VMM export"        ok --mode rdma --max-segs 8 --block-bytes 5000 --export vmm
fi

echo "$((n - failed)) of $n cases as expected; logs in $logs"
[ "$failed" -eq 0 ]
