// SPDX-License-Identifier: MIT
// kv_io: the LMCache stand-in, NVMe flavour.  Receives the KV cache's dma-buf
// fd over the fd channel, registers it with io_uring against an NVMe block
// device (or a file on one) and moves one KV "chunk" -- the blocks of one
// request, scattered through every layer of the paged KV cache -- between
// VRAM and a contiguous extent on disk without the data ever entering host
// memory.
//
// Two ways of describing the scatter:
//   --mode sqe   one READ_FIXED/WRITE_FIXED per KV block: N NVMe commands.
//   --mode vec   READV_FIXED/WRITEV_FIXED carrying the block list: one NVMe
//                command whose SGL has a data descriptor per KV block.  Needs
//                the vectored dma-buf kernel patch in kernel/.
//
// It checks both directions from outside the path under test: the extent on
// disk is read back through ordinary O_DIRECT host buffers, and VRAM is read
// back by the exporter process with hipMemcpy.
#include <cerrno>
#include <chrono>
#include <getopt.h>
#include <string>

#include <liburing.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>

#include "kvsgl.h"

// UAPI of the io_uring dma-buf series (not yet in the installed headers).
enum { IO_REGBUF_TYPE_DMABUF = 2 };
struct kvsgl_regbuf_desc {
    __u32 type;
    __u32 flags;
    __u64 size;
    __u64 uaddr;
    __s32 dmabuf_fd;
    __s32 target_fd;
    __u64 __resv[6];
};
#define KVSGL_RSRC_UPDATE_EXTENDED (1U << 1)
struct kvsgl_rsrc_update2 {
    __u32 offset;
    __u32 flags;
    __u64 data;
    __u64 tags;
    __u32 nr;
    __u32 resv;
};

struct op {
    uint64_t disk_off;
    uint64_t bytes;
    std::vector<iovec> iov; // { offset into the dma-buf, length }
};

static const size_t GUARD = 1 << 20;
static const size_t HOST_ALIGN = 4096;

static uint8_t *host_alloc(size_t len)
{
    void *p;
    if (posix_memalign(&p, HOST_ALIGN, len))
        kvsgl_die("posix_memalign");
    return (uint8_t *)p;
}

static void xpread(int fd, uint8_t *buf, size_t len, off_t off)
{
    for (size_t done = 0; done < len;) {
        ssize_t n = pread(fd, buf + done, len - done, off + done);
        if (n <= 0)
            kvsgl_die("pread");
        done += n;
    }
}

static void xpwrite(int fd, const uint8_t *buf, size_t len, off_t off)
{
    for (size_t done = 0; done < len;) {
        ssize_t n = pwrite(fd, buf + done, len - done, off + done);
        if (n <= 0)
            kvsgl_die("pwrite");
        done += n;
    }
}

// Run every op once, reissuing the spurious -EAGAIN the series documents.
// Returns 0, or the first failing op's negative errno.
static int run_ops(io_uring *ring, int fd, std::vector<op> &ops, bool is_write, bool vec)
{
    std::vector<size_t> todo(ops.size());
    for (size_t i = 0; i < ops.size(); i++)
        todo[i] = i;

    for (int pass = 0; !todo.empty() && pass < 8; pass++) {
        std::vector<size_t> retry;
        size_t next = 0, inflight = 0;
        while (next < todo.size() || inflight) {
            while (next < todo.size()) {
                io_uring_sqe *sqe = io_uring_get_sqe(ring);
                if (!sqe)
                    break;
                op &o = ops[todo[next]];
                if (vec) {
                    if (is_write)
                        io_uring_prep_writev_fixed(sqe, fd, o.iov.data(), o.iov.size(), o.disk_off, 0, 0);
                    else
                        io_uring_prep_readv_fixed(sqe, fd, o.iov.data(), o.iov.size(), o.disk_off, 0, 0);
                } else {
                    void *addr = o.iov[0].iov_base;
                    if (is_write)
                        io_uring_prep_write_fixed(sqe, fd, addr, o.bytes, o.disk_off, 0);
                    else
                        io_uring_prep_read_fixed(sqe, fd, addr, o.bytes, o.disk_off, 0);
                }
                io_uring_sqe_set_data64(sqe, todo[next]);
                next++;
                inflight++;
            }
            int ret = io_uring_submit_and_wait(ring, 1);
            if (ret < 0) {
                fprintf(stderr, "io_uring_submit_and_wait: %s\n", strerror(-ret));
                return ret;
            }
            io_uring_cqe *cqe;
            unsigned head, seen = 0;
            int err = 0;
            io_uring_for_each_cqe(ring, head, cqe) {
                size_t idx = io_uring_cqe_get_data64(cqe);
                seen++;
                if (cqe->res == -EAGAIN)
                    retry.push_back(idx);
                else if (cqe->res < 0 && !err)
                    err = cqe->res;
                else if (cqe->res >= 0 && (uint64_t)cqe->res != ops[idx].bytes && !err)
                    err = -EIO;
            }
            io_uring_cq_advance(ring, seen);
            inflight -= seen;
            if (err)
                return err;
        }
        todo.swap(retry);
    }
    return todo.empty() ? 0 : -EAGAIN;
}

static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char **argv)
{
    std::string dev = "/dev/nvme0n1", sock_path = KVSGL_SOCK_DEFAULT, dump_path = KVSGL_DUMP_DEFAULT;
    std::string mode = "sqe";
    uint32_t chunk_blocks = 16, max_segs = 64;
    uint64_t disk_off = 1ull << 30, seed = 1;

    static const option opts[] = {
        {"dev", required_argument, nullptr, 'D'},
        {"sock", required_argument, nullptr, 's'},
        {"dump", required_argument, nullptr, 'd'},
        {"mode", required_argument, nullptr, 'm'},
        {"chunk-blocks", required_argument, nullptr, 'c'},
        {"max-segs", required_argument, nullptr, 'g'},
        {"disk-off", required_argument, nullptr, 'o'},
        {"seed", required_argument, nullptr, 'S'},
        {},
    };
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
        case 'D': dev = optarg; break;
        case 's': sock_path = optarg; break;
        case 'd': dump_path = optarg; break;
        case 'm': mode = optarg; break;
        case 'c': chunk_blocks = strtoul(optarg, nullptr, 0); break;
        case 'g': max_segs = strtoul(optarg, nullptr, 0); break;
        case 'o': disk_off = strtoull(optarg, nullptr, 0); break;
        case 'S': seed = strtoull(optarg, nullptr, 0); break;
        default: return 2;
        }
    }
    const bool vec = mode == "vec";
    if (!vec && mode != "sqe") {
        fprintf(stderr, "--mode is sqe or vec\n");
        return 2;
    }
    if (disk_off % HOST_ALIGN || disk_off < GUARD) {
        fprintf(stderr, "--disk-off must be a multiple of %zu and at least %zu\n", HOST_ALIGN, GUARD);
        return 2;
    }

    int dmabuf_fd;
    kvsgl_geometry geo;
    int sock = kvsgl_accept_export(sock_path.c_str(), &dmabuf_fd, &geo);

    int fd = open(dev.c_str(), O_RDWR | O_DIRECT);
    if (fd < 0)
        kvsgl_die("open(storage target)");
    int lbs = 512;
    if (ioctl(fd, BLKSSZGET, &lbs) < 0)
        lbs = 512;

    std::vector<kvsgl_range> ranges = kvsgl_chunk_ranges(geo, chunk_blocks, seed);
    const uint64_t total = (uint64_t)ranges.size() * geo.block_bytes;
    printf("[io] target %s, chunk at byte %llu, LBA size %d\n", dev.c_str(), (unsigned long long)disk_off, lbs);
    if (total % lbs) {
        fprintf(stderr, "chunk size %llu is not a multiple of the LBA size %d\n", (unsigned long long)total, lbs);
        return 2;
    }

    // --- group ranges into I/O operations ------------------------------------
    std::vector<op> ops;
    if (vec) {
        op cur = {disk_off, 0, {}};
        for (size_t i = 0; i < ranges.size(); i++) {
            cur.iov.push_back({(void *)ranges[i].off, ranges[i].len});
            cur.bytes += ranges[i].len;
            // A request moves whole LBAs: close a group only there.
            if ((cur.iov.size() >= max_segs && cur.bytes % lbs == 0) || i + 1 == ranges.size()) {
                ops.push_back(cur);
                cur = {cur.disk_off + cur.bytes, 0, {}};
            }
        }
    } else {
        if (geo.block_bytes % lbs) {
            fprintf(stderr,
                    "--mode sqe needs every range to be whole LBAs (block %u bytes, LBA %d): "
                    "only one command with an SGL can scatter such a chunk; use --mode vec\n",
                    geo.block_bytes, lbs);
            return 3;
        }
        uint64_t off = disk_off;
        for (const kvsgl_range &r : ranges) {
            ops.push_back({off, r.len, {{(void *)r.off, r.len}}});
            off += r.len;
        }
    }
    printf("[io] mode %s: %zu io_uring operation(s) for %zu ranges\n", mode.c_str(), ops.size(), ranges.size());

    // --- io_uring with the dma-buf as fixed buffer 0 --------------------------
    io_uring ring;
    int ret = io_uring_queue_init(256, &ring, 0);
    if (ret < 0) {
        fprintf(stderr, "io_uring_queue_init: %s\n", strerror(-ret));
        return 1;
    }
    if ((ret = io_uring_register_buffers_sparse(&ring, 1)) < 0) {
        fprintf(stderr, "io_uring_register_buffers_sparse: %s\n", strerror(-ret));
        return 1;
    }
    kvsgl_regbuf_desc desc = {};
    desc.type = IO_REGBUF_TYPE_DMABUF;
    desc.dmabuf_fd = dmabuf_fd;
    desc.target_fd = fd;
    kvsgl_rsrc_update2 up = {};
    up.flags = KVSGL_RSRC_UPDATE_EXTENDED;
    up.data = (__u64)(uintptr_t)&desc;
    up.nr = 1;
    if (syscall(__NR_io_uring_register, ring.ring_fd, IORING_REGISTER_BUFFERS_UPDATE, &up, sizeof(up)) < 0) {
        perror("register the dma-buf as an io_uring fixed buffer (is the dma-buf I/O kernel running?)");
        return 1;
    }
    printf("[io] dma-buf registered as io_uring fixed buffer 0 against %s\n", dev.c_str());

    const uint64_t seed_vram = seed * 1000 + 1, seed_guard = seed * 1000 + 2;
    const uint64_t seed_disk = seed * 1000 + 3, seed_vram2 = seed * 1000 + 4;
    const size_t extent = (total + HOST_ALIGN - 1) / HOST_ALIGN * HOST_ALIGN;
    const size_t region_len = extent + 2 * GUARD;
    const uint64_t region_off = disk_off - GUARD;
    uint8_t *region = host_alloc(region_len);
    bool ok = true;

    // === STORE: VRAM -> NVMe ==================================================
    printf("[io] STORE (VRAM -> NVMe)\n");
    kvsgl_fill(region, seed_guard, region_off, region_len);
    xpwrite(fd, region, region_len, region_off);
    kvsgl_exporter_cmd(sock, KVSGL_OP_FILL, seed_vram);

    auto t0 = std::chrono::steady_clock::now();
    ret = run_ops(&ring, fd, ops, true, vec);
    double ms = ms_since(t0);
    if (ret) {
        printf("    FAIL: write: %s\n", strerror(-ret));
        ok = false;
    } else {
        printf("    %zu op(s), %llu bytes in %.2f ms\n", ops.size(), (unsigned long long)total, ms);
        xpread(fd, region, region_len, region_off);
        bool store_ok = kvsgl_check("the guard before the extent", region, GUARD, seed_guard, region_off);
        store_ok &= kvsgl_check("the guard after the extent", region + GUARD + total, region_len - GUARD - total,
                                seed_guard, disk_off + total);
        store_ok &= kvsgl_check_stored(region + GUARD, ranges, geo, seed_vram);
        printf("    %s: every KV block is at its place in the on-disk chunk, nothing outside it changed\n",
               store_ok ? "PASS" : "FAIL");
        ok &= store_ok;
    }

    // === LOAD: NVMe -> VRAM ===================================================
    printf("[io] LOAD (NVMe -> VRAM)\n");
    kvsgl_fill(region + GUARD, seed_disk, 0, total);
    xpwrite(fd, region, region_len, region_off);
    kvsgl_exporter_cmd(sock, KVSGL_OP_FILL, seed_vram2);

    t0 = std::chrono::steady_clock::now();
    ret = run_ops(&ring, fd, ops, false, vec);
    ms = ms_since(t0);
    if (ret) {
        printf("    FAIL: read: %s\n", strerror(-ret));
        ok = false;
    } else {
        printf("    %zu op(s), %llu bytes in %.2f ms\n", ops.size(), (unsigned long long)total, ms);
        ok &= kvsgl_check_loaded(sock, dump_path.c_str(), ranges, geo, seed_disk, seed_vram2);
    }

    kvsgl_exporter_cmd(sock, KVSGL_OP_QUIT, 0);
    io_uring_queue_exit(&ring);
    close(sock);
    printf("[io] %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
