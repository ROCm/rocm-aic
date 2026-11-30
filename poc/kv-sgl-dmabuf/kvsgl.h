// SPDX-License-Identifier: MIT
// Shared between kv_exporter (the vLLM stand-in) and kv_io (the LMCache
// stand-in): the fd-channel framing, the KV geometry and the test patterns.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>

#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#define KVSGL_SOCK_DEFAULT "/dev/shm/kvsgl_fd.sock"
#define KVSGL_DUMP_DEFAULT "/dev/shm/kvsgl_dump.bin"

// Same framing as LMCache's fd channel (lmcache/v1/platform/fd_channel.py):
// one SOCK_SEQPACKET message of a 16-byte export id carrying one fd in
// SCM_RIGHTS, acknowledged with a single 0x01 byte.
static const size_t KVSGL_EXPORT_ID_BYTES = 16;
static const uint8_t KVSGL_ACK = 0x01;

// A paged KV cache as vLLM lays it out: per layer, num_blocks blocks of
// block_bytes each, layers back to back in one allocation.
struct kvsgl_geometry {
    uint64_t dmabuf_offset; // where the KV cache starts inside the dma-buf
    uint64_t dmabuf_size;   // size of the dma-buf from that offset
    uint32_t layers;
    uint32_t num_blocks;
    uint32_t block_bytes;
    uint32_t pad;
};

static inline uint64_t kvsgl_kv_bytes(const kvsgl_geometry &g)
{
    return (uint64_t)g.layers * g.num_blocks * g.block_bytes;
}

enum kvsgl_op : uint32_t {
    KVSGL_OP_FILL = 1, // fill the KV cache with kvsgl_pat(seed, offset)
    KVSGL_OP_DUMP = 2, // copy the KV cache out of VRAM into the dump file
    KVSGL_OP_QUIT = 3,
};

struct kvsgl_cmd {
    uint32_t op;
    uint32_t pad;
    uint64_t seed;
};

static inline uint64_t kvsgl_mix(uint64_t x)
{
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// The byte a pattern has at absolute offset `off`: any byte range can be
// generated or checked without the bytes around it.
static inline uint8_t kvsgl_pat(uint64_t seed, uint64_t off)
{
    return (uint8_t)(kvsgl_mix(seed ^ (off >> 3)) >> ((off & 7) * 8));
}

static inline void kvsgl_fill(uint8_t *dst, uint64_t seed, uint64_t off, size_t len)
{
    for (size_t i = 0; i < len; i++)
        dst[i] = kvsgl_pat(seed, off + i);
}

[[noreturn]] static inline void kvsgl_die(const char *what)
{
    perror(what);
    exit(1);
}

static inline void kvsgl_send_fd(int sock, const uint8_t *id, int fd)
{
    char ctrl[CMSG_SPACE(sizeof(int))] = {};
    struct iovec iov = {(void *)id, KVSGL_EXPORT_ID_BYTES};
    struct msghdr msg = {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl;
    msg.msg_controllen = sizeof(ctrl);
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(int));
    if (sendmsg(sock, &msg, 0) < 0)
        kvsgl_die("sendmsg(SCM_RIGHTS)");
}

static inline int kvsgl_recv_fd(int sock, uint8_t *id)
{
    char ctrl[CMSG_SPACE(sizeof(int))] = {};
    struct iovec iov = {id, KVSGL_EXPORT_ID_BYTES};
    struct msghdr msg = {};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl;
    msg.msg_controllen = sizeof(ctrl);
    ssize_t n = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    if (n != (ssize_t)KVSGL_EXPORT_ID_BYTES)
        kvsgl_die("recvmsg(export id)");
    for (struct cmsghdr *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
            int fd;
            memcpy(&fd, CMSG_DATA(c), sizeof(int));
            return fd;
        }
    }
    fprintf(stderr, "no fd in the fd-channel message\n");
    exit(1);
}

static inline void kvsgl_xsend(int sock, const void *buf, size_t len)
{
    if (send(sock, buf, len, 0) != (ssize_t)len)
        kvsgl_die("send");
}

static inline void kvsgl_xrecv(int sock, void *buf, size_t len)
{
    if (recv(sock, buf, len, 0) != (ssize_t)len)
        kvsgl_die("recv");
}

// ---- the I/O side: taking the export, picking a chunk, checking the result --

// One KV block of one layer: a byte range inside the dma-buf.
struct kvsgl_range {
    uint64_t off;
    uint32_t len;
};

// Listen on the fd channel, take one exporter's dma-buf fd and its geometry.
// Returns the connected socket, which then carries the commands.
static inline int kvsgl_accept_export(const char *sock_path, int *dmabuf_fd, kvsgl_geometry *geo)
{
    unlink(sock_path);
    int lsock = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
    if (bind(lsock, (sockaddr *)&addr, sizeof(addr)) < 0 || listen(lsock, 1) < 0)
        kvsgl_die("bind/listen(fd channel)");
    chmod(sock_path, 0666);
    printf("[io] fd channel listening on %s\n", sock_path);
    fflush(stdout);
    int sock = accept(lsock, nullptr, nullptr);
    if (sock < 0)
        kvsgl_die("accept");
    close(lsock);
    unlink(sock_path);

    uint8_t export_id[KVSGL_EXPORT_ID_BYTES];
    *dmabuf_fd = kvsgl_recv_fd(sock, export_id);
    kvsgl_xsend(sock, &KVSGL_ACK, 1);
    kvsgl_xrecv(sock, geo, sizeof(*geo));
    printf("[io] received dma-buf fd %d over SCM_RIGHTS: KV cache %llu bytes, "
           "%u layers x %u blocks x %u bytes, at dma-buf offset %llu\n",
           *dmabuf_fd, (unsigned long long)kvsgl_kv_bytes(*geo), geo->layers, geo->num_blocks, geo->block_bytes,
           (unsigned long long)geo->dmabuf_offset);
    return sock;
}

static inline void kvsgl_exporter_cmd(int sock, uint32_t opcode, uint64_t seed)
{
    kvsgl_cmd cmd = {opcode, 0, seed};
    uint32_t status = 1;
    kvsgl_xsend(sock, &cmd, sizeof(cmd));
    kvsgl_xrecv(sock, &status, sizeof(status));
    if (status) {
        fprintf(stderr, "exporter refused op %u\n", opcode);
        exit(1);
    }
}

// A chunk: chunk_blocks blocks picked at random, the same ones in every layer,
// in the order a request's tokens would visit them.
static inline std::vector<kvsgl_range> kvsgl_chunk_ranges(const kvsgl_geometry &geo, uint32_t chunk_blocks,
                                                          uint64_t seed)
{
    if (chunk_blocks > geo.num_blocks) {
        fprintf(stderr, "--chunk-blocks exceeds the cache's %u blocks\n", geo.num_blocks);
        exit(2);
    }
    std::vector<uint32_t> ids(geo.num_blocks);
    for (uint32_t i = 0; i < geo.num_blocks; i++)
        ids[i] = i;
    std::mt19937_64 rng(seed);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(chunk_blocks);

    std::vector<kvsgl_range> ranges;
    for (uint32_t l = 0; l < geo.layers; l++)
        for (uint32_t b : ids)
            ranges.push_back({geo.dmabuf_offset + ((uint64_t)l * geo.num_blocks + b) * geo.block_bytes,
                              geo.block_bytes});
    printf("[io] chunk: %u blocks x %u layers = %zu ranges of %u bytes, %llu bytes; block ids:", chunk_blocks,
           geo.layers, ranges.size(), geo.block_bytes, (unsigned long long)ranges.size() * geo.block_bytes);
    for (uint32_t b : ids)
        printf(" %u", b);
    printf("\n");
    return ranges;
}

static inline bool kvsgl_check(const char *what, const uint8_t *got, size_t len, uint64_t seed, uint64_t pat_off)
{
    for (size_t i = 0; i < len; i++) {
        if (got[i] != kvsgl_pat(seed, pat_off + i)) {
            printf("    MISMATCH in %s at +%zu: got 0x%02x want 0x%02x\n", what, i, got[i],
                   kvsgl_pat(seed, pat_off + i));
            return false;
        }
    }
    return true;
}

// After a store: byte j of the stored chunk must be the VRAM byte of the
// range it came from; the exporter's pattern is keyed by KV cache offset.
static inline bool kvsgl_check_stored(const uint8_t *chunk, const std::vector<kvsgl_range> &ranges,
                                      const kvsgl_geometry &geo, uint64_t seed_vram)
{
    uint64_t j = 0;
    for (const kvsgl_range &r : ranges) {
        if (!kvsgl_check("the stored chunk", chunk + j, r.len, seed_vram, r.off - geo.dmabuf_offset)) {
            printf("    (range at dma-buf offset %llu, chunk offset %llu)\n", (unsigned long long)r.off,
                   (unsigned long long)j);
            return false;
        }
        j += r.len;
    }
    return true;
}

// After a load: have the exporter copy the whole KV cache out of VRAM.  The
// chunk's ranges must hold the chunk bytes in order, and every other byte
// must still be what the exporter put there.
static inline bool kvsgl_check_loaded(int sock, const char *dump_path, const std::vector<kvsgl_range> &ranges,
                                      const kvsgl_geometry &geo, uint64_t seed_chunk, uint64_t seed_vram)
{
    const uint64_t kv_bytes = kvsgl_kv_bytes(geo);
    kvsgl_exporter_cmd(sock, KVSGL_OP_DUMP, 0);
    std::vector<uint8_t> vram(kv_bytes);
    int dfd = open(dump_path, O_RDONLY);
    if (dfd < 0)
        kvsgl_die("open(dump)");
    for (uint64_t done = 0; done < kv_bytes;) {
        ssize_t n = pread(dfd, vram.data() + done, kv_bytes - done, done);
        if (n <= 0)
            kvsgl_die("pread(dump)");
        done += n;
    }
    close(dfd);

    std::vector<int64_t> src(kv_bytes, -1); // chunk offset feeding each VRAM byte
    uint64_t j = 0;
    for (const kvsgl_range &r : ranges) {
        for (uint32_t i = 0; i < r.len; i++)
            src[r.off - geo.dmabuf_offset + i] = j + i;
        j += r.len;
    }
    bool ok = true;
    uint64_t loaded = 0;
    for (uint64_t i = 0; i < kv_bytes && ok; i++) {
        uint8_t want = src[i] >= 0 ? kvsgl_pat(seed_chunk, src[i]) : kvsgl_pat(seed_vram, i);
        loaded += src[i] >= 0;
        if (vram[i] != want) {
            printf("    MISMATCH in VRAM at KV offset %llu (%s): got 0x%02x want 0x%02x\n", (unsigned long long)i,
                   src[i] >= 0 ? "inside the chunk" : "outside the chunk", vram[i], want);
            ok = false;
        }
    }
    printf("    %s: %llu chunk bytes landed in their KV blocks, the other %llu bytes of VRAM are untouched\n",
           ok ? "PASS" : "FAIL", (unsigned long long)loaded, (unsigned long long)(kv_bytes - loaded));
    return ok;
}
