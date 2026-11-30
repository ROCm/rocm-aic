// SPDX-License-Identifier: MIT
// libkvsgl_ring: the few io_uring calls the LMCache backend needs, behind a C
// ABI that ctypes can call.  One ring per storage target; dma-bufs are
// registered into its fixed-buffer slots and read or written by byte ranges.
//
// Every transfer is synchronous: it returns once the device has completed it.
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <liburing.h>

// UAPI of the io_uring dma-buf series (not yet in the installed headers).
enum { KVSGL_REGBUF_TYPE_EMPTY = 0, KVSGL_REGBUF_TYPE_DMABUF = 2 };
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

struct kvsgl_ring {
    struct io_uring ring;
    int target_fd;
    unsigned nr_slots;
};

// Returns NULL with errno set.
struct kvsgl_ring *kvsgl_ring_open(int target_fd, unsigned nr_slots)
{
    struct kvsgl_ring *r = calloc(1, sizeof(*r));
    int ret;

    if (!r)
        return NULL;
    r->target_fd = target_fd;
    r->nr_slots = nr_slots;
    ret = io_uring_queue_init(8, &r->ring, 0);
    if (!ret)
        ret = io_uring_register_buffers_sparse(&r->ring, nr_slots);
    if (ret) {
        free(r);
        errno = -ret;
        return NULL;
    }
    return r;
}

void kvsgl_ring_close(struct kvsgl_ring *r)
{
    if (!r)
        return;
    io_uring_queue_exit(&r->ring);
    free(r);
}

static int update_slot(struct kvsgl_ring *r, unsigned slot, struct kvsgl_regbuf_desc *desc)
{
    struct kvsgl_rsrc_update2 up = {
        .offset = slot,
        .flags = KVSGL_RSRC_UPDATE_EXTENDED,
        .data = (__u64)(uintptr_t)desc,
        .nr = 1,
    };

    if (slot >= r->nr_slots)
        return -EINVAL;
    if (syscall(__NR_io_uring_register, r->ring.ring_fd, IORING_REGISTER_BUFFERS_UPDATE, &up, sizeof(up)) < 0)
        return -errno;
    return 0;
}

// Register a dma-buf in a slot, against this ring's storage target.
// Returns 0 or a negative errno; -EOPNOTSUPP without the dma-buf I/O kernel.
int kvsgl_ring_register(struct kvsgl_ring *r, unsigned slot, int dmabuf_fd)
{
    struct kvsgl_regbuf_desc desc = {
        .type = KVSGL_REGBUF_TYPE_DMABUF,
        .dmabuf_fd = dmabuf_fd,
        .target_fd = r->target_fd,
    };

    return update_slot(r, slot, &desc);
}

int kvsgl_ring_unregister(struct kvsgl_ring *r, unsigned slot)
{
    struct kvsgl_regbuf_desc desc = {.type = KVSGL_REGBUF_TYPE_EMPTY};

    return update_slot(r, slot, &desc);
}

// Move the concatenation of nr byte ranges of the dma-buf in `slot` to
// (is_write) or from the target at file_off.  Each range is
// { iov_base = offset into the dma-buf, iov_len }.  One range goes out as
// READ_FIXED/WRITE_FIXED, more as READV_FIXED/WRITEV_FIXED, which needs the
// vectored dma-buf kernel patch.  Returns bytes moved or a negative errno.
long long kvsgl_ring_rwv(struct kvsgl_ring *r, unsigned slot, int is_write, const struct iovec *ranges,
                         unsigned nr, long long file_off)
{
    if (!nr)
        return 0;

    // The series documents a spurious -EAGAIN: reissue it.
    for (int attempt = 0; attempt < 8; attempt++) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&r->ring);
        struct io_uring_cqe *cqe;
        long long res;
        int ret;

        if (!sqe)
            return -EBUSY;
        if (nr == 1) {
            if (is_write)
                io_uring_prep_write_fixed(sqe, r->target_fd, ranges[0].iov_base, ranges[0].iov_len, file_off,
                                          slot);
            else
                io_uring_prep_read_fixed(sqe, r->target_fd, ranges[0].iov_base, ranges[0].iov_len, file_off,
                                         slot);
        } else if (is_write) {
            io_uring_prep_writev_fixed(sqe, r->target_fd, ranges, nr, file_off, 0, slot);
        } else {
            io_uring_prep_readv_fixed(sqe, r->target_fd, ranges, nr, file_off, 0, slot);
        }

        ret = io_uring_submit_and_wait(&r->ring, 1);
        if (ret < 0)
            return ret;
        ret = io_uring_wait_cqe(&r->ring, &cqe);
        if (ret < 0)
            return ret;
        res = cqe->res;
        io_uring_cqe_seen(&r->ring, cqe);
        if (res != -EAGAIN)
            return res;
    }
    return -EAGAIN;
}
