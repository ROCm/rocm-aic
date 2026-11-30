// SPDX-License-Identifier: MIT
// kv_rdma: the LMCache stand-in, RDMA flavour.  Receives the KV cache's
// dma-buf fd over the fd channel, registers it with the RDMA NIC as a dma-buf
// memory region and moves one KV chunk between VRAM and a contiguous buffer
// on a peer queue pair, the NIC reading and writing VRAM itself.
//
// The scatter is the work request's SGE list: one RDMA WRITE gathers up to
// max_sge KV blocks out of VRAM into contiguous remote bytes, one RDMA READ
// scatters contiguous remote bytes into up to max_sge KV blocks.  The peer is
// a second queue pair on the same device, with host memory standing in for a
// remote store, so a guest with one NIC on a loopback backend is enough.
#include <chrono>
#include <getopt.h>
#include <string>

#include <infiniband/verbs.h>

#include "kvsgl.h"

static const size_t GUARD = 1 << 16;

[[noreturn]] static void die(const char *what)
{
    fprintf(stderr, "%s failed: %s\n", what, strerror(errno));
    exit(1);
}

static ibv_qp *make_qp(ibv_pd *pd, ibv_cq *cq, uint32_t max_sge)
{
    ibv_qp_init_attr init = {};
    init.send_cq = cq;
    init.recv_cq = cq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = 64;
    init.cap.max_recv_wr = 4;
    init.cap.max_send_sge = max_sge;
    init.cap.max_recv_sge = 1;
    ibv_qp *qp = ibv_create_qp(pd, &init);
    if (!qp)
        die("ibv_create_qp");

    ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
        die("ibv_modify_qp(INIT)");
    return qp;
}

static void connect_qp(ibv_qp *qp, uint32_t peer_qpn, const ibv_gid &gid, int gid_index)
{
    ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_1024;
    attr.dest_qp_num = peer_qpn;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.dgid = gid;
    attr.ah_attr.grh.sgid_index = gid_index;
    attr.ah_attr.grh.hop_limit = 1;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        die("ibv_modify_qp(RTR)");

    attr = {};
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(qp, &attr,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC))
        die("ibv_modify_qp(RTS)");
}

// One work request per group of up to max_sge ranges, one at a time.
// Returns the number of work requests, or -1 on a failed completion.
static int transfer(ibv_qp *qp, ibv_cq *cq, const std::vector<kvsgl_range> &ranges, const kvsgl_geometry &geo,
                    ibv_mr *kv_mr, uint64_t kv_iova, uint8_t *remote, uint32_t rkey, uint32_t max_sge,
                    bool to_remote)
{
    int nwr = 0;
    uint64_t chunk_off = 0;
    for (size_t i = 0; i < ranges.size();) {
        std::vector<ibv_sge> sge;
        uint64_t bytes = 0;
        for (; i < ranges.size() && sge.size() < max_sge; i++) {
            sge.push_back({kv_iova + (ranges[i].off - geo.dmabuf_offset), ranges[i].len, kv_mr->lkey});
            bytes += ranges[i].len;
        }
        ibv_send_wr wr = {}, *bad = nullptr;
        wr.wr_id = nwr;
        wr.sg_list = sge.data();
        wr.num_sge = sge.size();
        wr.opcode = to_remote ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.wr.rdma.remote_addr = (uintptr_t)(remote + chunk_off);
        wr.wr.rdma.rkey = rkey;
        if (ibv_post_send(qp, &wr, &bad))
            die("ibv_post_send");

        ibv_wc wc;
        int n;
        while ((n = ibv_poll_cq(cq, 1, &wc)) == 0)
            ;
        if (n < 0 || wc.status != IBV_WC_SUCCESS) {
            printf("    work request %d failed: %s\n", nwr, n < 0 ? "poll error" : ibv_wc_status_str(wc.status));
            return -1;
        }
        chunk_off += bytes;
        nwr++;
    }
    return nwr;
}

static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char **argv)
{
    std::string ibdev, sock_path = KVSGL_SOCK_DEFAULT, dump_path = KVSGL_DUMP_DEFAULT;
    uint32_t chunk_blocks = 16, max_sge = 0;
    uint64_t seed = 1;
    int gid_index = 1;

    static const option opts[] = {
        {"ibdev", required_argument, nullptr, 'i'},
        {"gid-index", required_argument, nullptr, 'G'},
        {"sock", required_argument, nullptr, 's'},
        {"dump", required_argument, nullptr, 'd'},
        {"chunk-blocks", required_argument, nullptr, 'c'},
        {"max-sge", required_argument, nullptr, 'g'},
        {"seed", required_argument, nullptr, 'S'},
        {},
    };
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
        case 'i': ibdev = optarg; break;
        case 'G': gid_index = atoi(optarg); break;
        case 's': sock_path = optarg; break;
        case 'd': dump_path = optarg; break;
        case 'c': chunk_blocks = strtoul(optarg, nullptr, 0); break;
        case 'g': max_sge = strtoul(optarg, nullptr, 0); break;
        case 'S': seed = strtoull(optarg, nullptr, 0); break;
        default: return 2;
        }
    }

    int dmabuf_fd;
    kvsgl_geometry geo;
    int sock = kvsgl_accept_export(sock_path.c_str(), &dmabuf_fd, &geo);
    const uint64_t kv_bytes = kvsgl_kv_bytes(geo);

    // --- the NIC --------------------------------------------------------------
    int ndev = 0;
    ibv_device **devs = ibv_get_device_list(&ndev);
    ibv_device *dev = nullptr;
    for (int i = 0; devs && i < ndev; i++)
        if (ibdev.empty() || ibdev == ibv_get_device_name(devs[i])) {
            dev = devs[i];
            break;
        }
    if (!dev) {
        fprintf(stderr, "no RDMA device%s%s\n", ibdev.empty() ? "" : " named ", ibdev.c_str());
        return 1;
    }
    ibv_context *ctx = ibv_open_device(dev);
    if (!ctx)
        die("ibv_open_device");
    ibv_device_attr dattr;
    if (ibv_query_device(ctx, &dattr))
        die("ibv_query_device");
    if (!max_sge || max_sge > (uint32_t)dattr.max_sge)
        max_sge = dattr.max_sge;
    ibv_gid gid;
    if (ibv_query_gid(ctx, 1, gid_index, &gid))
        die("ibv_query_gid");
    ibv_pd *pd = ibv_alloc_pd(ctx);
    ibv_cq *cq = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
    if (!pd || !cq)
        die("ibv_alloc_pd/ibv_create_cq");

    // The KV cache: VRAM, registered straight from the fd the exporter sent.
    const uint64_t kv_iova = 1ull << 40;
    ibv_mr *kv_mr = ibv_reg_dmabuf_mr(pd, geo.dmabuf_offset, kv_bytes, kv_iova, dmabuf_fd,
                                      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
    if (!kv_mr)
        die("ibv_reg_dmabuf_mr");
    printf("[io] dma-buf registered with %s as a memory region (lkey 0x%x), max_sge %u\n",
           ibv_get_device_name(dev), kv_mr->lkey, max_sge);

    std::vector<kvsgl_range> ranges = kvsgl_chunk_ranges(geo, chunk_blocks, seed);
    const uint64_t total = (uint64_t)ranges.size() * geo.block_bytes;

    // The remote store: host memory behind the peer queue pair.
    std::vector<uint8_t> store(total + 2 * GUARD);
    ibv_mr *store_mr = ibv_reg_mr(pd, store.data(), store.size(),
                                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
    if (!store_mr)
        die("ibv_reg_mr(store)");

    ibv_qp *qp = make_qp(pd, cq, max_sge), *peer = make_qp(pd, cq, 1);
    connect_qp(qp, peer->qp_num, gid, gid_index);
    connect_qp(peer, qp->qp_num, gid, gid_index);

    const uint64_t seed_vram = seed * 1000 + 1, seed_guard = seed * 1000 + 2;
    const uint64_t seed_chunk = seed * 1000 + 3, seed_vram2 = seed * 1000 + 4;
    uint8_t *chunk = store.data() + GUARD;
    bool ok = true;

    // === STORE: VRAM -> remote =================================================
    printf("[io] STORE (VRAM -> RDMA WRITE -> remote buffer)\n");
    kvsgl_fill(store.data(), seed_guard, 0, store.size());
    kvsgl_exporter_cmd(sock, KVSGL_OP_FILL, seed_vram);
    auto t0 = std::chrono::steady_clock::now();
    int nwr = transfer(qp, cq, ranges, geo, kv_mr, kv_iova, chunk, store_mr->rkey, max_sge, true);
    if (nwr < 0) {
        ok = false;
    } else {
        printf("    %d work request(s) of up to %u SGEs, %llu bytes in %.2f ms\n", nwr, max_sge,
               (unsigned long long)total, ms_since(t0));
        bool store_ok = kvsgl_check("the guard before the chunk", store.data(), GUARD, seed_guard, 0);
        store_ok &= kvsgl_check("the guard after the chunk", chunk + total, GUARD, seed_guard, GUARD + total);
        store_ok &= kvsgl_check_stored(chunk, ranges, geo, seed_vram);
        printf("    %s: every KV block is at its place in the remote chunk, nothing outside it changed\n",
               store_ok ? "PASS" : "FAIL");
        ok &= store_ok;
    }

    // === LOAD: remote -> VRAM ==================================================
    printf("[io] LOAD (remote buffer -> RDMA READ -> VRAM)\n");
    kvsgl_fill(chunk, seed_chunk, 0, total);
    kvsgl_exporter_cmd(sock, KVSGL_OP_FILL, seed_vram2);
    t0 = std::chrono::steady_clock::now();
    nwr = transfer(qp, cq, ranges, geo, kv_mr, kv_iova, chunk, store_mr->rkey, max_sge, false);
    if (nwr < 0) {
        ok = false;
    } else {
        printf("    %d work request(s) of up to %u SGEs, %llu bytes in %.2f ms\n", nwr, max_sge,
               (unsigned long long)total, ms_since(t0));
        ok &= kvsgl_check_loaded(sock, dump_path.c_str(), ranges, geo, seed_chunk, seed_vram2);
    }

    kvsgl_exporter_cmd(sock, KVSGL_OP_QUIT, 0);
    close(sock);
    printf("[io] %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
