// SPDX-License-Identifier: MIT
// kv_exporter: the vLLM stand-in.  Allocates a paged "KV cache" in GPU VRAM,
// exports it as a dma-buf and hands the fd to the I/O process over a Unix
// socket, exactly as LMCache's fd channel does.  It never touches storage:
// afterwards it only fills VRAM with a pattern or copies VRAM out on request,
// so the I/O process's transfers can be checked from the owner's side.
//
// Two ways to get the fd:
//   default  hipMalloc, then hsa_amd_portable_export_dmabuf.
//   --vmm    the HIP virtual memory API, as vLLM's extensible KV cache and
//            LMCache's VmmRocmIPCWrapper use it: hipMemCreate asking for a
//            POSIX fd, mapped into a reserved range, exported with
//            hipMemExportToShareableHandle.
#include <fcntl.h>
#include <getopt.h>
#include <string>

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include "kvsgl.h"

static void hip_check(hipError_t err, const char *what)
{
    if (err != hipSuccess) {
        fprintf(stderr, "%s: %s\n", what, hipGetErrorString(err));
        exit(1);
    }
}

// Allocate through the HIP VMM API and export the allocation's shareable fd.
static int vmm_alloc_export(size_t bytes, void **va_out, size_t *size_out)
{
    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleTypes = hipMemHandleTypePosixFileDescriptor;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;

    size_t gran = 0;
    hip_check(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum),
              "hipMemGetAllocationGranularity");
    const size_t size = (bytes + gran - 1) / gran * gran;

    hipMemGenericAllocationHandle_t handle;
    hip_check(hipMemCreate(&handle, size, &prop, 0), "hipMemCreate");
    void *va = nullptr;
    hip_check(hipMemAddressReserve(&va, size, 0, nullptr, 0), "hipMemAddressReserve");
    hip_check(hipMemMap(va, size, 0, handle, 0), "hipMemMap");
    hipMemAccessDesc access = {};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    hip_check(hipMemSetAccess(va, size, &access, 1), "hipMemSetAccess");

    int fd = -1;
    hip_check(hipMemExportToShareableHandle(&fd, handle, hipMemHandleTypePosixFileDescriptor, 0),
              "hipMemExportToShareableHandle");
    *va_out = va;
    *size_out = size;
    return fd;
}

int main(int argc, char **argv)
{
    std::string sock_path = KVSGL_SOCK_DEFAULT, dump_path = KVSGL_DUMP_DEFAULT;
    kvsgl_geometry geo = {};
    geo.layers = 4;
    geo.num_blocks = 256;
    geo.block_bytes = 5120;
    bool vmm = false;

    static const option opts[] = {
        {"sock", required_argument, nullptr, 's'},
        {"dump", required_argument, nullptr, 'd'},
        {"layers", required_argument, nullptr, 'l'},
        {"num-blocks", required_argument, nullptr, 'n'},
        {"block-bytes", required_argument, nullptr, 'b'},
        {"vmm", no_argument, nullptr, 'v'},
        {},
    };
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
        case 's': sock_path = optarg; break;
        case 'd': dump_path = optarg; break;
        case 'l': geo.layers = strtoul(optarg, nullptr, 0); break;
        case 'n': geo.num_blocks = strtoul(optarg, nullptr, 0); break;
        case 'b': geo.block_bytes = strtoul(optarg, nullptr, 0); break;
        case 'v': vmm = true; break;
        default: return 2;
        }
    }

    const size_t kv_bytes = kvsgl_kv_bytes(geo);
    void *kv = nullptr;
    int dmabuf_fd = -1;
    uint64_t dmabuf_offset = 0;
    size_t alloc_bytes = kv_bytes;
    hip_check(hipInit(0), "hipInit");
    if (vmm) {
        dmabuf_fd = vmm_alloc_export(kv_bytes, &kv, &alloc_bytes);
    } else {
        hip_check(hipMalloc(&kv, kv_bytes), "hipMalloc");
        hsa_init();
        hsa_status_t st = hsa_amd_portable_export_dmabuf(kv, kv_bytes, &dmabuf_fd, &dmabuf_offset);
        if (st != HSA_STATUS_SUCCESS) {
            fprintf(stderr, "hsa_amd_portable_export_dmabuf failed: 0x%x\n", st);
            return 1;
        }
    }
    geo.dmabuf_offset = dmabuf_offset;
    geo.dmabuf_size = alloc_bytes;
    printf("[exporter] KV cache %zu bytes in VRAM at %p (%s): %u layers x %u blocks x %u bytes; "
           "fd %d offset %llu\n",
           kv_bytes, kv, vmm ? "HIP VMM, hipMemExportToShareableHandle" : "hipMalloc, hsa_amd_portable_export_dmabuf",
           geo.layers, geo.num_blocks, geo.block_bytes, dmabuf_fd, (unsigned long long)dmabuf_offset);

    int sock = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path.c_str());
    if (connect(sock, (sockaddr *)&addr, sizeof(addr)) < 0)
        kvsgl_die("connect(fd channel)");

    uint8_t export_id[KVSGL_EXPORT_ID_BYTES];
    kvsgl_fill(export_id, getpid(), 0, sizeof(export_id));
    kvsgl_send_fd(sock, export_id, dmabuf_fd);
    uint8_t ack = 0;
    kvsgl_xrecv(sock, &ack, 1);
    if (ack != KVSGL_ACK) {
        fprintf(stderr, "fd channel did not acknowledge the fd\n");
        return 1;
    }
    // The receiver holds its own duplicate; the exporter's copy is not needed.
    close(dmabuf_fd);
    kvsgl_xsend(sock, &geo, sizeof(geo));

    std::vector<uint8_t> host(kv_bytes);
    for (;;) {
        kvsgl_cmd cmd;
        ssize_t n = recv(sock, &cmd, sizeof(cmd), 0);
        if (n == 0)
            break;
        if (n != (ssize_t)sizeof(cmd))
            kvsgl_die("recv(cmd)");
        uint32_t status = 0;
        if (cmd.op == KVSGL_OP_FILL) {
            kvsgl_fill(host.data(), cmd.seed, 0, kv_bytes);
            hip_check(hipMemcpy(kv, host.data(), kv_bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
            hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
        } else if (cmd.op == KVSGL_OP_DUMP) {
            hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
            hip_check(hipMemcpy(host.data(), kv, kv_bytes, hipMemcpyDeviceToHost), "hipMemcpy D2H");
            int fd = open(dump_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (fd < 0 || write(fd, host.data(), kv_bytes) != (ssize_t)kv_bytes)
                kvsgl_die("write(dump)");
            close(fd);
        } else if (cmd.op == KVSGL_OP_QUIT) {
            kvsgl_xsend(sock, &status, sizeof(status));
            break;
        } else {
            status = 1;
        }
        kvsgl_xsend(sock, &status, sizeof(status));
    }
    close(sock);
    if (!vmm)
        hip_check(hipFree(kv), "hipFree");
    printf("[exporter] done\n");
    return 0;
}
