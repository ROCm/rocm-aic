# PoC: NVMe SGLs that DMA KV blocks straight into VRAM

A proof of concept for loading and storing KV cache without a staging copy:
vLLM exports its KV cache as a dma-buf, hands the fd to LMCache over a Unix
socket, and LMCache issues NVMe commands whose scatter-gather lists point at
the individual KV blocks inside that dma-buf. The SSD then reads and writes
VRAM itself. One command covers many blocks that are neither adjacent nor page
aligned, which is what an NVMe SGL can describe and a PRP list cannot.

Everything here runs in a QEMU guest built with `qemu-tool`: the micro-tests
with an emulated GPU, and the full stack with a real GPU passed through to
the guest. The NVMe device is QEMU's emulated one throughout. Nothing in the
product images changes.

## Result

It works, end to end, with one kernel patch and one QEMU fix that this
directory carries: as a micro-test on emulated hardware, and under a running
vLLM and LMCache with the KV cache in the VRAM of a real GPU.

| Question | Answer |
| --- | --- |
| Can a second process drive NVMe DMA into VRAM from an fd it was handed over IPC? | Yes. The exporter never touches storage; the I/O process never maps the memory. |
| Does that hold for the fd vLLM and LMCache actually pass? | Yes. An fd from the HIP virtual memory API (`hipMemExportToShareableHandle`), which is what LMCache's fd channel carries, registers and transfers the same as one from `hsa_amd_portable_export_dmabuf`. |
| Does the data land where it should? | Yes, both directions. The disk extent is read back through host buffers and VRAM is read back by the exporter; every byte inside and around the chunk is checked. |
| One NVMe command, many KV blocks? | Yes, with the kernel patch in `kernel/`: `READV_FIXED`/`WRITEV_FIXED` on a dma-buf registered buffer become one command with an SGL data descriptor per block. |
| Does QEMU's emulated NVMe support SGLs? | Yes: data block, segment and last-segment descriptors, byte granular (`SGLS=0x80001`). No bit bucket. A multi-descriptor SGL into VRAM needed the fix in `qemu/`. |
| Does SPDK's vfio-user NVMe? | Yes, unmodified: up to 28 descriptors a command went straight into VRAM (`SGLS=0x2`, dword aligned). No bit bucket either. |
| Is it in LMCache? | As a patch, `patches/lmcache/18-lmcache-iouring-dmabuf-nvme-direct.patch`: a GDS backend on this path and a transfer path that moves chunks straight between the slab and vLLM's KV blocks. |
| Does it work under vLLM and LMCache? | Yes, on a passed-through Radeon RX 9070 XT (gfx1201) with the wheels this repository builds: chunks stored and retrieved by NVMe commands on vLLM's KV blocks, none through staging, and completions bit-identical to a DRAM L1. vLLM needs no new patch. See [The full stack](#the-full-stack). |
| NVMe-oF? | Not with this kernel path, which only teaches `nvme-pci`. See [NVMe-oF](#nvme-of). RDMA itself does the same job with SGE lists, shown here by `kv_rdma`. |

The full matrix, from `run-all.sh` in the guest:

```text
kernel 7.2.6-kvsglvec+, vectored dma-buf I/O: yes
     case                                                 result   commands
PASS qemu: block per SQE, PRP                             ok       PRP: 128 command(s)
PASS qemu: block per SQE, SGL forced                      ok       SGL: 128 command(s) with 1 data descriptor(s)
PASS qemu: block per SQE, 5000-byte blocks                refused
PASS qemu: vectored, 64 x 5120 bytes                      ok       SGL: 2 command(s) with 64 data descriptor(s)
PASS qemu: vectored, 64 x 5000 bytes                      ok       SGL: 2 command(s) with 64 data descriptor(s)
PASS qemu: vectored, 128 x 100 bytes                      ok       SGL: 2 command(s) with 128 data descriptor(s)
PASS qemu: vectored, 400 x 512 bytes, one SQE             ok       SGL: 2 command(s) with 13 data descriptor(s); SGL: 6 command(s) with 129 data descriptor(s)
PASS qemu: vectored, 28 layers x 16 x 32 KiB, one SQE     ok       SGL: 56 command(s) with 16 data descriptor(s)
PASS qemu: vectored, 64 x 5000 bytes, HIP VMM export      ok       SGL: 2 command(s) with 64 data descriptor(s)
PASS qemu: vectored, 5002-byte blocks (not dword)         refused
PASS qemu: 28 layers x 16 x 32 KiB, block per SQE         ok       SGL: 896 command(s) with 1 data descriptor(s)
PASS spdk: block per SQE, 8192-byte blocks                ok       PRP: 128 command(s)
PASS spdk: block per SQE, 5120-byte blocks                refused
PASS spdk: vectored, 64 x 5120 bytes                      ok       SGL: 2 command(s) with 13 data descriptor(s); SGL: 2 command(s) with 26 data descriptor(s); SGL: 2 command(s) with 27 data descriptor(s)
PASS spdk: vectored, 512 x 5000 bytes, one SQE            ok       SGL: 2 command(s) with 14 data descriptor(s); SGL: 30 command(s) with 27 data descriptor(s); SGL: 8 command(s) with 28 data descriptor(s)
PASS rdma: 64 x 5120 bytes, 8 SGEs a work request         ok       8 work request(s) of up to 8 SGEs
PASS rdma: 64 x 5000 bytes, 8 SGEs a work request         ok       8 work request(s) of up to 8 SGEs
PASS rdma: 64 x 5120 bytes, 1 SGE a work request          ok       64 work request(s) of up to 1 SGEs
PASS rdma: 64 x 5000 bytes, HIP VMM export                ok       8 work request(s) of up to 8 SGEs
19 of 19 cases as expected; logs in /tmp/kvsgl-logs
```

Command counts are for a store plus a load. Reading the rows:

- **A chunk is many small ranges.** One chunk of 16 KV blocks in a 28-layer
  model with 32 KiB a block is 448 ranges and 14 MiB. A block per request is
  448 NVMe commands each way. Vectored, it is one `io_uring` request, which
  the block layer cuts at the controller's 512 KiB transfer limit into 28
  commands of 16 descriptors.
- **Only an SGL fits blocks that are not whole LBAs.** A 5000-byte block
  cannot be read with a command of its own, on any LBA size. As one of many
  descriptors in a command whose total is whole LBAs, it can.
- **The descriptor count follows the device.** A request is split so that no
  command has more ranges than the queue's `max_segments`: 129 for QEMU's
  controller, 33 for SPDK's.
- **The export call does not matter.** The `HIP VMM export` rows allocate and
  export the way vLLM's extensible KV cache does, and behave the same.
- **`refused` rows are the limits doing their job**: a block per request with
  blocks that are not whole LBAs, and ranges that are not dword aligned.

Timings are not in the table on purpose. The GPU, the SSD and the PCIe between
them are all emulated, so the only thing the numbers show is that fewer
commands is less emulation.

## How the micro-test is put together

```text
 kv_exporter  (vLLM stand-in)                    kv_io / kv_rdma  (LMCache stand-in)
 ───────────────────────────                     ───────────────────────────────────
 KV cache in VRAM: hipMalloc, or
 hipMemCreate + hipMemMap (--vmm)
 export as a dma-buf ─► fd
        │
        └── AF_UNIX SOCK_SEQPACKET, SCM_RIGHTS ───► fd
            16-byte export id + fd, ACK                │
            (LMCache's fd_channel.py framing)          ├─ io_uring: register the fd as a
                                                       │  fixed buffer against the NVMe
 fill VRAM / copy VRAM out  ◄── commands ──────────────┤  READV_FIXED / WRITEV_FIXED
 with hipMemcpy, for checking                          │  { offset in dma-buf, length } x N
                                                       │
                                                       └─ or: ibv_reg_dmabuf_mr, RDMA
                                                          READ / WRITE with N SGEs

                      NVMe controller ◄── SGL: N data descriptors ──► GPU VRAM BAR
```

- `kv_exporter` allocates a paged KV cache the way vLLM lays one out, layers
  back to back and `num_blocks` blocks of `block_bytes` in each, exports it and
  sends the fd. With `--vmm` it allocates and exports through the HIP virtual
  memory API, as vLLM's extensible KV cache and LMCache's `VmmRocmIPCWrapper`
  do; otherwise with `hipMalloc` and `hsa_amd_portable_export_dmabuf`. It uses the same message framing as LMCache's
  `lmcache/v1/platform/fd_channel.py`. After that it only fills VRAM with a
  pattern or copies VRAM out when asked.
- `kv_io` picks a chunk: a random set of block ids, the same in every layer.
  STORE writes those ranges of VRAM to a contiguous extent on the device, then
  reads the extent and a megabyte either side of it back through ordinary
  `O_DIRECT` host buffers. LOAD writes a pattern to the extent, reads it into
  the ranges, and has the exporter copy all of VRAM out: the chunk must be in
  its blocks and every other byte of VRAM must be untouched.
- `kv_rdma` does the same with the RDMA NIC and a second queue pair on the same
  device whose host memory stands in for a remote store.
- `run-test.sh` runs one case and reports, from kprobes on the two functions
  in `nvme-pci` that build a dma-buf request's data pointer, how many commands
  went out as PRPs and how many as SGLs with how many descriptors.

The test target can be the raw namespace or a file on XFS on it, which is what
an LMCache GDS slab is: `--dev /mnt/nvme/lmcache_gds_slab.bin` passes in both
modes with no further kernel change.

## What it took

### Kernel: vectored dma-buf registered buffers

The starting point is the `io_uring` dma-buf read/write series, as backported
to 7.2 in kernel-tools (`patches/dmabuf-72x-backport`, 20 patches). It lets a
dma-buf be registered as an `io_uring` fixed buffer against a block device or
an XFS file, and `READ_FIXED`/`WRITE_FIXED` then take a single offset and
length into it. That is one contiguous range of VRAM a request, so one NVMe
command a KV block. It already carries an NVMe SGL path, but what its
descriptors follow is how the *dma-buf* is fragmented, not what the caller
wants scattered.

[`kernel/0001-vectored-dma-buf-registered-buffers.patch`](kernel/0001-vectored-dma-buf-registered-buffers.patch)
adds `READV_FIXED`/`WRITEV_FIXED` for such a buffer:

- Each `iovec` names a byte range of the dma-buf, `iov_base` being the offset.
  The request moves their concatenation to or from one extent of the device.
- The ranges travel as a `struct dma_buf_io_vec` in the `iov_iter` and in the
  bio. Positions count bytes into the concatenation, so the block layer
  advances, clones and splits such a bio exactly as it does a single range.
- A bio is split so no request has more ranges than `max_segments`, and ranges
  that break the queue's `dma_alignment` are refused.
- `nvme-pci` builds SGL data descriptors range by range, always uses an SGL
  for a vectored request, and fails it on a controller without SGLs.

It adds about 370 lines and is deliberately a proof of concept: see
[Limits](#limits).

### QEMU: multi-descriptor SGLs into VRAM

The fork QEMU's emulated NVMe can DMA into the GPU's VRAM BAR (`vram-dev`).
`nvme_map_sgl()` decided whether a transfer is DMA or directly mapped from the
address in the command's own SGL descriptor. For a segment descriptor that is
the address of the descriptor *list*, which is in guest RAM, so the first data
block in VRAM was then refused with status 0x12, Invalid Use of Controller
Memory Buffer. A single-descriptor SGL worked, which is why the earlier
dma-buf tests never saw it.
[`qemu/0001-hw-nvme-classify-sgl-by-first-data-descriptor.patch`](qemu/0001-hw-nvme-classify-sgl-by-first-data-descriptor.patch)
takes the kind from the first descriptor of the segment. The decision is made
the same way for the CMB and PMR, in code the fork shares with upstream, so
the same failure is likely there for a multi-descriptor SGL into a CMB; that
was not tried.

### Things found on the way

- **NVMe multipath has no dma-buf path.** Registering a dma-buf against a
  multipath head device returns `EOPNOTSUPP`. SPDK's controller reports itself
  multipath capable, so its namespace only worked with
  `nvme_core.multipath=N`. `guest-setup.sh` reloads the drivers that way.
- **No bit bucket descriptors** in either emulated controller, so a read
  cannot skip bytes of the on-disk chunk. The on-disk layout has to be exactly
  the bytes wanted, in order, padded to an LBA. The Linux `nvme-pci` driver
  never sends one in any case.
- **`nvme_setup_cmd` cannot tell PRP from SGL.** That tracepoint fires before
  the PCI driver builds the data pointer, so its `flags` field is always 0.
  Hence the kprobes.
- **`ktool dmabuf-test` is stale** against the installed `qemu-tool`: it asks
  for a `vfio-user-rocjitsu-vm` stack that no longer exists.

### NVMe-oF

Read from the SPDK and kernel sources rather than run:

- **PCIe-style SGLs do not go over fabrics.** An NVMe-oF command carries a
  transport SGL: keyed data blocks naming remote memory for RDMA, a single
  transport or in-capsule descriptor for TCP. Where the bytes land in host
  memory is the host stack's business.
- **RDMA can scatter, in principle.** SPDK's RDMA target accepts up to 16 keyed
  descriptors a command (`MSDBD`). Linux `nvme-rdma` never sends more than one:
  it registers the request as one fast-registration memory region, whose pages
  must be contiguous in the middle, or sends small writes inline.
- **The dma-buf series is `nvme-pci` only.** `nvme-rdma` and `nvme-tcp` have no
  dma-buf request path in this kernel, so a dma-buf registered buffer cannot
  target an NVMe-oF namespace at all yet.

What works today for a remote store is RDMA directly, as `kv_rdma` shows: an
`ibv_reg_dmabuf_mr()` of the same fd, and work requests whose SGE lists name
the KV blocks. The emulated NIC takes 8 SGEs a work request.

## Reproducing it

All of this was run on a WSL2 host with KVM, with `qemu-tool` 1.4.1 from
qemu-minimal.

1. **Build the kernel**: Linux v7.2.6, the backported series, then the
   vectored patch:

   ```bash
   git clone --depth 1 -b v7.2.6 https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git
   cd linux
   git am <kernel-tools>/patches/dmabuf-72x-backport/*.patch
   git apply <this dir>/kernel/0001-vectored-dma-buf-registered-buffers.patch
   ```

   Configure from the guest's own `/boot/config-*` and `lsmod`
   (`make LSMOD=... localmodconfig`), set `LOCALVERSION`, and
   `make -j$(nproc) bindeb-pkg`. Leaving the last `git apply` out gives the
   kernel the `block per SQE` rows need and nothing more, which is how the
   baseline was measured.

2. **Build QEMU with the fix**, inside the image the stack runs, so the binary
   matches its libraries:

   ```bash
   git -C <qemu fork> apply <this dir>/qemu/0001-hw-nvme-classify-sgl-by-first-data-descriptor.patch
   docker run --rm -v <qemu fork>:/build/qemu --entrypoint sh <qemu-ref image> -c \
     'cd /build/qemu && ./configure --target-list=x86_64-softmmu --enable-slirp --prefix=/opt/qemu && make -j"$(nproc)"'
   ```

3. **Bring the fleet up** with [`fleet-overlay.xml`](fleet-overlay.xml) over
   the `rocm-golden.xml` of qemu-minimal, sharing a host directory with the guest:

   ```bash
   qemu-tool quick-start up --yes --no-metrics --no-size-from-host \
     --xml <qemu-minimal>/qemu/stacks/rocm-golden.xml --xml fleet-overlay.xml \
     --stack-dir /var/lib/qemu-tool/stacks/kvsgl --filesystem <share>
   ```

   Mount the patched binary over the image's with a
   `docker-compose.override.yml` in the stack directory, then restart the
   stack:

   ```yaml
   services:
     qemu-1:
       volumes:
         - "<path>/qemu-system-x86_64:/opt/qemu/bin/qemu-system-x86_64:ro"
   ```

4. **Stage what the guest needs** in the share: the kernel packages, this
   directory's sources as `poc/`, and the GPU's discovery blob, which belongs
   to the rocjitsu build serving the socket:

   ```bash
   docker exec kvsgl-rocjitsu-1-1 sh -c \
     'rj-ip-discovery gfx1250 /tmp/i.bin >&2 && cat /tmp/i.bin' > <share>/ip_discovery.bin
   ```

5. **In the guest** (`qemu-tool ssh kvsgl-1`): install the kernel packages
   with `dpkg -i`, which also has DKMS rebuild amdgpu for them, then

   ```bash
   sudo /mnt/host/poc/guest-boot-kernel.sh 7.2.6-<localversion>+
   # after the reboot
   sudo mount -t 9p -o trans=virtio,version=9p2000.L hostfs /mnt/host
   sudo /mnt/host/poc/guest-setup.sh
   sudo /opt/kvsgl/run-all.sh
   ```

To run the LMCache backend's test there as well, the guest needs a Python
with PyTorch (the CPU build is enough) and an LMCache v0.5.8 source tree with
this repository's `patches/lmcache` applied:

```bash
sudo env PYTHONPATH=<lmcache tree> LD_LIBRARY_PATH=/opt/rocm/lib \
    <venv>/bin/python /opt/kvsgl/lmcache/test_backend.py /dev/nvme1n1
```

Installing PyTorch inside the guest needs the corporate TLS root installed
there first; nothing else above needs the guest to reach the network.

## From the micro-test to vLLM and LMCache

The micro-test is two stand-ins. What each side already has, and what is
missing, in the versions this repository pins (vLLM v0.34.0, LMCache v0.5.8):

| Piece | State |
| --- | --- |
| vLLM KV cache exportable as an fd on ROCm | There: the extensible KV cache with `lmcache.mp.use_vmm_api=true`, kept on ROCm by `patches/vllm/02-vllm-rocm-extensible-kv-fd-exporter.patch`. |
| fd from vLLM to the LMCache server | There: `fd_channel.py`, `SCM_RIGHTS`, keyed by export id. The micro-test uses its framing. |
| The server keeping the fd | Upstream closes it once `VmmCudaIPCWrapper._import_and_map()` has imported it. The patch keeps a duplicate on ROCm, registered against the range the server maps (`platform/kv_dmabuf.py`), and drops it when the mapping goes away. |
| Is that fd a dma-buf the block layer accepts? | Yes, on the emulated GPU with ROCm 10.2: `kv_exporter --vmm` exports with `hipMemExportToShareableHandle` and both NVMe and RDMA take the fd. An extensible KV cache is several such allocations mapped into one range, so several fds, each registered and addressed on its own; the micro-test uses one. |
| NVMe to GPU memory in LMCache | There, as GDS: `gds_backends/` (`hipfile`, `ugds`, ...) read a slab into a *staging* tensor the server owns, and a GPU copy then scatters staging into the KV blocks (`object_group_transfer/nvme_dma.py`, then the block transfer). |
| NVMe straight into the KV blocks | Missing upstream; the patch adds it (`object_group_transfer/nvme_direct.py`). For a chunk it computes each block's `(offset, length)` in vLLM's allocation and issues one vectored request against the slab, in place of the staging read plus the scatter copy. |

The patch, `patches/lmcache/18-lmcache-iouring-dmabuf-nvme-direct.patch`,
is built into the LMCache wheel and image with the rest of `patches/lmcache`.
It does two things, both off unless asked for.

**A GDS backend on `io_uring` dma-buf buffers**, `iouring_dmabuf`
(`--gds-l1-backend`, or `GDS_L1_BACKEND` for the compose stack). It is small
and independent of SGLs: it exports a registered staging tensor with
`hsa_amd_portable_export_dmabuf`, registers the fd in a ring slot on first use
against the slab, and serves `read_async`/`write_async` with
`READ_FIXED`/`WRITE_FIXED`. The slab is a directory on XFS, as for hipFile, or
a raw block device, as for uGDS, and no vendor file library or driver is
involved. It needs only the backported series. The `io_uring` calls are made
through raw system calls from Python, so there is nothing to compile.

**Loading straight into the KV blocks**, with `LMCACHE_NVME_DIRECT_KV=1`. A
run of slab-backed chunks is planned as vectored requests, one slab extent and
a list of `(offset, size)` ranges in the engine's dma-buf, which the vectored
kernel patch turns into one command per transfer-size limit. It takes the same
KV layouts as LMCache's direct host copy, where a paged block is one
contiguous run per layer, and anything it cannot take is left to the staged
path: a chunk a retrieve only partly writes, a sliding-window group, a chunk
that is not whole slab blocks, and every chunk after the kernel or the device
has refused one. Its counters are in the server's `/status` under
`nvme_direct`.

The dma-buf of the KV memory has to come from the engine. The server cannot
make one for memory it attached over legacy HIP IPC:
`hsa_amd_portable_export_dmabuf` on such a mapping crashes the ROCm 10.2
runtime rather than refusing. So the direct path needs
`lmcache.mp.use_vmm_api=true` (`LMCACHE_USE_VMM_API=true`), where vLLM hands
the fd over, and does nothing without it.

[`lmcache/test_backend.py`](lmcache/test_backend.py) drives the backend in
the guest through `create_backend("iouring_dmabuf")`, LMCache's own loader,
and checks whole-block, partial-block and vectored transfers in both
directions from outside the backend:

```text
  PASS: LMCache's loader lists the backend
  slab /dev/nvme0n1, block size 512
  PASS: write_async: 1 MiB of GPU memory is in the slab at its offset
  PASS: read_async: 1 MiB of the slab is in GPU memory at its offset
  PASS: write_async: 13192 bytes, with a partial last block
  PASS: read_async: 13192 bytes, with a partial last block
  PASS: readv_dmabuf: 64 ranges of 5000 bytes in their places, nothing between them touched
  PASS: writev_dmabuf: 64 ranges of 5000 bytes gathered in order
ALL PASS
```

What that test is not: the guest has no ROCm PyTorch, so the "tensor" is a
`hipMalloc` allocation behind the four attributes a backend reads, and PyTorch
is the CPU build with `torch.version.hip` set to get past the backend's
environment check. It does not reach the transfer path, which needs LMCache's
native extension and a registered KV cache.

Two things the backend gives up that a real one should not: every transfer
waits for its stream and for the device before returning, and a transfer that
is not whole blocks moves its tail through host memory.

## The full stack

[`stack/`](stack/) runs LMCache's MP server and vLLM inside the guest, from
the wheels `make wheels` builds, and checks a KV round trip through them.
`guest-install-wheels.sh` installs the wheels into a virtualenv;
`run-native.sh MODE` starts the two processes the way the compose file does
and runs `kv_direct_test.py`. vLLM registers its KV cache through the VMM
API in every mode (`lmcache.mp.use_vmm_api=true`), so the handle LMCache
receives is a dma-buf fd. The modes differ in LMCache's L1:

| Mode | L1 | How a chunk moves |
| --- | --- | --- |
| `dram` | DRAM | the stack as it ships |
| `staged` | slab on XFS on the NVMe, `iouring_dmabuf` backend | NVMe to a staging tensor, then the block transfer kernel |
| `direct` | the same slab, `LMCACHE_NVME_DIRECT_KV=1` | NVMe commands on the KV blocks themselves |

The test sends three prompts cold, sends them again from vLLM's own prefix
cache, drops that cache, and sends them a third time so that the KV can only
come from LMCache. It requires L1 writes, L1 hits, and completions that are
token for token the cold ones. The slab modes are also compared with the DRAM
run's completions, which they must match exactly: the same bytes restored to
the same blocks leave the same computation.

### On a passed-through GPU

A real GPU in the guest, by VFIO, with QEMU's NVMe pointed at its VRAM BAR
([`passthrough/`](passthrough/)). The GPU's full VRAM has to be CPU visible
(a resized BAR 0), which is what lets an NVMe command address any KV block.

[`ipc/ipc_dmabuf_test.py`](ipc/ipc_dmabuf_test.py) is the micro-test again
as two Python processes and nothing else: one allocates VRAM through the HIP
VMM API and sends the exported fd over a Unix socket, the other registers it
against the NVMe device and moves ranges with LMCache's own `io_uring`
binding. On the RX 9070 XT:

```text
owner pid 1708: 64 MiB of VRAM at 0x792f53c00000, exported as fd 6
  PASS: the HIP VMM handle exports a dma-buf
I/O process pid 1715: received it as fd 4, 64 MiB, exporter 'drm'
  PASS: the fd crossed the socket to another process as a dma-buf
  PASS: it is the same buffer (inode and size)
  PASS: io_uring registers it against the NVMe device
...
64 strided ranges: 64 ranges, 8192 KiB
  PASS: store moved 8388608 bytes
  PASS: the disk extent holds the ranges' bytes, in range order
  PASS: the disk either side of the extent is untouched
  PASS: load moved 8388608 bytes
  PASS: each range of VRAM holds its part of the extent
  PASS: VRAM outside the ranges is untouched
  NVMe commands: 16 to store, 16 to load
  PASS: fewer commands than ranges, so one command carried several (64 ranges)
ALL PASS (24/24)
```

Sixteen commands for 8 MiB is the controller's 512 KiB transfer limit, four
ranges to a command.

Then the stack, with SmolLM2-135M and gfx1201 wheels
(`AIC_GPU=real run-native.sh MODE`). All three modes pass. The direct run:

```text
4. the same 3 prompts, KV from LMCache
   after: L1 hits +6, nvme_direct {'transfers': 6, 'chunks': 12, 'bytes': 70778880, 'requests': 360, 'ranges': 420, 'staged_chunks': 0, 'enabled': True, 'disabled_reason': None}
  PASS: LMCache stored the prompts' KV (6 chunks)
  PASS: the second pass was served from LMCache L1
  PASS: every completion is token for token the cold one
  PASS: token log-probabilities within 1.53e-01 of the cold ones (1.33e-01; vLLM's own prefix cache moves them 7.65e-02)
  PASS: completions and log-probabilities are those of /var/log/kvsgl-stack/dram/warm.json (largest difference 0.00e+00)
  PASS: chunks were stored on the NVMe direct path (6)
  PASS: chunks were retrieved on the NVMe direct path (6)
  PASS: none fell back to staging (0)
  direct path: 12 chunks, 70778880 bytes, 360 requests, 420 ranges
ALL PASS
```

Six 256-token chunks, 5.9 MB each across the model's 30 layers, went to the
slab and came back without a staging copy. vLLM's extensible KV cache is a
separate allocation, and so a separate dma-buf, for each layer, and a request
addresses one dma-buf: a chunk is 30 requests, one a layer. Within a layer
adjacent blocks are one run (`LBNHC` layout); the retrieves landed in blocks
that were not all adjacent, and there the requests carried more than one
range (240 ranges in 180 requests).

### The three load paths compared

`AIC_BENCH=1 run-native.sh MODE` runs `kv_path_bench.py` instead of the
round-trip test: eight prompts of about 3,700 tokens, stored once, then five
rounds in which vLLM's prefix cache is dropped and every prompt's KV has to
come back through LMCache, 82.6 MB a prompt in 14 chunks. A request asks for
one token; the same request served from vLLM's own prefix cache is the floor,
and the load time is the median latency above it.

| Path | Mode | vLLM's default layout (`LBNHC`) | Block-outermost (`BLNHC`) |
| --- | --- | --- | --- |
| NVMe to host memory to VRAM | `classic`: DRAM L1 that keeps nothing over an `fs_native` L2, `O_DIRECT` | 14.5 to 16.1 ms | 14.3 to 16.7 ms |
| NVMe to a staging tensor in VRAM, then a GPU copy | `staged` | 11.5 to 12.6 ms | 11.1 to 12.7 ms |
| NVMe to the KV blocks | `direct` | 12.8 to 14.3 ms, 420 requests a prompt | 9.5 to 10.1 ms, 14 requests a prompt |

Ranges are over two or three runs of each. At 9.5 ms the direct path moves
8.7 GB/s. Every cell returns the same completions, and the same
log-probabilities to the last bit, across paths and across layouts.

The layout decides what a request can cover. A fixed-buffer request names one
registered buffer, and under vLLM's default layout the extensible KV cache is
a separate allocation, so a separate dma-buf, for each layer: a chunk is a
request a layer. `VLLM_KV_CACHE_LAYOUT=BLNHC`, which vLLM already has, puts
the block outermost and the whole cache in one allocation. Each block then
holds its layers side by side, a chunk is 120 short ranges (30 layers of 4
blocks, 49 KB each) scattered through one dma-buf, and one request with an
SGL covers it. vLLM needs no change for this. LMCache did: vLLM still
exports the one allocation once per layer and the server maps each export
separately, so the patch recognises mappings of one dma-buf as one buffer.

What this does and does not say:

- **The storage is not real.** QEMU serves the NVMe from the host's page
  cache with a `memcpy`, at several GB/s whichever way the data is headed,
  so no path is waiting for a device and the differences are the software
  around the I/O. On an SSD the copies the first two paths make, and the
  host memory bandwidth the first one uses, would weigh differently.
- **Request count is what the direct path lives or dies by.** Issued one at
  a time, 420 requests a prompt took 57.7 ms (1.4 GB/s); queued together,
  about what the staged path takes; as 14 requests, less than it.
- **The loads are small.** 10 to 16 ms above a 23 ms floor, with a
  millisecond or two of run-to-run spread, on a model whose KV is 23 KB a
  token.

Two things about the setup that are not obvious:

- **The NVMe image must not be opened `O_DIRECT`.** QEMU serves a command
  into VRAM by passing the block layer a pointer into its mapping of the
  GPU's BAR. With an emulated GPU that is shared memory; with VFIO it is a
  mapping without `struct page`s, which `O_DIRECT` cannot pin, and every
  command fails with a media error (`sct 0x2 / sc 0x81`). `qemu-tool`'s
  `--nvme` always sets `cache.direct=on`, so `host-run-vm.sh` adds the
  device itself with `cache.direct=off`.
- **The guest image has no GPU firmware**, having been built for the
  emulated GPU; `passthrough/guest-setup.sh` installs the host's.

### On the emulated GPU

Not practical, though nothing in it failed outright. rocjitsu runs every
kernel in software, at about two seconds a launch, and four things in vLLM's
start-up assume a real GPU. `guest-install-wheels.sh` patches each behind an
environment variable that `run-native.sh` sets unless `AIC_GPU=real`:

- vLLM creates an NCCL process group even for one rank; loading the RCCL device
  code makes the rocjitsu in-guest code translator grow until the engine is
  killed for memory. The group is made with gloo instead.
- The start-up profiling run samples through a Triton top-k/top-p kernel that
  did not finish in 25 minutes; the torch implementation takes its place.
- hipBLASLt has no heuristic for the emulated gfx1250, so rocBLAS is used.
- The dma-buf KV cache keeps a 3 GiB margin free on ROCm and the emulated GPU
  has 1 GiB, so no KV block fits; the margin is made settable.

The dma-buf KV cache also refuses `--num-gpu-blocks-override`, which is how
the repository's own emulator test avoids the profiling run altogether. With
all of that and a two-layer copy of the model (`truncate_model.py`), start-up
still takes about half an hour, and a killed engine leaves the emulated GPU
needing a power cycle. The runs there were stopped in favour of passthrough
before any mode completed.

## vLLM alone: an offloading spec for NVMe

The same I/O without LMCache in the path. vLLM's `OffloadingConnector` moves
KV blocks between the GPU and a medium that a *spec*, loaded as a plug-in, provides, and
hands the spec's worker the device addresses of the blocks. The specs vLLM
ships put the blocks in pinned host memory and tier out to storage from
there. [`vllm-nvme/`](vllm-nvme/) is a spec with no host tier: its worker
exports the KV cache's memory through dma-buf, registers it with `io_uring` against the
NVMe device and stores and loads blocks with vectored fixed-buffer requests.
vLLM owns the memory, so there is no fd to pass and no layout to mirror.

It needs no change to vLLM. The spec is loaded out of tree
(`spec_module_path`), and the index and eviction are `CPUOffloadingSpec`'s,
with a chunk number meaning a slot on the device where it meant a row of a
host tensor:

```text
--kv-transfer-config '{"kv_connector": "NvmeOffloadingConnector",
  "kv_connector_module_path": "kv_nvme_offload.connector", "kv_role": "kv_both",
  "kv_connector_extra_config": {"spec_name": "NvmeDmabufOffloadingSpec",
    "spec_module_path": "kv_nvme_offload.spec", "nvme_path": "/dev/nvme0n1",
    "nvme_bytes_to_use": 4294967296, "block_size": 256}}'
```

Where the dma-buf comes from depends on how vLLM allocated the cache:

- **The plain KV cache** (`--no-enable-extensible-kv-cache`) is one ordinary
  allocation, which `hsa_amd_portable_export_dmabuf` exports by address: one
  dma-buf whatever the layout, and the stock `OffloadingConnector`.
- **The extensible KV cache**, vLLM's default, is HIP virtual memory, which
  that call does not know. The worker looks up the allocation handle behind
  an address and exports that. vLLM only creates the cache exportable if the
  connector says it exports fds, and `OffloadingConnector` does not, so
  `NvmeOffloadingConnector` is a five-line subclass that does.

`vllm-nvme/run-vllm-nvme.sh nvme|cpu` runs vLLM with one medium and
`kv_offload_test.py`: eight prompts of about 3,700 tokens stored, then five
rounds of dropping vLLM's prefix cache and sending them again. On the
passed-through RX 9070 XT:

```text
  PASS: KV was offloaded (660.6 MB stored)
  PASS: KV came back from the offloaded copy (3303.0 MB loaded)
  PASS: every completion is token for token the cold one
  PASS: token log-probabilities within 2.62e+00 of the cold ones (1.33e-01; vLLM's own prefix cache moves them 1.31e+00)
  PASS: completions and log-probabilities are those of /var/log/kvsgl-stack/vllm-cpu/offload.json (largest difference 0.00e+00)
```

It passes with both kinds of KV cache, and the log-probabilities are exactly
those of vLLM's own `CPUOffloadingSpec` on the same prompts. The layout vLLM
chose was `LBHNC`, head-major, which the LMCache direct path cannot take:
here the pages go to the device as they lie in VRAM, so the layout does not
matter.

Loading 82.6 MB a prompt added 3 to 7 ms to a request, less than any of the
LMCache paths above, though at that size the measurement is mostly noise.
Stores ran at 20 MB/s. The cause is not established; the likely one is the
test rig, where QEMU reads VRAM through a CPU mapping of the BAR to serve a
write command, and not something a real SSD would show.

What it does not do, being a first cut: more than one worker (tensor or
pipeline parallelism), pages that are not whole sectors, an index that
survives a restart, NVMe over fabrics (the kernel path is `nvme-pci` only),
and it has run on one model and one attention backend.

The worker's I/O is one call, a list of requests each naming a dma-buf,
ranges in it and a device extent. That is where a NIXL backend would go: vLLM
already loads NIXL in process for its own connectors, and NIXL's transfer of
a VRAM descriptor list against a file descriptor list is the same shape. No
NIXL plugin does dma-buf vectored I/O today; the one this repository builds,
`AIS_MT`, issues a hipFile call per descriptor.

## Real hardware: a drive without SGLs

The emulated NVMe supports SGLs; many real drives do not. A Microchip
`MTR_SLC_16GB` (`sgls 0`) was passed through to the guest beside the GPU, so
that a command's data pointers are GPU bus addresses the drive itself reads
and writes: PCIe peer to peer, with no copy and no emulation in the data
path. The vLLM-only spec ran against it on three kernels:

| Kernel | What a multi-range request does |
| --- | --- |
| 7.2.6 with the dma-buf `io_uring` backport only | no such request exists |
| with `kernel/0001` | refused on a drive without SGLs |
| with `kernel/0002` as well | built as a PRP list, when the ranges are whole pages |

A PRP list is a list of pages that need not be adjacent; only the first may
be entered part way and only the last left part way. KV blocks that are a
whole number of pages (49,152 bytes a layer here, at page-aligned addresses)
can therefore share a command without SGLs, which is what `0002` adds. On
the first two kernels the worker falls back by itself to a request for every
contiguous run of blocks, which the backport serves with PRPs on any drive.

Freshly started, vLLM gives a sequence adjacent blocks, and nothing is
scattered: every transfer was single-range requests, the backport-only
kernel was enough, and the completions were exactly those of vLLM's
`CPUOffloadingSpec`. To scatter the blocks the test sends eight prompts at
once with `--long-prefill-token-threshold 64`, so that the sequences take
blocks turn about. Worker rates, 3.3 GB loaded and 0.66 GB stored a run:

| Kernel | Layout | Requests (ranges) | Load | Store |
| --- | --- | --- | --- | --- |
| backport only | layer-outermost | 30,030 (30,030) | 4.56 GB/s | 3.94 GB/s |
| with `0001` | layer-outermost | 30,030 (30,030) | 4.58 GB/s | 3.51 GB/s |
| with `0001` and `0002` | layer-outermost | 20,160 (30,090) | 4.55 GB/s | 4.16 GB/s |
| backport only | block-outermost | 957 (957) | 5.20 GB/s | 4.30 GB/s |
| with `0001` | block-outermost | 955 (955) | 5.22 GB/s | 4.30 GB/s |
| with `0001` and `0002` | block-outermost | 625 (955) | 5.19 GB/s | 2.21 GB/s |

What that says:

- **No kernel patch of ours is needed for this to work on a PRP drive.** The
  backport alone, which is what Linux 7.4 merged in a later revision, moves
  scattered KV blocks between this drive and VRAM.
- **Fewer requests bought nothing here.** Loads run at the same rate whether
  a transfer is 957 requests or 625, 30,030 or 20,160: the drive sets it.
  Stores vary from run to run (each figure is one run) and show no pattern.
- **The data is right.** With the worker's `verify` option, which reads the
  device extent back through host memory and compares it with the VRAM
  ranges after every transfer, 1.98 GB of scattered transfers on each kernel
  had no mismatch. Completions are not compared in these runs: batched with
  different neighbours they are not reproducible to the token, with or
  without offloading.
- **The block-outermost layout is faster to load and slower to run.** One
  dma-buf and long runs give 5.2 GB/s against 4.5, but a request served
  from vLLM's own prefix cache took about twice as long under it as under
  vLLM's default layout (0.11 s against 0.057 s), with this attention
  backend.

## Stacking with the host-memory spec

`OffloadingConnector` takes one spec, so host memory and NVMe are
alternatives. vLLM's `MultiConnector` can run two connectors at once: it
saves to all of them and loads from the first that has the chunk.
`run-vllm-nvme.sh multi` runs `CPUOffloadingSpec` and the NVMe spec that way,
in the order `AIC_ORDER` gives. Against the PRP drive, with vLLM's plain KV
cache, every combination returned the same log-probabilities as
`CPUOffloadingSpec` alone:

| Order | Sizes | Loads served by | NVMe written |
| --- | --- | --- | --- |
| host memory, NVMe | both hold everything | host memory, 26.6 GB/s | 0.66 GB |
| host memory, NVMe | host memory holds 3 prompts of 8 | NVMe, 4.9 GB/s | 0.66 GB |
| NVMe, host memory | both hold everything | NVMe, 4.9 GB/s | 0.66 GB |
| NVMe, host memory | NVMe holds 3 prompts of 8 | host memory, 26.6 GB/s | 4.62 GB |

It works, in either order, but it is two caches side by side and not a
hierarchy:

- **Every chunk is written to both.** Nothing moves from one to the other.
- **A first tier too small for the working set serves nothing.** The test
  walks eight prompts in a cycle and the first tier holds three, so by the
  time a prompt comes round again its chunks have been evicted: LRU against
  a cycle longer than the cache.
- **A chunk loaded from one child is stored again by the other.** With the
  small NVMe tier first, the drive took 4.62 GB of writes for 0.66 GB of KV
  over five rounds.
- **The children must be the same connector class.** `MultiConnector` builds
  Prometheus metrics once per class, and with the `NvmeOffloadingConnector`
  subclass as one child vLLM fails at start-up on duplicated metric names.
  The stock class cannot make the extensible KV cache exportable, so this
  ran with the plain KV cache only. The metrics that result are shared: the
  two children cannot be told apart in them.

## Inspecting dma-buf buffers

[`tools/dmabuf_inspect.py`](tools/dmabuf_inspect.py) lists every dma-buf in a
system and says, for each, what backs it, who holds it, what is attached to
it and, on request, where it physically is. It reads:

| What | From |
| --- | --- |
| size, exporter, name, references, attached devices | debugfs `dma_buf/bufinfo` |
| which processes hold an fd for it | `/proc/PID/fdinfo`, matched by inode |
| for a DRM buffer, whether it is in VRAM or in system memory the driver manages | debugfs `dri/<device>/amdgpu_gem_info`, which gives the inode a buffer object was exported as |
| physical addresses (`--phys`, `--layout`) | maps the buffer with an fd borrowed from a holder (`pidfd_getfd`), touches its pages, and records with bpftrace the frames the exporter installs |

System memory against device memory comes from the exporter (`udmabuf` and
the dma-heaps are system memory) and, for DRM, from the driver's own record.
A buffer the driver's file does not list (one exported through KFD, or one
whose owner has exited) is classified by where its addresses turn out to be.

Two things did not work. `/proc/PID/pagemap` gives no frame numbers for a
dma-buf mapping: exporters map with `VM_PFNMAP`, which the walker behind it
skips. And this guest's kernel has no BTF, so the kernel's BPF dma-buf
iterator was not available; the bpftrace probes used are plain kprobes on
`vmf_insert_pfn_prot`, `vmf_insert_mixed` and `remap_pfn_range`, which need
none. The addresses were checked once from outside: the bytes at the
reported offset of the GPU's BAR 0, read through sysfs `resource0`, were the
pattern written to the buffer through HIP.

[`tools/dmabuf_zoo.py`](tools/dmabuf_zoo.py) makes one of each kind and
passes them to a second process:

```text
dma-buf ino 118 'zoo-udmabuf': 8 MiB, exporter 'udmabuf', 1 references
  backing : system memory: a memfd (udmabuf)
  holders : python3[7562] fd 6, python3[7569] fd 3
  physical: 1389 extents
dma-buf ino 119 'zoo-heap': 16 MiB, exporter 'system', 1 references
  backing : system memory: dma-heap 'system'
  holders : python3[7562] fd 7, python3[7569] fd 4
  physical: 16 extents
dma-buf ino 120 'zoo-vram-vmm': 64 MiB, exporter 'drm', 5 references
  backing : device memory: VRAM of amdgpu 0000:01:00.0
  holders : python3[7562] fd 9, python3[7569] fd 5
  physical: 1 extent, from a page in every 4
    +0x0: 0xc7f0000000..0xc7f3ffffff (64 MiB), BAR 0 of GPU 0000:01:00.0 + 0x3f0000000
```

### vLLM's KV cache

With the vLLM-only NVMe spec, which names the buffers it exports, under the
default layer-outermost layout: 30 buffers, one a layer, each held by the
engine and attached to the NVMe controller.

```text
dma-buf ino 77 'vllm-kv-7': 276 MiB, exporter 'drm', 5 references
  backing : device memory: VRAM of amdgpu 0000:01:00.0
  holders : VLLM::EngineCor[3853] fd 130
  attached: 0000:00:06.0
  physical: 3 extents, from a page in every 18
    +0x0: 0xc640000000..0xc64fffffff (256 MiB), BAR 0 of GPU 0000:01:00.0 + 0x240000000
    +0x10002000: 0xc6d8002000..0xc6d8ffffff (15.99 MiB), BAR 0 of GPU 0000:01:00.0 + 0x2d8002000
    +0x11000000: 0xc6dc400000..0xc6dc7fffff (4 MiB), BAR 0 of GPU 0000:01:00.0 + 0x2dc400000
```

`--layout --name vllm-kv` prints all of them as one map of VRAM in address
order. What it shows:

- **A layer's segment is not one piece of VRAM.** 276 MiB is three extents,
  256 MiB, 16 MiB and 4 MiB, the power-of-two blocks the driver's allocator
  made it from, and the smaller ones lie elsewhere in VRAM. A range of a
  dma-buf that looks contiguous can cross such a boundary, which the kernel
  resolves into separate DMA segments when it builds a command.
- **The 256 MiB blocks of the layers sit side by side**, 256 MiB apart.

Under LMCache's MP server with the block-outermost layout the picture is
different: one dma-buf of 7.97 GiB in eight extents, attached to the NVMe
controller, with 60 fds for it in the `lmcache` process and none in vLLM,
which exports the allocation once per layer and closes its copy.

One more thing the tool caught: a VRAM buffer whose owning process had
exited, kept alive by the process it was passed to, was found in system RAM
a few minutes later, after vLLM had filled VRAM. Nothing had it pinned;
presumably the driver evicted it. An address from this tool is where a
buffer is, not where it stays.

### Watching it: Prometheus and Grafana

[`tools/dmabuf_exporter.py`](tools/dmabuf_exporter.py) serves what the
inspector finds as Prometheus metrics: every dma-buf by exporter and backing,
each named buffer's size, holders and attached devices, the physical extents
from a background scan, a map of which 256 MiB slices of the GPU's BAR hold
KV cache, VRAM in use, and the read and write counters of the NVMe devices.
[`monitoring/`](monitoring/) is a Prometheus and a Grafana for it, with one
dashboard: counts and rates at the top, NVMe traffic to and from VRAM, the
VRAM map now and over time, and a table of the KV buffers.

```bash
sudo tools/dmabuf_exporter.py &              # where the GPU is; port 9105
docker compose -f monitoring/docker-compose.yml up -d   # Grafana on localhost:3300
```

The exporter, the scrape and the dashboard's queries have run end to end
against the passthrough guest. The dashboard has not yet been seen with a
KV cache in it.

## Limits

- **One SGL segment a command.** A request is split at `max_segments` ranges
  and the driver builds a single descriptor page; chaining segments would
  raise that.
- **Ranges adjacent in DMA space are not merged** into one descriptor.
- **Alignment is the queue's, not the controller's.** Ranges must be dword
  aligned because the queue says so, although QEMU's controller advertises
  byte granular SGLs.
- **Completion is whole or nothing.** A vectored request that fails part way
  reports an error with no account of which ranges were written.
- **The dma-buf has to stay put.** The registration pins the mapping; a KV
  cache that vLLM grows or remaps needs the registration redone. Nothing here
  exercises that.
- **Raw device and XFS only**, as in the series underneath.
- **A request a dma-buf.** A fixed-buffer request names one registered
  buffer. Under vLLM's default layout that makes a chunk a request a layer;
  the block-outermost layout avoids it, at the cost of being a layout the
  attention backend has to support. A request that could span registered
  buffers would remove the dependence.
- **Emulated NVMe proves the path, not the speed.** Even with a real GPU,
  QEMU moves the data between its image file and the BAR with the host CPU.
  On hardware the DMA is PCIe peer to peer, and needs an SSD that supports
  SGLs and can reach the GPU.

## Files

| File | What it is |
| --- | --- |
| `kvsgl.h` | fd-channel framing, KV geometry, patterns and the checks both I/O programs share |
| `kv_exporter.cpp` | vLLM stand-in: VRAM KV cache, dma-buf export, fd over `SCM_RIGHTS` |
| `kv_io.cpp` | LMCache stand-in for NVMe: `io_uring` fixed dma-buf, per-block or vectored |
| `kv_rdma.cpp` | LMCache stand-in for RDMA: dma-buf memory region, SGE lists |
| `run-test.sh`, `run-all.sh` | one case, and the matrix, inside the guest |
| `guest-setup.sh`, `guest-boot-kernel.sh` | guest preparation after a boot, and choosing the kernel to boot |
| `lmcache/test_backend.py` | test of the patch's GDS backend, run in the guest |
| `stack/` | the full-stack run: LMCache and vLLM in the guest, the KV round-trip test and the load-path benchmark |
| `ipc/ipc_dmabuf_test.py` | the micro-test as two Python processes |
| `passthrough/` | booting the guest with a real GPU passed through, and preparing it |
| `tools/` | `dmabuf_inspect.py`, which lists every dma-buf in a system with its backing, holders and physical addresses; `dmabuf_exporter.py`, the same as Prometheus metrics; and `dmabuf_zoo.py`, which makes some to look at |
| `monitoring/` | Prometheus, Grafana and a dashboard for the exporter |
| `vllm-nvme/` | vLLM alone: an out-of-tree offloading spec that stores KV blocks on NVMe from VRAM, its runner and test |
| `fleet-overlay.xml` | the `qemu-tool` fleet: GPU, NIC, QEMU NVMe, SPDK NVMe |
| `kernel/`, `qemu/` | the kernel patches (vectored dma-buf requests, and PRP lists for them on drives without SGLs) and the QEMU fix |
