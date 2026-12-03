# Multi-node AIC behind an llm-d router

Several AIC serving nodes, each with its own vLLM, its own LMCache server and
its own L2 storage, with [llm-d](https://llm-d.ai)'s router spreading
requests over them from a separate router node. That is the shape of a
cluster deployment. On one workstation, the nodes are QEMU guests; the
playbooks behind it take an inventory and do not care whether its hosts are
VMs.

```text
                    clients
                       |  OpenAI API, :8081
   router node   +-----v-------------------------------------+
   (this host)   | Envoy --ext_proc--> llm-d router (EPP)    |
                 | Prometheus :9098      Grafana :3300       |
                 +-----+------------+-----------------+------+
                       |            |                 |   HTTP only: requests
                 +-----v----+ +-----v----+      +-----v----+  and metric scrapes
   serving       | aic-1    | | aic-2    |  ... | aic-9    |
   nodes         | vLLM     | | vLLM     |      | vLLM     |
   (QEMU guests) | LMCache  | | LMCache  |      | LMCache  |
                 | L2: NVMe | | L2: NVMe |      | L2: NVMe |
                 +----------+ +----------+      +----------+
```

Nodes never talk to each other: no model sharding, no shared storage, no
LMCache coordinator, no RDMA mesh. The only traffic that reaches a node is
what the router node sends it.

## What is real and what is emulated

| Piece | In the QEMU fleet |
| --- | --- |
| vLLM: OpenAI API, tokenizer, scheduler, KV-cache accounting, prefix cache, `/metrics` | Real, from the nightly `aic-vllm:gfx1250` image |
| The forward pass | **Emulated** ([EMULATE.md](EMULATE.md)): a step takes the latency an MI300X took for Qwen3-8B, and emits a filler token |
| LMCache server, MP connector, DRAM L1, NIXL POSIX L2 on the node's NVMe | Real, from `aic-lmcache:gfx1250`; the KV bytes it moves are the emulator's buffers |
| llm-d router (EPP) and Envoy | Real, llm-d v1.0.0, in the no-Kubernetes configuration from the llm-d guides |
| GPU | Each guest has an emulated gfx1250 (rocjitsu) attached, which the serving stack does not use |

Completions are therefore meaningless text with realistic token counts and
timing. The routing, the scheduling, the cache accounting and every metric
are the real thing.

The emulated GPU cannot carry vLLM: it has 1 GiB of VRAM, allows one process
to use scratch memory per device lifetime, and runs a 128x128 GEMM at well
under 1 MFLOP/s. It stays attached so a guest looks like a GPU node.

## Prerequisites

- `/dev/kvm`, Docker with the compose plugin, `ansible-playbook` with the
  `ansible.posix` collection, and `python3`.
- qemu-tool, from [qemu-minimal](https://github.com/sbates130272/qemu-minimal):
  `uv tool install -e <qemu-minimal checkout>/qemu`.
- Memory: each guest is 4 vCPU / 6 GiB, and guest RAM lives in the host's
  `/dev/shm`, so 9 guests need ~57 GiB of it free. Change `<vm-vmem>`,
  `<vm-shm-size>` and `<vm-count>` in
  [multi-node/qemu-fleet.xml](../multi-node/qemu-fleet.xml) on a smaller host.
- Disk: ~9 GB per guest for its root-disk overlay (most of it the images),
  plus what it writes to its 512 GiB NVMe, which is sparse.
- Network: each guest pulls ~2.8 GB of images from `ghcr.io` and the model's
  config and tokenizer from Hugging Face. Set `HF_TOKEN` for a gated model.

## Run it

```bash
make fleet-all          # all four steps below, in order: ~9 min from blank disks
```

| Step | What it does | Time |
| --- | --- | --- |
| `make fleet-up` | Boots `aic-1`..`aic-9` with qemu-tool | ~1 min |
| `make fleet-deploy` | On every guest: Docker, the NVMe as `/mnt/aic`, the images, then LMCache + vLLM; waits until each serves the model | ~7 min the first time |
| `make fleet-router` | On this host: the llm-d router, Envoy, Prometheus and Grafana, pointed at the 9 nodes | ~1 min |
| `make fleet-smoke` | The functional check below | ~10 s |

`make fleet-down` stops the router and the guests. Their disks are kept, so
the next `fleet-up` + `fleet-deploy` skips the installs and pulls.

The fleet runs beside other qemu-tool stacks: it has its own compose project
(`aic-multinode`), subnet (172.30.0.0/16) and SSH ports (from 2622).

## Check it yourself

**The functional check**, `make fleet-smoke`, reads every node's own
`/metrics` before and after each phase:

1. every node serves the model directly, and the router answers;
2. varied prompts sent concurrently through the router land on every node;
3. prompts sharing a ~1.2K-token prefix, sent one at a time, stay on one
   node (the router's prefix-cache scorer), whose vLLM prefix cache hits;
4. each node that served stored KV in its own LMCache.

**Send your own requests** to the router, the one URL a client needs:

```bash
curl -s http://127.0.0.1:8081/v1/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","prompt":"hello","max_tokens":16}'
```

**See where each request went.** Envoy logs every request with the node
the router picked for it (a few seconds after the request):

```bash
docker logs -f aic-router-envoy-1 2>&1 | grep ' -> '
# 2026-12-02T22:08:21.881Z POST /v1/completions 200 -> 172.30.3.9:8000 69ms
```

or count requests per node straight from each node's vLLM:

```bash
for i in $(seq 1 9); do
  printf 'aic-%s ' "$i"
  curl -s "http://172.30.3.$i:8000/metrics" | awk '/^vllm:request_success_total/ {s += $2} END {print s}'
done
```

**Grafana**: <http://127.0.0.1:3300> (anonymous viewer). The home dashboard,
*AIC Multi-Node*, has the router's view (ready endpoints, scheduling rate,
per-node queue) and per-node vLLM, LMCache and host panels. *AIC Overview*,
the single-node dashboard, reads the same data summed over the nodes.

**Prometheus**: <http://127.0.0.1:9098/targets> lists every scrape target,
which should all be `UP`. Every node's series carry `node="aic-N"`.

**Inside a node**:

```bash
make fleet-ssh G=aic-3
sudo aic-node ps                 # LMCache and vLLM containers
sudo aic-node logs --tail 50 vllm-emulator
ls /mnt/aic/l2                   # this node's L2 files
```

`aic-node up|down|ps|logs` holds the node's whole configuration; ansible
renders it, and it runs the same without ansible.

| Endpoint (this host) | What |
| --- | --- |
| `127.0.0.1:8081` | Envoy: the OpenAI API, routed by llm-d |
| `127.0.0.1:3300` | Grafana |
| `127.0.0.1:9098` | Prometheus |
| `127.0.0.1:9095/metrics` | llm-d router metrics |
| `127.0.0.1:19000` | Envoy admin |
| `172.30.3.N:8000` | node N's vLLM (OpenAI API and `/metrics`) |
| `172.30.3.N:9091`, `:19090`, `:9100` | node N's LMCache, NIXL and node_exporter metrics |
| `127.0.0.1:2621+N` | node N's SSH |

Nothing else is published beyond loopback and the fleet's own bridge. The
exception is the llm-d router (EPP): it has no bind-address option, so its
`:9002`, `:9003` and `:9095` listen on every interface of this host.

## On real hosts

[multi-node/ansible/inventory.example.yml](../multi-node/ansible/inventory.example.yml)
is the shape: hosts in `aic_nodes` and one in `aic_router`. Then
`make multi-node-deploy MN_INVENTORY=<file>` runs the same two playbooks.
Every default is in
[multi-node/ansible/group_vars/all.yml](../multi-node/ansible/group_vars/all.yml).
Override them as host variables in the inventory, or with `-e`: that file
outranks a group's `vars:` in the inventory, which ansible silently ignores.

Nothing in the deployment authenticates. A serving node publishes vLLM
(`:8000`), LMCache (`:9091`) and NIXL (`:19090`) metrics on every interface,
and the router's EPP listens on `:9002`, `:9003` and `:9095` on every
interface of the router host. Firewall them: open a node's ports to the
router host only, and the EPP ports to nothing outside the router host.

Each node also needs a node_exporter on `:9100`, which the playbooks do not
start (the QEMU guests' image runs `prometheus-node-exporter`). Without one,
the `node_exporter` targets stay down and the per-node host panels are empty.

Not there yet:

- **The GPU serving mode.** `aic_serving_mode` only accepts `emulate`; the
  next stage runs the real `lmcache` + `vllm` services on a GPU node.
- **The router endpoint list is static.** A node that goes away stays in it
  until `router.yml` runs again.
- **The router-node playbook has only run with the router on the ansible
  controller** (the fleet's case). `make multi-node-smoke` and
  `make multi-node-router-down` work only there: they read the router's
  files from `AIC_ROUTER_DIR` on this host.
