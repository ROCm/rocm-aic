# Multi-Node Serving with llm-d

Serve one model from several AIC nodes behind a single OpenAI endpoint. Each
serving node runs the AIC stack from the [Quick Start](QUICK_START.md): vLLM,
LMCache and its cache tiers. A router node runs the router from
[llm-d](https://llm-d.ai), which picks a node for each request from the
nodes' queue depth, KV-cache usage and prefix-cache hits, plus the Prometheus
and Grafana that watch every node.

```text
                    clients
                       |  OpenAI API
   router node   +-----v-------------------------------------+
                 | Envoy --ext_proc--> llm-d router (EPP)    |
                 | Prometheus                Grafana         |
                 +-----+------------+-----------------+------+
                       |            |                 |   requests and
                 +-----v----+ +-----v----+      +-----v----+  metric scrapes
   serving       | node-1   | | node-2   |  ... | node-N   |
   nodes         | vLLM     | | vLLM     |      | vLLM     |
                 | LMCache  | | LMCache  |      | LMCache  |
                 | L2: NVMe | | L2: NVMe |      | L2: NVMe |
                 +----------+ +----------+      +----------+
```

Two ansible playbooks build this from an inventory: `nodes.yml` deploys the
serving stack on every host in group `aic_nodes`, and `router.yml` deploys
the router on the host in group `aic_router`. They do not care whether the
hosts are cluster nodes or VMs. The router node can also be one of the
serving nodes.

## Prerequisites

- On the machine you run ansible from: `ansible-playbook` with the
  `ansible.posix` collection, `python3`, and SSH access to every host.
- On every host: Docker with the `docker compose` plugin. On the router host,
  the SSH user must be able to run `docker` without `sudo`; on serving nodes
  ansible uses `sudo`.
- The router host must reach each serving node on its vLLM port (`8000`) and
  its metrics ports (`9091` LMCache, `19090` NIXL, `9100` node_exporter).
- A Hugging Face token (`HF_TOKEN`) for a gated model.

## Set up

### Real nodes

> [!NOTE]
> Work in progress: serving nodes deployed by `nodes.yml` run the
> [emulated](EMULATE.md) vLLM forward pass on CPU, not the GPU stack. The
> router side is complete. See [Work in progress](#work-in-progress).

1. **Describe your nodes.** Copy
   [multi-node/ansible/inventory.example.yml](../multi-node/ansible/inventory.example.yml)
   and list your serving nodes under `aic_nodes` and the router under
   `aic_router`.
2. **Deploy the serving nodes and the router.**

   ```bash
   make multi-node-deploy MN_INVENTORY=my-inventory.yml
   ```

   This runs `nodes.yml`, which starts LMCache and vLLM on every node and
   waits until each serves the model, then `router.yml`.
3. **Check it.** `make multi-node-smoke` runs smoke tests. It needs the
   router on this host (see [Work in progress](#work-in-progress));
   otherwise, see [Use it](#use-it).

#### Nodes you already run

If your serving nodes already run AIC, deploy only the router. `router.yml`
never connects to the serving nodes; it reads their addresses and ports from
the inventory:

```bash
ansible-playbook -i my-inventory.yml multi-node/ansible/router.yml
```

Such a node must publish its vLLM port and its metrics ports on the host. A
stack started with `make up` publishes none of them, as its clients run on its
private Docker bridge. `nodes.yml` layers
[multi-node/node-compose.yml](../multi-node/node-compose.yml) over the stack,
which publishes these ports for you.

| Variable | Default | What |
| --- | --- | --- |
| `aic_node_address` | `ansible_host` | The address the router reaches the node at. Must be a numeric IP address: the router's file discovery does not resolve host names. |
| `aic_vllm_port` | `8000` | The node's vLLM port (OpenAI API and `/metrics`) |
| `aic_model` | `Qwen/Qwen3-8B` | The model the nodes serve. The router checks for it too, so set it once for every host: `-e aic_model=...` |

The metrics ports (`9091`, `19090`, `9100`) can be edited in
[multi-node/router/prometheus.yml.j2](../multi-node/router/prometheus.yml.j2).
They are only needed for Prometheus and Grafana; routing uses the vLLM port
alone.

### Emulated fleet on one workstation

We provide scripts that launch guest VMs which run AIC to demonstrate
what multi-node serving with AIC looks like.

Nine QEMU guests on this host serve as the nodes, and this host is the router.
Each guest runs the real vLLM server, LMCache and NIXL L2 on its own emulated
NVMe, with an [emulated](EMULATE.md) forward pass in vLLM. Each guest also
has an emulated gfx1250 GPU (rocjitsu) with `amdgpu` loaded on it, and an
emulated RDMA NIC (ernic) on a mesh with the other guests.

Additional prerequisites:

- `/dev/kvm`, and qemu-tool **v3.0.0 or newer** from a checkout of
  [qemu-minimal](https://github.com/sbates130272/qemu-minimal):
  `uv tool install -e <qemu-minimal checkout>/qemu`. Check with
  `qemu-tool --version`; older releases do not take the fleet file. Keep the
  checkout: `make fleet-devices` uses its ansible roles, and finds it through
  the `-e` (editable) install. Set `FLEET_QEMU_MINIMAL=<checkout>` if you
  installed qemu-tool another way.
- Docker on this host that can run and build containers as you: the firmware
  for the emulated GPU is generated in the rocjitsu image, and the RDMA mesh
  builds a small helper image.
- ~57 GiB free in `/dev/shm`: each guest is 4 vCPU / 6 GiB, and guest RAM
  lives there. Change `<vm-vmem>`, `<vm-shm-size>` and `<vm-count>` in
  [multi-node/qemu-fleet.xml](../multi-node/qemu-fleet.xml) on a smaller host.
- ~9 GB of disk per guest, plus what it writes to its sparse NVMe. Each guest
  pulls ~2.8 GB of images.

The steps match the ones for real nodes:

```bash
make fleet-up        # boot aic-1..aic-9 (~1 min)
make fleet-devices   # load amdgpu on each emulated GPU, check RDMA between guests (~1 min)
make fleet-deploy    # write their inventory, nodes.yml on every guest
make fleet-router    # router.yml on this host (~1 min)
make fleet-smoke     # check routing and caching through the router (~10 s)
```

`make fleet-all` runs all five. The first `fleet-deploy` pulls ~2.8 GB of
images into every guest, which takes 7 to 20 minutes depending on the
network; later runs take about 6 minutes.

`make fleet-devices` does for the guests what a cluster node has from boot:

- **GPU.** It installs the two firmware files `amdgpu` needs that no package
  ships, generated from the rocjitsu image serving the guest, and loads
  `amdgpu` with the image's `amdgpu-probe`. After it, `rocminfo` in a guest
  lists a `gfx1250` device and HIP programs run on it. These are qemu-tool's
  own steps (its `rocjitsu_setup` role), run from its checkout.
- **RDMA.** The guests' NICs share a mesh and an L2 network, addressed
  `192.168.100.1N` on interface `rocm-ernic0`. The target checks every port
  is active and sends an RDMA ping (`rping`) from each guest to the next.

The serving stack uses neither yet: vLLM runs the emulated forward pass on
CPU, and the nodes share no storage and have no LMCache coordinator.

`amdgpu` does not stay loaded across a guest boot, and the serving containers
do not restart with the guest. After `make fleet-down`, bring the fleet back
with `make fleet-all`; it keeps the guests' disks, so nothing is pulled again.

Fleet-specific addresses:

| Address (this host) | What |
| --- | --- |
| `172.30.3.N:8000` | Node `aic-N`'s vLLM |
| `172.30.3.N:9091`, `:19090`, `:9100` | Node `aic-N`'s LMCache, NIXL and node_exporter metrics |
| `192.168.100.1N` (inside the guests) | Node `aic-N`'s RDMA NIC, reachable from the other guests only |
| `make fleet-ssh G=aic-N` | A shell on node `aic-N` |

The fleet has its own compose project (`aic-multinode`), subnet
(172.30.0.0/16) and SSH ports (from 2622), so it runs beside other qemu-tool
stacks. qemu-tool moves the SSH ports up when a port is taken; `make
fleet-ssh` reads the ones in use.

## Use it

The router listens on `127.0.0.1:8081` of the router host by default. Set
`aic_router_bind: 0.0.0.0` on the router host for clients elsewhere. Run these
on the router host, or forward its ports with
`ssh -L 8081:127.0.0.1:8081 -L 3300:127.0.0.1:3300 -L 9098:127.0.0.1:9098 <router host>`.

**Send requests** to the router, the one URL a client needs:

```bash
curl -s http://127.0.0.1:8081/v1/completions -H 'content-type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","prompt":"hello","max_tokens":16}'
```

**See where each request went.** Envoy logs every request with the node the
router picked, a few seconds after it completes:

```bash
docker logs -f aic-router-envoy-1 2>&1 | grep ' -> '
# 2026-12-02T22:08:21.881Z POST /v1/completions 200 -> 172.30.3.9:8000 69ms
```

The router's own decisions are in `docker logs aic-router-epp-1`. To count
requests per node, read each node's vLLM directly:

```bash
for addr in <node addresses>; do
  printf '%s ' "$addr"
  curl -s "http://$addr:8000/metrics" | awk '/^vllm:request_success_total/ {s += $2} END {print s}'
done
```

**Grafana**: <http://127.0.0.1:3300> (anonymous viewer), with three
dashboards in folder *AIC*:

- *AIC Multi-Node*, the home dashboard: a summary of the router and per-node
  vLLM, LMCache and host panels.
- *AIC llm-d Router*: the router in detail. Traffic and errors at the
  gateway, where the scheduler sent each request and how long it took to
  decide, the router's view of each node's queue and KV-cache use, and how
  much of each prompt it predicted was already cached on the node it chose.
- *AIC Overview*, the single-node dashboard: the same data summed over the
  nodes.

**Prometheus**: <http://127.0.0.1:9098/targets> lists every scrape target;
all should be `UP`. Each node's series carry `node="<inventory name>"`.

**On a serving node** deployed by `nodes.yml`, `aic-node` controls the stack.
It holds the node's whole configuration and runs without ansible:

```bash
sudo aic-node ps                         # LMCache and vLLM containers
sudo aic-node logs --tail 50 vllm-emulator
sudo aic-node down                       # and `up` to start it again
ls /mnt/aic/l2                           # this node's L2 files (aic_data_dir)
```

Router host endpoints, with the variable that sets each port:

| Endpoint | Variable | What |
| --- | --- | --- |
| `:8081` | `aic_router_port` | Envoy: the OpenAI API, routed by llm-d |
| `:3300` | `aic_grafana_port` | Grafana |
| `:9098` | `aic_prometheus_port` | Prometheus |
| `:9095/metrics` | `aic_epp_metrics_port` | llm-d router metrics |
| `:19000` | `aic_envoy_admin_port` | Envoy admin |

## Tear down

```bash
make multi-node-router-down      # the router, when it runs on this host
sudo aic-node down               # on each serving node
make fleet-down                  # the emulated fleet: router and guests; disks are kept
```

On a router elsewhere, run `docker compose down` in its `aic_router_dir`
(default `~/aic-router`).

## Security

Nothing in the deployment authenticates. A serving node publishes vLLM and
its metrics on every interface, and the router's EPP listens on `:9002`,
`:9003` and `:9095` on every interface of the router host (it has no
bind-address option). Firewall them: open a node's ports to the router host
only, and the EPP ports to nothing outside the router host.

## Work in progress

- **GPU serving nodes.** `nodes.yml` deploys only the emulated stack
  (`aic_serving_mode: emulate`). Deploying the GPU `lmcache` + `vllm`
  services is the next stage.
- **No node_exporter on real serving nodes.** The playbooks do not start one,
  so the per-node host panels stay empty unless the node runs its own on
  `:9100`. The fleet's guests do: their image ships one.
- **The fleet's GPU and RDMA are not used for serving.** `make fleet-devices`
  brings both up, but the nodes serve with the emulated forward pass.
- **The router's endpoint list is static.** A node that goes away stays in it
  until `router.yml` runs again.
- **`make multi-node-smoke` and `make multi-node-router-down` need the router
  on this host**: they read its files from `AIC_ROUTER_DIR` here. `router.yml`
  itself deploys to any host, including a serving node.
- **Nodes share no KV cache.** Each node's LMCache keeps to its own tiers; a
  shared L2 or an LMCache coordinator across nodes is not set up.
