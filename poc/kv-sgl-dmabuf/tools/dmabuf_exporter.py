#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prometheus exporter for the dma-bufs of a system, and the KV cache in them.

Serves what dmabuf_inspect.py finds as metrics, so that a running stack's KV
cache can be watched over time: how many dma-bufs there are and what backs
them, each named buffer's size, holders and attachments, where the buffers
lie in the GPU's VRAM, and the traffic on the NVMe devices they are
registered with.

    sudo dmabuf_exporter.py [--port 9105] [--phys-interval 20] [--samples 256]

Every scrape reads debugfs and /proc afresh, which is cheap. The physical
layout is costlier (each buffer is mapped and sampled under bpftrace), so it
is refreshed in the background every --phys-interval seconds and served from
the last scan; 0 turns it off.

Metrics (all gauges unless named _total):

  dmabuf_buffers{exporter,backing}            number of dma-bufs
  dmabuf_bytes{exporter,backing}              their total size
  dmabuf_buffer_bytes{name,ino,...}           one buffer's size
  dmabuf_buffer_holder_fds{name,ino,comm}     fds a process holds for it
  dmabuf_buffer_attached_devices{name,ino}    devices attached to it
  dmabuf_buffer_attached{name,ino,device}     1 for each attached device
  dmabuf_buffer_extents{name,ino}             physical extents found
  dmabuf_buffer_in_vram_bytes{name,ino}       sampled bytes found in a GPU BAR
  dmabuf_buffer_in_system_ram_bytes{name,ino} and in system RAM
  dmabuf_vram_bin_bytes{device,bin,start_gib,owner}
                                              dma-buf bytes in each 256 MiB
                                              of a GPU's BAR, by owner: the
                                              map of VRAM
  dmabuf_phys_scan_seconds, dmabuf_phys_scan_age_seconds
  gpu_vram_used_bytes{device}, gpu_vram_total_bytes{device}
  nvme_read_bytes_total{device,model} and _written_, nvme_read_ios_total and
  nvme_write_ios_total                        from /sys/block/*/stat

A buffer named ``vllm-kv-N`` also gets ``kv_segment="N"``, and its owner in
the VRAM map is ``vllm-kv``.

Standard library only; --phys-interval needs bpftrace. Run as root.
"""

import argparse
import glob
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmabuf_inspect  # noqa: E402

BIN_BYTES = 256 << 20
_BAR = re.compile(r"BAR (\d+) of (?:GPU )?(\S+) \+ (0x[0-9a-f]+)")


def label(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


class Metrics:
    def __init__(self):
        self.lines = []
        self.seen = set()

    def add(self, name, value, help_text, kind="gauge", **labels):
        if name not in self.seen:
            self.seen.add(name)
            self.lines.append(f"# HELP {name} {help_text}")
            self.lines.append(f"# TYPE {name} {kind}")
        text = ",".join(f'{key}="{label(val)}"' for key, val in labels.items())
        self.lines.append(f"{name}{{{text}}} {value}" if text else f"{name} {value}")

    def render(self):
        return "\n".join(self.lines) + "\n"


def buffer_labels(buffer):
    labels = {
        "name": buffer["name"] or f"ino-{buffer['ino']}",
        "ino": buffer["ino"],
        "exporter": buffer["exporter"],
        "backing": buffer["class"],
    }
    match = re.fullmatch(r"vllm-kv-(\d+)", buffer["name"])
    if match:
        labels["kv_segment"] = match.group(1)
    return labels


def owner_of(buffer):
    name = buffer["name"]
    return "vllm-kv" if name.startswith("vllm-kv-") else (name or "unnamed")


class PhysScanner(threading.Thread):
    """Refreshes the physical layout in the background."""

    def __init__(self, interval, samples):
        super().__init__(daemon=True)
        self.interval, self.samples = interval, samples
        self.lock = threading.Lock()
        self.by_ino = {}
        self.finished = 0.0
        self.took = 0.0

    def run(self):
        while True:
            began = time.monotonic()
            try:
                buffers = dmabuf_inspect.collect(phys=True, samples=self.samples)
                with self.lock:
                    self.by_ino = {b["ino"]: b for b in buffers}
                    self.finished = time.time()
                    self.took = time.monotonic() - began
            except Exception as error:  # keep serving the last scan
                print(f"physical scan failed: {error}", file=sys.stderr, flush=True)
            time.sleep(max(1.0, self.interval - (time.monotonic() - began)))


def collect(scanner):
    out = Metrics()
    buffers = dmabuf_inspect.collect()
    with scanner.lock if scanner else threading.Lock():
        scanned = dict(scanner.by_ino) if scanner else {}
        finished, took = (scanner.finished, scanner.took) if scanner else (0.0, 0.0)

    totals = {}
    bins = {}
    for buffer in buffers:
        before = scanned.get(buffer["ino"])
        if before and before["size"] == buffer["size"]:
            # The scan knows where it is, which may settle what backs it.
            buffer["class"] = before["class"]
            buffer["extents"] = before.get("extents", [])
        key = (buffer["exporter"], buffer["class"])
        count, size = totals.get(key, (0, 0))
        totals[key] = (count + 1, size + buffer["size"])

        labels = buffer_labels(buffer)
        ident = {"name": labels["name"], "ino": labels["ino"]}
        out.add("dmabuf_buffer_bytes", buffer["size"], "Size of one dma-buf.", **labels)
        fds = {}
        for holder in buffer["holders"]:
            fds[holder["comm"]] = fds.get(holder["comm"], 0) + 1
        for comm, number in fds.items():
            out.add("dmabuf_buffer_holder_fds", number, "File descriptors a process holds for a dma-buf.", **ident, comm=comm)
        attached = buffer["attached"] or []
        out.add("dmabuf_buffer_attached_devices", len(attached), "Devices attached to a dma-buf.", **ident)
        for device in attached:
            out.add("dmabuf_buffer_attached", 1, "A device attached to a dma-buf.", **ident, device=device)

        extents = buffer.get("extents")
        if extents is None:
            continue
        out.add("dmabuf_buffer_extents", len(extents), "Physical extents found under a dma-buf.", **ident)
        in_vram = in_ram = 0
        for extent in extents:
            match = _BAR.match(extent["where"])
            if not match:
                in_ram += extent["length"]
                continue
            in_vram += extent["length"]
            device, offset, left = f"{match.group(2)}/bar{match.group(1)}", int(match.group(3), 16), extent["length"]
            while left > 0:
                index = offset // BIN_BYTES
                part = min(left, (index + 1) * BIN_BYTES - offset)
                bin_key = (device, index, owner_of(buffer))
                bins[bin_key] = bins.get(bin_key, 0) + part
                offset, left = offset + part, left - part
        out.add("dmabuf_buffer_in_vram_bytes", in_vram, "Sampled bytes of a dma-buf found in a GPU BAR.", **ident)
        out.add("dmabuf_buffer_in_system_ram_bytes", in_ram, "Sampled bytes of a dma-buf found in system RAM.", **ident)

    for (exporter, backing), (count, size) in totals.items():
        out.add("dmabuf_buffers", count, "Number of dma-bufs.", exporter=exporter, backing=backing)
        out.add("dmabuf_bytes", size, "Total size of dma-bufs.", exporter=exporter, backing=backing)
    for (device, index, owner), size in sorted(bins.items()):
        out.add(
            "dmabuf_vram_bin_bytes",
            size,
            "dma-buf bytes found in each 256 MiB of a GPU BAR.",
            device=device,
            bin=f"{index:03d}",
            start_gib=f"{index * BIN_BYTES / (1 << 30):.2f}",
            owner=owner,
        )
    if scanner:
        out.add("dmabuf_phys_scan_seconds", f"{took:.3f}", "How long the last physical scan took.")
        age = time.time() - finished if finished else -1
        out.add("dmabuf_phys_scan_age_seconds", f"{age:.1f}", "Time since the last physical scan finished; -1 before the first.")

    for device in glob.glob("/sys/class/drm/card*/device"):
        used = dmabuf_inspect.read(f"{device}/mem_info_vram_used")
        total = dmabuf_inspect.read(f"{device}/mem_info_vram_total")
        if used and total:
            bdf = os.path.basename(os.path.realpath(device))
            out.add("gpu_vram_used_bytes", used.strip(), "VRAM in use, from the driver.", device=bdf)
            out.add("gpu_vram_total_bytes", total.strip(), "VRAM of the GPU.", device=bdf)

    for block in glob.glob("/sys/block/nvme*n*"):
        fields = (dmabuf_inspect.read(f"{block}/stat") or "").split()
        if len(fields) < 7:
            continue
        ids = {"device": os.path.basename(block), "model": (dmabuf_inspect.read(f"{block}/device/model") or "").strip()}
        out.add("nvme_read_ios_total", fields[0], "Read commands completed.", "counter", **ids)
        out.add("nvme_read_bytes_total", int(fields[2]) * 512, "Bytes read.", "counter", **ids)
        out.add("nvme_write_ios_total", fields[4], "Write commands completed.", "counter", **ids)
        out.add("nvme_written_bytes_total", int(fields[6]) * 512, "Bytes written.", "counter", **ids)
    return out.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=9105)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--phys-interval", type=float, default=20, help="seconds between physical scans; 0 for none")
    parser.add_argument("--samples", type=int, default=256, help="pages sampled per buffer in a physical scan")
    args = parser.parse_args()

    scanner = None
    if args.phys_interval > 0:
        scanner = PhysScanner(args.phys_interval, args.samples)
        scanner.start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] != "/metrics":
                self.send_error(404)
                return
            try:
                body = collect(scanner).encode()
            except Exception as error:
                self.send_error(500, str(error))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    print(f"serving dma-buf metrics on {args.bind}:{args.port}/metrics", flush=True)
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
