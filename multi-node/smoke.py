#!/usr/bin/env python3
"""Functional check of a multi-node AIC deployment, through the llm-d router.

    smoke.py --router http://127.0.0.1:8081 --endpoints <router dir>/epp/endpoints.yaml

Reads every node's own /metrics before and after each phase, so the
per-node counts are exact rather than as of Prometheus's last scrape.

  1. reachability  every node answers /v1/models directly, and the router
                   answers it too.
  2. spread        varied prompts, sent concurrently, land on every node.
  3. affinity      prompts sharing a long prefix are kept on one node by the
                   router's prefix-cache scorer.
  4. kv cache      on every node, a prompt evicted from vLLM's KV cache comes
                   back from that node's own LMCache.

The emulated forward pass emits filler tokens, so completions are checked by
token count, never by text.  Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import time
import urllib.request

LMCACHE_METRICS_PORT = 9091


def http(url: str, body: dict | None = None, timeout: float = 120) -> bytes:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def read_endpoints(path: str) -> list[dict]:
    # The router's endpoints file, which router.yml renders in a fixed shape;
    # parsed by hand so this script needs nothing beyond the stdlib.
    nodes, cur = [], None
    for line in open(path):
        m = re.match(r"\s*- name: (\S+)", line)
        if m:
            cur = {"name": m.group(1)}
            nodes.append(cur)
            continue
        m = re.match(r"\s*(address|port): \"?([^\"\s]+)", line)
        if m and cur is not None and m.group(1) not in cur:
            cur[m.group(1)] = m.group(2)
    return nodes


def scrape(url: str) -> dict[str, float]:
    """Sum every sample of each metric name (labels dropped)."""
    out: dict[str, float] = {}
    for line in http(url, timeout=20).decode().splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)", line)
        if m:
            try:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
            except ValueError:
                pass
    return out


def snapshot(nodes: list[dict]) -> dict[str, dict[str, float]]:
    snap = {}
    for n in nodes:
        vllm = scrape(f"http://{n['address']}:{n['port']}/metrics")
        snap[n["name"]] = {
            "requests": vllm.get("vllm:request_success_total", 0.0),
            "prefix_hits": vllm.get("vllm:prefix_cache_hits_total", 0.0),
        }
    return snap


def delta(after, before, key):
    return {n: after[n].get(key, 0.0) - before[n].get(key, 0.0) for n in after}


def complete(router: str, model: str, prompt: str, max_tokens: int) -> int:
    resp = json.loads(http(f"{router}/v1/completions",
                           {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                            "ignore_eos": True}))
    return resp["usage"]["completion_tokens"]


def run_requests(router, model, prompts, max_tokens, concurrency):
    with cf.ThreadPoolExecutor(concurrency) as pool:
        got = list(pool.map(lambda p: complete(router, model, p, max_tokens), prompts))
    bad = [g for g in got if g != max_tokens]
    return len(got) - len(bad), bad


def show(title, counts):
    print(f"  {title}")
    width = max(counts.values() or [1]) or 1
    for name, c in counts.items():
        print(f"    {name:<10} {int(c):>5}  {'#' * round(30 * c / width)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--router", default="http://127.0.0.1:8081")
    ap.add_argument("--endpoints", required=True, help="the router's epp/endpoints.yaml")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--spread-requests", type=int, default=0,
                    help="default: 12 per node")
    ap.add_argument("--affinity-requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args()

    nodes = read_endpoints(args.endpoints)
    if not nodes:
        print(f"no endpoints in {args.endpoints}", file=sys.stderr)
        return 1
    failures = []

    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            failures.append(msg)

    print(f"== 1. reachability ({len(nodes)} nodes)")
    for n in nodes:
        try:
            models = json.loads(http(f"http://{n['address']}:{n['port']}/v1/models", timeout=10))
            ok = any(m["id"] == args.model for m in models["data"])
        except OSError as e:
            ok = False
            print(f"    {n['name']}: {e}")
        check(ok, f"{n['name']} ({n['address']}) serves {args.model}")
    try:
        models = json.loads(http(f"{args.router}/v1/models", timeout=10))
        check(any(m["id"] == args.model for m in models["data"]), f"router {args.router} answers")
    except OSError as e:
        check(False, f"router {args.router} answers ({e})")
    if failures:
        return 1

    rng = random.Random(0)
    words = "cache tier vector kernel router node prefix token memory storage".split()

    print("\n== 2. spread: varied prompts, sent concurrently")
    n_spread = args.spread_requests or 12 * len(nodes)
    prompts = [f"Request {i}: " + " ".join(rng.choice(words) for _ in range(rng.randint(20, 200)))
               for i in range(n_spread)]
    before = snapshot(nodes)
    ok_count, bad = run_requests(args.router, args.model, prompts, args.max_tokens, len(nodes))
    spread = delta(snapshot(nodes), before, "requests")
    show(f"requests served per node ({n_spread} sent):", spread)
    check(ok_count == n_spread, f"{ok_count}/{n_spread} completions returned {args.max_tokens} tokens")
    check(sum(spread.values()) == n_spread, f"the nodes count {int(sum(spread.values()))} requests served")
    idle = [n for n, c in spread.items() if c == 0]
    check(not idle, "every node served requests" + (f" (idle: {', '.join(idle)})" if idle else ""))

    print("\n== 3. affinity: one long shared prefix, sent one at a time")
    prefix = "You are a storage engineer. " + " ".join(rng.choice(words) for _ in range(1200))
    prompts = [f"{prefix}\nQuestion {i}: which tier?" for i in range(args.affinity_requests)]
    before = snapshot(nodes)
    ok_count, bad = run_requests(args.router, args.model, prompts, args.max_tokens, 1)
    after = snapshot(nodes)
    aff = delta(after, before, "requests")
    hits = delta(after, before, "prefix_hits")
    show(f"requests served per node ({args.affinity_requests} sent):", aff)
    top_node, top = max(aff.items(), key=lambda kv: kv[1])
    check(ok_count == args.affinity_requests,
          f"{ok_count}/{args.affinity_requests} completions returned {args.max_tokens} tokens")
    check(top >= 0.75 * args.affinity_requests,
          f"{int(top)}/{args.affinity_requests} went to one node ({top_node})")
    check(hits[top_node] > 0, f"{top_node}'s vLLM prefix cache hit {int(hits[top_node])} tokens")

    print("\n== 4. kv cache: each node's own LMCache serves evicted KV back")
    # Straight to each node, not through the router: this is about the node.
    # An anchor prompt (~900 tokens), then four ~1800-token prompts: twice
    # the ~3.6K tokens of KV the node's vLLM holds, so the anchor is evicted.
    # Asked again, vLLM's own prefix cache must miss it and LMCache (vLLM's
    # "external" prefix cache) must supply its full 256-token chunks.
    def evict_and_recall(n):
        base = f"http://{n['address']}:{n['port']}"
        def ask(tag, length):
            prompt = f"{n['name']}-{tag} " + " ".join(
                random.Random(f"{n['name']}-{tag}").choice(words) for _ in range(length))
            complete(base, args.model, prompt, args.max_tokens)
        def counters():
            m = scrape(f"{base}/metrics")
            return (m.get("vllm:prefix_cache_hits_total", 0.0),
                    m.get("vllm:external_prefix_cache_hits_total", 0.0))
        ask("anchor", 900)
        for i in range(4):
            ask(f"flood-{i}", 1800)
        # Reading the anchor back from L2 stages it through L1.  The flood
        # leaves this small L1 full until LMCache's eviction loop brings it
        # under its 0.8 watermark; ask before that and the staging allocation
        # fails, and vLLM silently recomputes instead.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            lmc = scrape(f"http://{n['address']}:{LMCACHE_METRICS_PORT}/metrics")
            if lmc.get("lmcache_mp_l1_usage_ratio", 0.0) < 0.8:
                break
            time.sleep(0.5)
        before = counters()
        ask("anchor", 900)
        after = counters()
        lmc = scrape(f"http://{n['address']}:{LMCACHE_METRICS_PORT}/metrics")
        return (after[0] - before[0], after[1] - before[1],
                lmc.get("lmcache_mp_l1_memory_usage_bytes", 0.0),
                lmc.get("lmcache_mp_l2_usage_bytes", 0.0))
    with cf.ThreadPoolExecutor(len(nodes)) as pool:
        recall = dict(zip([n["name"] for n in nodes], pool.map(evict_and_recall, nodes)))
    print(f"    {'node':<10} {'vLLM hit':>9} {'LMCache hit':>12} {'L1 MiB':>8} {'L2 MiB':>8}   (tokens of the re-asked prompt)")
    for name, (local, ext, l1, l2) in recall.items():
        print(f"    {name:<10} {int(local):>9} {int(ext):>12} {l1 / 2**20:>8.0f} {l2 / 2**20:>8.0f}")
    still = [name for name, r in recall.items() if r[0] > 0]
    missed = [name for name, r in recall.items() if r[1] < 512]
    check(not still, "the anchor was evicted from every node's vLLM"
          + (f" (still cached on: {', '.join(still)})" if still else ""))
    check(not missed, "every node served the anchor back from its own LMCache"
          + (f" (under 512 tokens on: {', '.join(missed)})" if missed else ""))

    print(f"\n{'PASSED' if not failures else 'FAILED'}: {len(failures)} failed check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
