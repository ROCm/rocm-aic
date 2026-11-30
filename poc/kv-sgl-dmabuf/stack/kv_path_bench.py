#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Time KV cache coming back from NVMe, for comparing LMCache load paths.

Against a running vLLM and LMCache MP server:

  1. send each prompt once, cold, so its KV is stored;
  2. send them again from vLLM's own prefix cache: the floor, a request that
     loads nothing;
  3. several rounds of: drop vLLM's prefix cache, send each prompt again.
     Every such request has to bring the prompt's KV back through LMCache.

A request asks for one token, so its latency is the load plus a short tail of
compute; the floor measures the tail. The load rate is the KV bytes LMCache
served over the latency above the floor.

Run once per path with the same arguments and compare the JSON summaries
(--save). The completions' log-probabilities are saved too: paths that
restore the same bytes agree exactly.

Standard library only.
"""

import argparse
import json
import statistics
import sys
import time

from kv_direct_test import http, lmcache_state, metric, prompts


def ask(vllm_url, model, prompt):
    t0 = time.monotonic()
    reply = json.loads(
        http(
            f"{vllm_url}/v1/completions",
            {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "seed": 0, "logprobs": 1},
        )
    )
    elapsed = time.monotonic() - t0
    usage = reply["usage"]
    details = usage.get("prompt_tokens_details") or {}
    return {
        "seconds": elapsed,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": details.get("cached_tokens"),
        "logprob": reply["choices"][0]["logprobs"]["token_logprobs"][0],
        "token": reply["choices"][0]["logprobs"]["tokens"][0],
    }


def counters(lmcache_url):
    text = http(f"{lmcache_url}/metrics")
    state = lmcache_state(lmcache_url)
    names = (
        "lmcache_mp_lookup_hit_l1_tokens_total",
        "lmcache_mp_lookup_hit_l2_tokens_total",
        "lmcache_mp_l1_write_chunks_total",
        "lmcache_mp_l1_read_chunks_total",
    )
    out = {name.removeprefix("lmcache_mp_").removesuffix("_total"): metric(text, name) for name in names}
    out["nvme_direct"] = state["direct"]
    return out


def settle(lmcache_url, quiet_s, limit_s):
    """Wait until LMCache has written nothing new for quiet_s."""
    deadline = time.monotonic() + limit_s
    last, since = None, time.monotonic()
    while time.monotonic() < deadline:
        now = counters(lmcache_url)["l1_write_chunks"]
        if now != last:
            last, since = now, time.monotonic()
        elif time.monotonic() - since >= quiet_s:
            return
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vllm", default="http://127.0.0.1:8000")
    parser.add_argument("--lmcache", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--reps", type=int, default=130, help="sentences per prompt")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-tokens", type=int, default=256, help="LMCache chunk size")
    parser.add_argument("--kv-bytes-per-token", type=int, required=True, help="layers x 2 x KV heads x head size x bytes per value")
    parser.add_argument("--drop-caches", action="store_true", help="drop the page cache before each round (needs root)")
    parser.add_argument("--save", help="write the summary here as JSON")
    args = parser.parse_args()

    texts = prompts(args.prompts, args.reps, args.seed)
    before = counters(args.lmcache)

    cold = [ask(args.vllm, args.model, text) for text in texts]
    settle(args.lmcache, quiet_s=5, limit_s=300)
    stored = counters(args.lmcache)
    floor = [ask(args.vllm, args.model, text) for text in texts]

    rounds = []
    for _ in range(args.rounds):
        reply = http(f"{args.vllm}/reset_prefix_cache", {})
        if '"success":true' not in reply.replace(" ", ""):
            print(f"FAIL: reset_prefix_cache said {reply!r}")
            return 1
        if args.drop_caches:
            with open("/proc/sys/vm/drop_caches", "w") as knob:
                knob.write("3\n")
        rounds.append([ask(args.vllm, args.model, text) for text in texts])
    after = counters(args.lmcache)

    tokens = [c["prompt_tokens"] for c in cold]
    served_tokens = [t // args.chunk_tokens * args.chunk_tokens for t in tokens]
    served_bytes = statistics.mean(served_tokens) * args.kv_bytes_per_token
    warm = [r["seconds"] for one in rounds for r in one]
    floor_s = statistics.median(f["seconds"] for f in floor)
    warm_s = statistics.median(warm)
    load_s = warm_s - floor_s
    same = all(r["token"] == c["token"] for one in rounds for r, c in zip(one, cold))

    summary = {
        "label": args.label,
        "prompts": args.prompts,
        "rounds": args.rounds,
        "prompt_tokens_mean": statistics.mean(tokens),
        "kv_bytes_served_per_prompt": served_bytes,
        "cold_s_median": statistics.median(c["seconds"] for c in cold),
        "floor_s_median": floor_s,
        "warm_s_median": warm_s,
        "warm_s_p90": sorted(warm)[int(len(warm) * 0.9)],
        "warm_s_min": min(warm),
        "load_s": load_s,
        "load_gb_per_s": served_bytes / load_s / 1e9 if load_s > 0 else None,
        "tokens_match_cold": same,
        "cached_tokens_warm": rounds[-1][0]["cached_tokens"],
        "counters_stored": {k: stored[k] - before[k] for k in before if k != "nvme_direct"},
        "counters_loaded": {k: after[k] - stored[k] for k in before if k != "nvme_direct"},
        "nvme_direct": after["nvme_direct"],
        "logprobs": [r["logprob"] for r in rounds[-1]],
    }
    if args.save:
        with open(args.save, "w") as out:
            json.dump(summary, out, indent=1)
    shown = {k: v for k, v in summary.items() if k != "logprobs"}
    print(json.dumps(shown, indent=1))
    print("ALL PASS" if same else "FAILED: a warm completion differs from the cold one")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
