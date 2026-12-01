#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""KV cache round trip through vLLM's OffloadingConnector, and its timing.

Against a running vLLM whose KV connector offloads blocks (to NVMe with
``kv_nvme_offload``, or to host memory with vLLM's own CPUOffloadingSpec):

  1. send each prompt once, cold, so its KV is offloaded;
  2. send them again from vLLM's own prefix cache: the reference, and the
     latency floor of a request that loads nothing;
  3. several rounds of: drop vLLM's prefix cache (the offloaded copy stays),
     send each prompt again.

--concurrency sends each pass's prompts side by side. Their sequences then
take KV blocks turn about, so that a sequence's blocks are scattered through
the cache instead of lying in a row, as they come to be in a server that has
been running for a while.

It passes when blocks were stored and loaded (vLLM's kv_offload counters),
and every completion of step 3 is token for token the cold one. --save and
--compare check one medium's log-probabilities against another's, which
must agree exactly when the same bytes come back to the same blocks.

Standard library only.
"""

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stack"))
from kv_direct_test import http, metric, prompts  # noqa: E402


def ask(url, model, prompt, max_tokens):
    t0 = time.monotonic()
    reply = json.loads(
        http(
            f"{url}/v1/completions",
            {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "seed": 0, "logprobs": 1},
        )
    )
    choice = reply["choices"][0]
    return {
        "seconds": time.monotonic() - t0,
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "tokens": choice["logprobs"]["tokens"],
        "logprobs": choice["logprobs"]["token_logprobs"],
    }


def counters(url):
    text = http(f"{url}/metrics")
    names = ("store_bytes", "store_time", "load_bytes", "load_time")
    return {name: metric(text, f"vllm:kv_offload_{name}_total") or metric(text, f"vllm:kv_offload_{name}") for name in names}


def settle(url, quiet_s=3, limit_s=120):
    """Wait until nothing new has been stored for quiet_s."""
    deadline = time.monotonic() + limit_s
    last, since = None, time.monotonic()
    while time.monotonic() < deadline:
        now = counters(url)["store_bytes"]
        if now != last:
            last, since = now, time.monotonic()
        elif time.monotonic() - since >= quiet_s:
            return
        time.sleep(0.5)


def drift(left, right):
    return max((abs(a - b) for l, r in zip(left, right) for a, b in zip(l["logprobs"], r["logprobs"])), default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vllm", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--reps", type=int, default=130, help="sentences per prompt")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=1, help="prompts sent at once in each pass")
    parser.add_argument("--save", help="write the summary and the last round's completions here")
    parser.add_argument("--compare", help="a summary another medium saved, to agree with exactly")
    args = parser.parse_args()

    texts = prompts(args.prompts, args.reps, args.seed)
    pool = ThreadPoolExecutor(args.concurrency)

    def one_pass():
        return list(pool.map(lambda text: ask(args.vllm, args.model, text, args.max_tokens), texts))

    start = counters(args.vllm)
    cold = one_pass()
    settle(args.vllm)
    stored = counters(args.vllm)
    reference = one_pass()

    rounds = []
    for _ in range(args.rounds):
        reply = http(f"{args.vllm}/reset_prefix_cache", {})
        if '"success":true' not in reply.replace(" ", ""):
            print(f"FAIL: reset_prefix_cache said {reply!r}")
            return 1
        rounds.append(one_pass())
    final = counters(args.vllm)

    ok = True

    def check(name, passed):
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")

    stored_bytes = stored["store_bytes"] - start["store_bytes"]
    loaded_bytes = final["load_bytes"] - stored["load_bytes"]
    check(f"KV was offloaded ({stored_bytes / 1e6:.1f} MB stored)", stored_bytes > 0)
    check(f"KV came back from the offloaded copy ({loaded_bytes / 1e6:.1f} MB loaded)", loaded_bytes > 0)
    same = all(r["tokens"] == c["tokens"] for one in rounds for r, c in zip(one, cold))
    if args.concurrency == 1:
        check("every completion is token for token the cold one", same)
    else:
        # Batched with different neighbours, a completion is not reproducible
        # to the token, with or without offloading: check the bytes with the
        # worker's "verify" option instead.
        print(f"  note: completions {'match' if same else 'differ from'} the cold ones token for token (not required with --concurrency)")
    allowed = max(1e-2, 2 * drift(cold, reference))
    worst = max(drift(cold, one) for one in rounds)
    check(
        f"token log-probabilities within {allowed:.2e} of the cold ones ({worst:.2e}; "
        f"vLLM's own prefix cache moves them {drift(cold, reference):.2e})",
        worst <= allowed,
    )
    if args.compare:
        with open(args.compare) as saved:
            other = json.load(saved)["completions"]
        check(
            f"completions and log-probabilities are those of {args.compare} "
            f"(largest difference {drift(other, rounds[-1]):.2e})",
            [r["tokens"] for r in rounds[-1]] == [o["tokens"] for o in other] and drift(other, rounds[-1]) < 1e-6,
        )

    warm = [r["seconds"] for one in rounds for r in one]
    floor_s = statistics.median(r["seconds"] for r in reference)
    per_prompt = loaded_bytes / (args.rounds * args.prompts)
    load_time = final["load_time"] - stored["load_time"]
    store_time = stored["store_time"] - start["store_time"]
    summary = {
        "prompt_tokens_mean": statistics.mean(c["prompt_tokens"] for c in cold),
        "kv_bytes_loaded_per_prompt": per_prompt,
        "floor_s_median": floor_s,
        "warm_s_median": statistics.median(warm),
        "warm_s_p90": sorted(warm)[int(len(warm) * 0.9)],
        "load_s": statistics.median(warm) - floor_s,
        "load_gb_per_s": per_prompt / (statistics.median(warm) - floor_s) / 1e9 if statistics.median(warm) > floor_s else None,
        "worker_load_gb_per_s": loaded_bytes / load_time / 1e9 if load_time else None,
        "worker_store_gb_per_s": stored_bytes / store_time / 1e9 if store_time else None,
    }
    print(json.dumps(summary, indent=1))
    if args.save:
        with open(args.save, "w") as out:
            json.dump({**summary, "completions": rounds[-1]}, out)
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
