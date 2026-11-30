#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""End-to-end check of KV cache served back from the LMCache L1 slab.

Against a running vLLM and LMCache MP server:

  1. send each prompt once, cold, and keep the completion;
  2. send them again, served from vLLM's own prefix cache: the reference for
     how far log-probabilities move when a prefix is not recomputed;
  3. drop vLLM's prefix cache (POST /reset_prefix_cache), so the KV for the
     same prompts can only come from LMCache;
  4. send the prompts again.

It passes when LMCache stored chunks in step 1, served L1 hits in step 4, and
every completion of step 4 is token for token the completion of step 1, with
log-probabilities no further from it than a cached prefix explains. Greedy
decoding makes the completions depend only on the prompt and the KV cache, so
KV bytes that came back wrong, or in the wrong blocks, show up as different
text.

--save writes step 4's completions to a file and --compare checks them
against one. Two runs that differ only in how LMCache moves the chunks
(DRAM, staged, NVMe direct) restore the same bytes into the same blocks and
compute the same tail, so their log-probabilities must agree exactly.

With --expect-direct it also requires that the chunks moved on the NVMe
direct path in both directions (the ``nvme_direct`` counters of the server's
/status), and with --expect-staged that none did.

Standard library only.
"""

import argparse
import json
import random
import sys
import time
import urllib.request


def http(url, payload=None, timeout=1800):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def metric(text, name):
    """Sum of a Prometheus family's samples; 0 if absent."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            rest = line[len(name) :]
            if rest[:1] in ("{", " "):
                total += float(line.rsplit(" ", 1)[1])
    return total


def lmcache_state(lmcache_url):
    text = http(f"{lmcache_url}/metrics")
    status = json.loads(http(f"{lmcache_url}/status"))
    return {
        "l1_hits": metric(text, "lmcache_mp_lookup_hit_l1_keys_total"),
        "l1_chunks": metric(text, "lmcache_mp_l1_write_chunks_total"),
        "direct": status.get("nvme_direct", {}),
    }


def prompts(count, reps, seed):
    """Distinct prompts long enough to span several 256-token chunks."""
    rng = random.Random(seed)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    out = []
    for index in range(count):
        body = " ".join(
            f"Fact {index}.{i}: {rng.choice(words)} {rng.choice(words)} "
            f"{rng.randrange(10**6)} relates to {rng.choice(words)} {rng.randrange(10**6)}."
            for i in range(reps)
        )
        out.append(f"Document {index}. {body}\nQuestion: summarise document {index}.\nAnswer:")
    return out


def complete(vllm_url, model, prompt, max_tokens):
    reply = json.loads(
        http(
            f"{vllm_url}/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "seed": 0,
                "logprobs": 1,
            },
        )
    )
    choice = reply["choices"][0]
    return {
        "text": choice["text"],
        "tokens": choice["logprobs"]["tokens"],
        "logprobs": choice["logprobs"]["token_logprobs"],
        "prompt_tokens": reply["usage"]["prompt_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vllm", default="http://127.0.0.1:8000")
    parser.add_argument("--lmcache", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--reps", type=int, default=24, help="sentences per prompt")
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--settle", type=float, default=5.0, help="seconds to let stores finish")
    parser.add_argument("--save", help="write the LMCache-served completions here")
    parser.add_argument("--compare", help="completions another mode saved, to agree with exactly")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--expect-direct", action="store_true")
    group.add_argument("--expect-staged", action="store_true")
    args = parser.parse_args()

    texts = prompts(args.prompts, args.reps, args.seed)
    start = lmcache_state(args.lmcache)
    print(f"start: L1 {start['l1_chunks']:.0f} chunks written, nvme_direct {start['direct']}")

    print(f"1. {len(texts)} prompts, cold")
    cold = []
    for index, text in enumerate(texts):
        t0 = time.monotonic()
        cold.append(complete(args.vllm, args.model, text, args.max_tokens))
        print(
            f"   prompt {index}: {cold[-1]['prompt_tokens']} tokens in, "
            f"{time.monotonic() - t0:.1f}s, text {cold[-1]['text']!r}"
        )
    time.sleep(args.settle)
    stored = lmcache_state(args.lmcache)
    print(f"   after: L1 {stored['l1_chunks']:.0f} chunks written, nvme_direct {stored['direct']}")

    print("2. the same prompts, KV from vLLM's prefix cache")
    reference = [complete(args.vllm, args.model, text, args.max_tokens) for text in texts]

    print("3. reset vLLM's prefix cache")
    reply = http(f"{args.vllm}/reset_prefix_cache", {})
    if '"success":true' not in reply.replace(" ", ""):
        print(f"   FAIL: reset_prefix_cache said {reply!r}")
        return 1

    print(f"4. the same {len(texts)} prompts, KV from LMCache")
    warm = []
    for index, text in enumerate(texts):
        t0 = time.monotonic()
        warm.append(complete(args.vllm, args.model, text, args.max_tokens))
        print(f"   prompt {index}: {time.monotonic() - t0:.1f}s, text {warm[-1]['text']!r}")
    final = lmcache_state(args.lmcache)
    print(f"   after: L1 hits +{final['l1_hits'] - stored['l1_hits']:.0f}, nvme_direct {final['direct']}")

    ok = True

    def check(name, passed):
        nonlocal ok
        ok &= bool(passed)
        print(f"  {'PASS' if passed else 'FAIL'}: {name}")

    check(
        f"LMCache stored the prompts' KV ({stored['l1_chunks'] - start['l1_chunks']:.0f} chunks)",
        stored["l1_chunks"] > start["l1_chunks"],
    )
    check("the second pass was served from LMCache L1", final["l1_hits"] > stored["l1_hits"])
    same_tokens = all(c["tokens"] == w["tokens"] for c, w in zip(cold, warm))
    check("every completion is token for token the cold one", same_tokens)

    def drift(left, right):
        return max(
            (abs(a - b) for c, w in zip(left, right) for a, b in zip(c["logprobs"], w["logprobs"])),
            default=0.0,
        )

    allowed = max(1e-2, 2 * drift(cold, reference))
    check(
        f"token log-probabilities within {allowed:.2e} of the cold ones ({drift(cold, warm):.2e}; "
        f"vLLM's own prefix cache moves them {drift(cold, reference):.2e})",
        drift(cold, warm) <= allowed,
    )
    if args.save:
        with open(args.save, "w") as out:
            json.dump(warm, out)
    if args.compare:
        with open(args.compare) as saved:
            other = json.load(saved)
        check(
            f"completions and log-probabilities are those of {args.compare} "
            f"(largest difference {drift(other, warm):.2e})",
            [w["tokens"] for w in warm] == [o["tokens"] for o in other] and drift(other, warm) < 1e-6,
        )

    def moved(state, key):
        return state["direct"].get(key, 0) - start["direct"].get(key, 0)

    chunks = moved(final, "chunks")
    if args.expect_direct:
        check(
            f"chunks were stored on the NVMe direct path ({moved(stored, 'chunks')})",
            moved(stored, "chunks") > 0,
        )
        check(
            f"chunks were retrieved on the NVMe direct path ({chunks - moved(stored, 'chunks')})",
            chunks > moved(stored, "chunks"),
        )
        check(
            f"none fell back to staging ({moved(final, 'staged_chunks')})",
            moved(final, "staged_chunks") == 0,
        )
        if chunks:
            print(
                f"  direct path: {chunks} chunks, {moved(final, 'bytes')} bytes, "
                f"{moved(final, 'requests')} requests, {moved(final, 'ranges')} ranges"
            )
    elif args.expect_staged:
        check(f"no chunk used the NVMe direct path ({chunks})", chunks == 0)

    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
