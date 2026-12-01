"""Measure client-visible latency and token throughput at a running chat endpoint."""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from itertools import pairwise
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def generate(url, model, prompt, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    started = time.perf_counter()
    arrivals = []
    completion_tokens = None
    finished = False
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    if not finished or completion_tokens is None:
                        raise ValueError("missing finish reason or completion token count")
                    return completion_tokens, arrivals, (time.perf_counter() - started) * 1000
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError(chunk["error"])
                for choice in chunk["choices"]:
                    if choice["delta"].get("content"):
                        arrivals.append((time.perf_counter() - started) * 1000)
                    if choice.get("finish_reason") is not None:
                        finished = True
                if chunk.get("usage"):
                    completion_tokens = chunk["usage"]["completion_tokens"]
    except HTTPError as exc:
        with exc:
            raise ValueError(f"HTTP {exc.code}: {exc.read(512).decode(errors='replace')}") from exc
    raise ValueError("stream ended before [DONE]")


def percentiles(values):
    if not values:
        return None
    values.sort()
    result = {}
    for p in (50, 95):
        index = (len(values) - 1) * p / 100
        low = math.floor(index)
        high = math.ceil(index)
        result[f"p{p}"] = round(values[low] + (values[high] - values[low]) * (index - low), 2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen35")
    parser.add_argument("--prompt", action="append", help="repeat to cycle through prompt lengths")
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rate", type=float, help="target arrivals per second (default: burst)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180, help="socket timeout in seconds")
    args = parser.parse_args()
    for value in (args.requests, args.concurrency, args.max_tokens, args.timeout, args.rate):
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error("request count, concurrency, token cap, timeout and rate must be positive")
    url = args.base_url.rstrip("/") + "/chat/completions"
    prompts = args.prompt or ["하늘은 왜 파란가요?"]
    pending = []
    first_content, intervals, durations = [], [], []
    tokens = 0
    errors = 0
    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        for i in range(args.requests):
            if args.rate:
                time.sleep(max(0, start + i / args.rate - time.perf_counter()))
            pending.append(
                pool.submit(
                    generate,
                    url,
                    args.model,
                    prompts[i % len(prompts)],
                    args.max_tokens,
                    args.timeout,
                )
            )
        for future in pending:
            try:
                count, arrivals, elapsed = future.result()
            except (OSError, HTTPException, ValueError, KeyError) as exc:
                errors += 1
                if errors == 1:
                    print(f"First failed request: {exc}", file=sys.stderr)
                continue
            tokens += count
            durations.append(elapsed)
            if arrivals:
                first_content.append(arrivals[0])
                intervals.extend(b - a for a, b in pairwise(arrivals))
    seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "completed": len(durations),
                "failed": errors,
                "elapsed_seconds": round(seconds, 3),
                "output_tokens": tokens,
                "output_tokens_per_second": round(tokens / seconds, 2),
                "first_content_ms": percentiles(first_content),
                "inter_content_chunk_ms": percentiles(intervals),
                "end_to_end_ms": percentiles(durations),
            },
            indent=2,
        )
    )
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
