"""Replay recorded Pi chat requests on loopback and measure client-observed token arrivals."""

import argparse
import array
import gzip
import hashlib
import json
import math
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def token_hash(ids):
    packed = array.array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed.tobytes()).hexdigest()


def percentiles(values):
    values = sorted(values)
    if not values:
        return {}

    def at(q):
        i = (len(values) - 1) * q
        return round(values[int(i)] + (i % 1) * (values[math.ceil(i)] - values[int(i)]), 3)

    return {"p50": at(0.5), "p95": at(0.95), "p99": at(0.99)}


def load_sessions(directory):
    sessions = []
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            session = json.load(f)
        turns = []
        for index, payload in enumerate(session["payloads"]):
            wire = json.dumps({**payload, "return_token_ids": True}, separators=(",", ":")).encode()
            turns.append((f"{session['id']}/{index + 1}", wire))
        if not turns:
            raise ValueError(f"empty Pi session: {path}")
        sessions.append(turns)
    if not sessions:
        raise ValueError("no captured Pi sessions")
    return sessions


def send(url, case):
    key, wire = case
    req = Request(url, wire, {"Content-Type": "application/json"})
    row = {"turn": key, "status": None, "events": []}
    usage, prompt_ids, done = None, None, False
    out = []
    start = time.perf_counter()
    row["start"] = start
    try:
        with urlopen(req, timeout=180) as response:
            row["status"] = response.status
            for line in response:
                received = time.perf_counter()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    error = chunk["error"]
                    if not isinstance(error, dict):
                        error = {"message": str(error)}
                    row["stream_error"] = error
                    raise ValueError(error.get("message", str(error)))
                if chunk.get("prompt_token_ids") is not None:
                    prompt_ids = chunk["prompt_token_ids"]
                for choice in chunk["choices"]:
                    ids = choice.get("token_ids") or []
                    if ids:
                        row["events"].append([round((received - start) * 1000, 4), len(ids)])
                        out.extend(ids)
                    if choice.get("finish_reason"):
                        row["finish"] = choice["finish_reason"]
                usage = chunk.get("usage") or usage
        if not done or not usage or not row.get("finish"):
            raise ValueError("incomplete SSE response")
        if prompt_ids is None or len(prompt_ids) != usage["prompt_tokens"]:
            raise ValueError("prompt token accounting mismatch")
        if not out or len(out) != usage["completion_tokens"]:
            raise ValueError(
                f"streamed {len(out)} IDs but usage reports {usage['completion_tokens']}"
            )
        row.update(
            input_tokens=len(prompt_ids),
            output_tokens=len(out),
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            input_sha256=token_hash(prompt_ids),
            output_sha256=token_hash(out),
        )
    except HTTPError as exc:
        row["status"] = exc.code
        with exc:
            row["error"] = exc.read(1000).decode(errors="replace")
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        row["error"] = str(exc)
    row["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
    return row


def run_profile(url, sessions, profile):
    first_and_last = [turn for seq in sessions for turn in (seq[0], seq[-1])]
    mixed = [s[i] for i in range(max(map(len, sessions))) for s in sessions if i < len(s)]
    if profile == "burst96":
        cases = [mixed[i % len(mixed)] for i in range(96)]
        barrier = threading.Barrier(len(cases) + 1, timeout=30)

        def simultaneous(case):
            barrier.wait()
            return send(url, case)

        with ThreadPoolExecutor(len(cases)) as pool:
            jobs = [pool.submit(simultaneous, case) for case in cases]
            start = time.perf_counter()
            barrier.wait()
            rows = [job.result() for job in jobs]
    else:

        def play(sequence):
            return [send(url, case) for case in sequence]

        start = time.perf_counter()
        if profile == "serial":
            rows = play(first_and_last)
        else:
            with ThreadPoolExecutor(4) as pool:
                rows = [row for seq in pool.map(play, sessions) for row in seq]
    # End when the last response was consumed, excluding executor shutdown and aggregation.
    end = max(r["start"] + r["duration_ms"] / 1000 for r in rows)
    for row in rows:
        row["dispatch_ms"] = round((row.pop("start") - start) * 1000, 3)
    return rows, end - start


def summarize(rows, seconds):
    ok = [r for r in rows if "error" not in r]
    itls = []
    for r in ok:
        prev = None
        for ms, count in r["events"]:
            if prev is not None:
                itls.append(ms - prev)
            itls.extend([0.0] * (count - 1))
            prev = ms
    output = sum(r["output_tokens"] for r in ok)
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    sse_errors = Counter(str(r["stream_error"].get("code")) for r in rows if "stream_error" in r)
    return {
        "requests": len(rows),
        "completed": len(ok),
        "status_counts": dict(Counter(str(r["status"]) for r in rows)),
        "stream_error_counts": dict(sse_errors),
        "other_failures": sum(
            "error" in r
            and r["status"] not in (429, 503)
            and str(r.get("stream_error", {}).get("code")) not in ("429", "503")
            for r in rows
        ),
        "seconds": round(seconds, 4),
        "output_tokens": output,
        "output_tok_s": round(output / seconds, 2),
        "input_tokens": sum(r["input_tokens"] for r in ok),
        "cached_tokens": sum(cached) if cached else None,
        "ttft_ms": percentiles(r["events"][0][0] for r in ok),
        "itl_ms": percentiles(itls),
        "itl_samples": len(itls),
        "itl_mean_ms": round(statistics.mean(itls), 3) if itls else None,
        "chunk_ms": percentiles(
            b[0] - a[0] for r in ok for a, b in zip(r["events"], r["events"][1:])
        ),
        "multi_token_events": sum(n > 1 for r in ok for _, n in r["events"]),
        "e2e_ms": percentiles(r["duration_ms"] for r in ok),
        "dispatch_ms": percentiles(r["dispatch_ms"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=("qwen", "vllm"), required=True)
    parser.add_argument("--root-url", default="http://127.0.0.1:8000")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    sessions = load_sessions(args.trace)
    prefix = "/pi" if args.engine == "qwen" else ""
    url = args.root_url + prefix + "/v1/chat/completions"
    # Warm a separate text request using the same Pi tools. No recorded task enters the cache.
    payload = json.loads(sessions[0][0][1])
    payload["messages"] = [{"role": "user", "content": "List two Python file extensions."}]
    payload["max_tokens"] = 16
    warm = send(url, ("warmup", json.dumps(payload).encode()))
    if "error" in warm:
        raise RuntimeError(str(warm)[:1800])
    for trial in range(1, args.repeats + 1):
        for profile in ("serial", "sessions4", "burst96"):
            name = f"{profile}-r{trial}"
            if args.engine == "vllm":
                req = Request(args.root_url + "/reset_prefix_cache", data=b"", method="POST")
                with urlopen(req, timeout=30) as response:
                    if json.load(response).get("success") is not True:
                        raise RuntimeError("vLLM prefix cache reset failed")
            for timing in ("before", "after"):
                with urlopen(args.root_url + "/metrics", timeout=30) as response:
                    (args.output / f"{name}.{timing}.prom").write_bytes(response.read())
                if timing == "before":
                    rows, seconds = run_profile(url, sessions, profile)
            result = summarize(rows, seconds)
            with gzip.open(args.output / f"{name}.json.gz", "wt") as f:
                json.dump({"summary": result, "requests": rows}, f, separators=(",", ":"))
            print(name, json.dumps(result), flush=True)
            if result["other_failures"] or not result["completed"]:
                raise RuntimeError(f"{name} failed response validation (see request records)")


if __name__ == "__main__":
    main()
