"""Measure client-visible latency and token throughput at a running chat endpoint."""

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.client import HTTPException
from itertools import pairwise
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


@dataclass
class Observation:
    group: str
    sent: float
    dispatch_ms: float
    status: int | None = None
    error: str | None = None
    arrivals: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: float = 0
    finish_reason: str | None = None


def generate(url, model, case, scheduled, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "max_tokens": case["max_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    started = time.perf_counter()
    result = Observation(case["group"], started, (started - scheduled) * 1000)
    usage = None
    try:
        with urlopen(request, timeout=timeout) as response:
            result.status = response.status
            for raw in response:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    if result.finish_reason is None or usage is None:
                        raise ValueError("incomplete_stream")
                    result.prompt_tokens = usage["prompt_tokens"]
                    result.output_tokens = usage["completion_tokens"]
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    result.error = chunk["error"].get("code") or "stream_error"
                    break
                for choice in chunk["choices"]:
                    if choice["delta"].get("content"):
                        result.arrivals.append((time.perf_counter() - started) * 1000)
                    if choice.get("finish_reason") is not None:
                        result.finish_reason = choice["finish_reason"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
            else:
                raise ValueError("incomplete_stream")
    except HTTPError as exc:
        result.status = exc.code
        with exc:
            try:
                result.error = json.loads(exc.read())["error"]["code"] or f"http_{exc.code}"
            except (KeyError, TypeError, ValueError):
                result.error = f"http_{exc.code}"
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        result.error = str(exc) or type(exc).__name__
    result.elapsed_ms = (time.perf_counter() - started) * 1000
    return result


def percentiles(values):
    values = sorted(values)
    if not values:
        return None
    result = {}
    for p in (50, 95, 99):
        index = (len(values) - 1) * p / 100
        low = math.floor(index)
        high = math.ceil(index)
        result[f"p{p}"] = round(values[low] + (values[high] - values[low]) * (index - low), 3)
    return result


TTFT_SLO_MS = 1000
TPOT_SLO_MS = 50
SLO_PASS_FRACTION = 0.95


def meets_slo(status, error, finish_reason, first_content_ms, elapsed_ms, output_tokens):
    if status != 200 or error is not None or finish_reason not in ("stop", "length"):
        return False
    if first_content_ms is None or first_content_ms > TTFT_SLO_MS or output_tokens < 1:
        return False
    return output_tokens == 1 or elapsed_ms - first_content_ms <= (output_tokens - 1) * TPOT_SLO_MS


def goodput(rows, seconds):
    passed = [
        r for r in rows
        if meets_slo(r.status, r.error, r.finish_reason, r.arrivals[0] if r.arrivals else None,
                     r.elapsed_ms, r.output_tokens)
    ]
    tokens = sum(r.output_tokens for r in passed)
    return {
        "passed_requests": len(passed),
        "passed_output_tokens": tokens,
        "fraction_of_submitted": len(passed) / len(rows),
        "requests_per_second": round(len(passed) / seconds, 3),
        "output_tokens_per_second": round(tokens / seconds, 2),
    }


def summarize(rows):
    ok = [r for r in rows if r.error is None]
    rejected = sum(r.status == 429 for r in rows)
    return {
        "submitted": len(rows),
        "completed": len(ok),
        "failed": len(rows) - len(ok),
        "http_429": rejected,
        "http_429_fraction": rejected / len(rows),
        "error_counts": dict(Counter(r.error for r in rows if r.error is not None)),
        "prompt_tokens": percentiles(r.prompt_tokens for r in ok),
        "output_tokens": sum(r.output_tokens for r in ok),
        "client_dispatch_delay_ms": percentiles(r.dispatch_ms for r in rows),
        "first_content_ms": percentiles(r.arrivals[0] for r in ok if r.arrivals),
        "scheduled_to_first_content_ms": percentiles(
            r.dispatch_ms + r.arrivals[0] for r in ok if r.arrivals
        ),
        "inter_content_chunk_ms": percentiles(b - a for r in ok for a, b in pairwise(r.arrivals)),
        "end_to_end_ms": percentiles(r.elapsed_ms for r in ok),
    }


HISTOGRAMS = (
    "qwen_queue_wait_seconds",
    "qwen_time_to_first_token_seconds",
    "qwen_inter_token_seconds",
    "qwen_api_event_loop_lag_seconds",
)
# Counter families keyed by their one label value ("" without labels).
COUNTERS = (
    "qwen_rejected_requests",
    "qwen_output_tokens",
    "qwen_worker_steps",
    "qwen_worker_engine_seconds",
    "qwen_worker_host_seconds",
    "qwen_worker_rows",
    "qwen_worker_output_tokens",
    "qwen_worker_mtp_verifications",
    "qwen_worker_mtp_proposed",
    "qwen_worker_mtp_eligible",
    "qwen_worker_mtp_accepted",
    "qwen_worker_graph_launches",
    "qwen_worker_graph_evictions",
    "qwen_worker_graph_capture_seconds",
    "qwen_worker_mixed_graph_launches",
    "qwen_worker_mixed_graph_evictions",
    "qwen_worker_mixed_graph_capture_seconds",
    "process_cpu_seconds",
)
GAUGES = (
    "qwen_free_pages",
    "qwen_free_slots",
    "qwen_requests_waiting",
    "qwen_requests_running",
    "qwen_worker_graphs_cached",
    "qwen_worker_mixed_graph_buckets_cached",
    "process_resident_memory_bytes",
)


def metrics_snapshot(url, timeout):
    with urlopen(url, timeout=timeout) as response:
        return parse_metrics(response.read().decode())


def parse_metrics(text):
    from prometheus_client.parser import text_string_to_metric_families

    families = text_string_to_metric_families(text)
    values = {"monotonic": time.monotonic()}
    for family in families:
        if family.name in HISTOGRAMS:
            values[family.name] = {
                s.labels["le"]: int(s.value) for s in family.samples if s.name.endswith("_bucket")
            }
        elif family.name in COUNTERS:
            values[family.name] = {
                next(iter(s.labels.values()), ""): s.value
                for s in family.samples
                if s.name.endswith("_total")
            }
        elif family.name in GAUGES:
            values[family.name] = family.samples[0].value
    return values


def ratio(numerator, denominator, digits=4):
    return round(numerator / denominator, digits) if denominator else None


def worker_summary(counters, window):
    """Where the busy worker spent its time and how many rows each step carried."""
    steps = counters.get("qwen_worker_steps")
    if not steps:
        return None
    engine = counters["qwen_worker_engine_seconds"]
    host = counters["qwen_worker_host_seconds"]
    rows = counters["qwen_worker_rows"]
    total_steps = sum(steps.values())
    busy = sum(engine.values()) + sum(host.values())
    decoding_steps = steps.get("decode", 0) + steps.get("mixed", 0)
    summary = {
        "steps": steps,
        "busy_seconds": round(busy, 3),
        "busy_fraction_of_window": ratio(busy, window),
        "engine_seconds": {k: round(v, 3) for k, v in engine.items()},
        "host_seconds": {k: round(v, 3) for k, v in host.items()},
        "host_fraction_of_busy": ratio(sum(host.values()), busy),
        "engine_ms_per_step": {k: ratio(engine[k] * 1000, steps[k], 3) for k in steps},
        "host_ms_per_step": {k: ratio(v * 1000, total_steps, 3) for k, v in host.items()},
        "rows": rows,
        "decode_requests_per_decoding_step": ratio(rows.get("decode", 0), decoding_steps, 2),
        "output_tokens": counters["qwen_worker_output_tokens"].get(""),
    }
    verifications = counters.get("qwen_worker_mtp_verifications", {}).get("", 0)
    proposed = counters.get("qwen_worker_mtp_proposed", {})
    if verifications and proposed:
        accepted = counters["qwen_worker_mtp_accepted"]
        summary["mtp"] = {
            "verifications": verifications,
            "proposed_by_depth": proposed,
            "accepted_by_depth": accepted,
            "acceptance_by_depth": {d: ratio(accepted.get(d, 0), n) for d, n in proposed.items()},
            "tokens_per_verification": ratio(verifications + sum(accepted.values()), verifications),
        }
    graphs = counters.get("qwen_worker_graph_launches")
    if graphs:
        summary["graph_launches"] = graphs
        launches = sum(graphs.values())
        capture = counters.get("qwen_worker_graph_capture_seconds", {}).get("", 0)
        summary["graphs"] = {
            "replay_fraction": ratio(graphs.get("replay", 0), launches),
            "evictions": counters.get("qwen_worker_graph_evictions", {}).get(""),
            "capture_seconds": round(capture, 3),
            "capture_ms_each": ratio(capture * 1000, graphs.get("capture", 0), 3),
            "capture_fraction_of_busy": ratio(capture, busy),
        }
    mixed = counters.get("qwen_worker_mixed_graph_launches")
    if mixed:
        summary["mixed_graphs"] = {
            "fragments": mixed,
            "replay_fraction": ratio(mixed.get("replay", 0), sum(mixed.values())),
            "evictions": counters["qwen_worker_mixed_graph_evictions"].get(""),
            "capture_seconds": counters["qwen_worker_mixed_graph_capture_seconds"].get(""),
        }
    return summary


def server_delta(before, after):
    histograms = {}
    for name in HISTOGRAMS:
        if name not in before or name not in after:
            continue
        counts = {k: v - before[name][k] for k, v in after[name].items()}
        total = counts["+Inf"]
        bounds = sorted((float(k), v) for k, v in counts.items())
        quantiles = {}
        for p in (50, 95, 99):
            limit = next(
                (k for k, v in bounds if total and v >= math.ceil(total * p / 100)), math.inf
            )
            quantiles[f"p{p}"] = round(limit * 1000, 3) if math.isfinite(limit) else None
        histograms[name] = {
            "count": total,
            "upper_bound_ms": quantiles,
            "cumulative_buckets_seconds": counts,
        }

    counters = {
        name: {k: v - before.get(name, {}).get(k, 0) for k, v in after[name].items()}
        for name in COUNTERS
        if name in after
    }
    window = after["monotonic"] - before["monotonic"]
    result = {
        "window_seconds": round(window, 3),
        "histograms": histograms,
        "rejections": counters.get("qwen_rejected_requests", {}),
        "counters": counters,
        "gauges_before": {k: v for k, v in before.items() if k in GAUGES},
        "gauges_after": {k: v for k, v in after.items() if k in GAUGES},
        "worker": worker_summary(counters, window),
    }
    cpu = counters.get("process_cpu_seconds", {}).get("")
    if cpu is not None:
        tokens = counters.get("qwen_output_tokens", {}).get("", 0)
        result["api_process"] = {
            "cpu_seconds": round(cpu, 3),
            "cpu_utilization": ratio(cpu, window),
            "cpu_ms_per_output_token": ratio(cpu * 1000, tokens),
        }
    return result


def workload(args, parser):
    if args.workload is None:
        return [
            {"group": "default", "prompt": prompt, "max_tokens": args.max_tokens}
            for prompt in args.prompt or ["하늘은 왜 파란가요?"]
        ]
    try:
        rows = [json.loads(line) for line in args.workload.read_text().splitlines() if line.strip()]
        if not rows or any(
            not isinstance(r, dict)
            or not isinstance(r.get("group"), str)
            or not r["group"]
            or not isinstance(r.get("prompt"), str)
            or not r["prompt"]
            or type(r.get("max_tokens")) is not int
            or r["max_tokens"] <= 0
            for r in rows
        ):
            raise ValueError("expected nonempty group, prompt and positive max_tokens per row")
        return rows
    except (OSError, ValueError) as exc:
        parser.error(f"invalid workload: {exc}")


def measure(base_url, model, cases, requests, concurrency, rate, timeout, metrics_url=None):
    """Send `requests` rows cycling through `cases` and summarize what the clients observed."""
    url = base_url.rstrip("/") + "/chat/completions"
    before = metrics_snapshot(metrics_url, timeout) if metrics_url else None
    pending = []
    with ThreadPoolExecutor(concurrency) as pool:
        start = time.perf_counter()
        for i in range(requests):
            scheduled = start + i / rate if rate else start
            if rate:
                time.sleep(max(0, scheduled - time.perf_counter()))
            pending.append(
                pool.submit(generate, url, model, cases[i % len(cases)], scheduled, timeout)
            )
        rows = [future.result() for future in pending]
    seconds = time.perf_counter() - start
    result = summarize(rows)
    achieved = goodput(rows, seconds)
    send_span = max(r.sent for r in rows) - min(r.sent for r in rows)
    result.update(
        {
            "target_rps": rate,
            "concurrency_limit": concurrency,
            "dispatch_rps": round((len(rows) - 1) / send_span, 3) if send_span else None,
            "elapsed_seconds": round(seconds, 3),
            "output_tokens_per_second": round(result["output_tokens"] / seconds, 2),
            "slo": {
                "max_first_content_ms": TTFT_SLO_MS,
                "max_mean_tpot_ms": TPOT_SLO_MS,
                "min_pass_fraction": SLO_PASS_FRACTION,
                "met_this_run": achieved["fraction_of_submitted"] >= SLO_PASS_FRACTION,
            },
            "goodput": achieved,
        }
    )
    groups = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    result["groups"] = {
        group: {**summarize(items), "goodput": goodput(items, seconds)}
        for group, items in groups.items()
    }
    if before is not None:
        result["server"] = server_delta(before, metrics_snapshot(metrics_url, timeout))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen35")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", action="append", help="repeat to cycle through prompt lengths")
    source.add_argument(
        "--workload", type=Path, help="cycle through JSONL rows with group, prompt, max_tokens"
    )
    parser.add_argument(
        "--metrics-url", help="scrape this server's /metrics before and after each run"
    )
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rate", type=float, help="target arrivals per second (default: burst)")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=180, help="socket timeout in seconds")
    args = parser.parse_args()
    for value in (args.requests, args.concurrency, args.max_tokens, args.timeout, args.rate):
        if value is not None and (value <= 0 or not math.isfinite(value)):
            parser.error("request count, concurrency, token cap, timeout and rate must be positive")
    cases = workload(args, parser)
    result = measure(
        args.base_url,
        args.model,
        cases,
        args.requests,
        args.concurrency,
        args.rate,
        args.timeout,
        args.metrics_url,
    )
    print(json.dumps(result, indent=2))
    if result["failed"]:
        print(f"Failed requests: {result['error_counts']}", file=sys.stderr)
    return int(result["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
