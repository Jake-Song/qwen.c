"""Recompute and audit the A100 scheduling experiment using only Python's standard library."""

import argparse
import gzip
import hashlib
import json
import math
import pathlib
import random
import re
import statistics
import tarfile
from collections import Counter, defaultdict

from rates import curve, steady

CS = (1, 4, 8, 16, 32, 48, 64, 96, 116)
RATES = (25, 50, 75, 90, 100, 110, 125)
BASELINE = {"qwen": (4096, 1536), "vllm": (4096, None)}


def quantile(a, q):
    if not a:
        return None
    x = q * (len(a) - 1)
    return a[int(x)] + (a[math.ceil(x)] - a[int(x)]) * (x - int(x))


def qs(values):
    a = sorted(values)
    return {k: quantile(a, p) for k, p in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]}


def divide(a, b):
    return a / b if a is not None and b else None


def delta(d):
    def parse(body):
        values = {}
        for line in body.splitlines():
            if not line or line.startswith("#"):
                continue
            key, _, val = line.rpartition(" ")
            try:
                values[key] = float(val)
            except ValueError:
                continue
        return values

    first = parse(d["before"])
    last = parse(d["after"])
    return {k: v - first.get(k, 0) for k, v in last.items()}


def select(values, name, **labels):
    entries = [
        v
        for k, v in values.items()
        if k.partition("{")[0] == name
        and all(f'{field}="{value}"' in k for field, value in labels.items())
    ]
    return sum(entries) if entries else None


def hist(values, name):
    # Prometheus does not reveal per-request server latencies. Tighten the bucket
    # containing the nearest rank using nonnegative times. At least n-rank+1
    # samples contribute at least this much latency to the sum.
    series = defaultdict(float)
    for k, v in values.items():
        if k.partition("{")[0] != name + "_bucket":
            continue
        m = re.search(r'\ble="([^"]+)"', k)
        if m:
            series[float(m[1])] += v
    n = select(values, name + "_count")
    if not n:
        return None
    assert math.isclose(series[float("inf")], n), (name, n, series)
    total = select(values, name + "_sum")
    result = {"count": n, "mean_ms": 1000 * total / n}
    for field, f in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]:
        x = 0
        left = 0
        for end, right in sorted(series.items()):
            assert right >= left, (name, series)
            if f * n <= right:
                rank = math.ceil(f * n)
                upper = min(end, total / (n - rank + 1))
                assert upper + 1e-8 >= x, (name, upper, x)
                result[field + "_range_ms"] = [1000 * x, 1000 * max(x, upper)]
                break
            x = end
            left = right
    return result


def server_stats(d):
    qw = d["engine"] == "qwen"
    v = delta(d)

    def get(name, **labels):
        return select(v, name, **labels)

    prefix = "qwen_worker_" if qw else "vllm:"
    gen = get(prefix + ("output_tokens_total" if qw else "generation_tokens_total"))
    assert gen == d["summary"]["completed"] * 256 == d["summary"]["server_generated"], (
        gen,
        d["run"],
    )
    info = {
        "output_tokens": int(gen),
        "preemptions": get(prefix + ("preemptions_total" if qw else "num_preemptions_total")),
        "queue": hist(v, "qwen_queue_wait_seconds" if qw else "vllm:request_queue_time_seconds"),
        "ttft": hist(
            v, "qwen_time_to_first_token_seconds" if qw else "vllm:time_to_first_token_seconds"
        ),
        "itl": hist(v, "qwen_inter_token_seconds" if qw else "vllm:inter_token_latency_seconds"),
    }
    if qw:
        kinds = ["decode", "mixed", "prefill"]
        steps = {kind: get(prefix + "steps_total", kind=kind) for kind in kinds}
        sec = {kind: get(prefix + "engine_seconds_total", kind=kind) for kind in kinds}
        rows = {
            kind: get(prefix + "rows_total", kind=kind) for kind in ["decode", "prefill", "draft"]
        }
        ms = {kind: divide(1000 * sec[kind], steps[kind]) for kind in kinds}
        host = {
            phase: get(prefix + "host_seconds_total", phase=phase)
            for phase in ["schedule", "input", "output"]
        }
        n = sum(steps.values())
        prop = get(prefix + "mtp_proposed_total")
        accept = get(prefix + "mtp_accepted_total")
        info.update(
            steps=steps,
            rows=rows,
            engine_seconds=sec,
            mean_step_ms=ms,
            host_seconds=host,
            mixed_fraction=steps["mixed"] / n,
            decode_batch=divide(rows["decode"], steps["decode"] + steps["mixed"]),
            avg_prefill_rows=divide(rows["prefill"], steps["mixed"] + steps["prefill"]),
            recomputed_tokens=get(prefix + "recomputed_tokens_total"),
            mtp_proposed=prop,
            mtp_accepted=accept,
            acceptance=divide(accept, prop),
            graph_captures=get(prefix + "graph_launches_total", mode="capture"),
            graph_evictions=get(prefix + "graph_evictions_total"),
            graph_capture_seconds=get(prefix + "graph_capture_seconds_total"),
        )
        assert rows["prefill"] == d["summary"]["completed"] * 512 + info["recomputed_tokens"], (
            d["run"],
            info,
        )
        assert get("qwen_output_tokens_total") == gen
    else:
        prop = get("vllm:spec_decode_num_draft_tokens_total")
        accept = get("vllm:spec_decode_num_accepted_tokens_total")
        info.update(
            prefill=hist(v, "vllm:request_prefill_time_seconds"),
            decode=hist(v, "vllm:request_decode_time_seconds"),
            iterations=get("vllm:iteration_tokens_total_count"),
            iteration_tokens=get("vllm:iteration_tokens_total_sum"),
            prompt_tokens=get("vllm:prompt_tokens_total"),
            mtp_proposed=prop,
            mtp_accepted=accept,
            acceptance=divide(accept, prop),
        )
    if info["itl"]:
        lo50, hi50 = info["itl"]["p50_range_ms"]
        lo99, hi99 = info["itl"]["p99_range_ms"]
        info["itl_p99_over_p50_range"] = [max(1, lo99 / hi50), divide(hi99, lo50)]
    if info["queue"]:
        ttft95 = d["summary"]["ttft_ms"]["p95"]
        info["queue_over_ttft_p95_range"] = [x / ttft95 for x in info["queue"]["p95_range_ms"]]
    return info


def poisson(rate, trial):
    rng = random.Random(661400 + trial)
    stamps = []
    t = 0
    while (t := t + rng.expovariate(rate)) < 20:
        stamps.append(round(t, 6))
    return stamps


def work_in_progress(d, valid):
    # A generation counter counts partial work on unfinished responses. Only successful arrivals
    # enter the work balance. Refusals are counted separately and never earn goodput.
    name = (
        "qwen_worker_output_tokens_total"
        if d["engine"] == "qwen"
        else "vllm:generation_tokens_total"
    )
    base = sum(
        float(l.rsplit(" ", 1)[1])
        for l in d["before"].splitlines()
        if l.partition("{")[0].split(" ")[0] == name
    )
    times = []
    waiting = []
    active = []
    backlog = []
    for sample in d["samples"]:
        if len(sample) != 4:
            continue
        t, r, w, g = sample
        if t >= 20:
            continue
        times.append(t)
        waiting.append(w)
        active.append(r)
        backlog.append(sum(x["sent"] <= t for x in valid) - (g - base) / 256)
    assert len(times) >= 16 and times[-1] > 18.5
    half = [i for i, t in enumerate(times) if t >= 10]
    x = [times[i] for i in half]
    y = [backlog[i] for i in half]
    return {
        "remaining_equiv": backlog[-1],
        "late_work_growth_rps": statistics.linear_regression(x, y).slope,
        "offered_peak_running": max(active),
        "offered_peak_waiting": max(waiting),
        "last_running": active[-1],
        "last_waiting": waiting[-1],
        "pending_at_stop": sum(x["end"] > 20 for x in valid),
        "in_window_completed": sum(x["end"] <= 20 for x in valid),
        "drain_seconds": d["summary"]["elapsed"] - 20,
        "actual_input_rps": len(d["requests"]) / 20,
        "late_waiting_mean": statistics.mean(waiting[i] for i in half),
        "late_running_mean": statistics.mean(active[i] for i in half),
        "last_5s_ttft_ms": qs(x["ttft"] for x in valid if x["sent"] >= 15),
        "first_5s_ttft_ms": qs(x["ttft"] for x in valid if x["sent"] < 5),
    }


def inspect(d):
    s = d["summary"]
    rows = d["requests"]
    valid = [x for x in rows if "error" not in x]
    assert s["submitted"] == len(rows) and s["completed"] == len(valid) > 0
    assert s["errors"] == dict(Counter(x["error"] for x in rows if "error" in x))
    assert not set(s["errors"]) - {"http_429", "http_503", "sse_429", "sse_503"}
    assert all(
        x["status"] == 200
        and x["n"] == 256
        and x["prompt"] == 512
        and x["cache"] == 0
        and x["ttft"] > 0
        and x["finish"] == "length"
        and x["end"] > x["sent"]
        for x in valid
    )
    assert all(
        x["i"] == i and x["p"] == (i + 1133 * (d["trial"] - 1)) % 4096 for i, x in enumerate(rows)
    )
    assert len({x["p"] for x in rows}) == len(rows)
    elapsed = max(s["offered_seconds"], max(x["end"] for x in rows))
    assert math.isclose(elapsed, s["elapsed"], abs_tol=1e-6)
    tpots = [((x["end"] - x["sent"]) * 1000 - x["ttft"]) / 255 for x in valid]
    assert all(t > 0 for t in tpots)
    slo = Counter(
        ("pass" if x["ttft"] < 1000 else "ttft")
        if t < 30
        else ("tpot" if x["ttft"] < 1000 else "both")
        for x, t in zip(valid, tpots)
    )
    assert s["passes"] == slo["pass"]
    assert math.isclose(s["goodput"], slo["pass"] / elapsed, abs_tol=1e-6)
    assert math.isclose(s["throughput"], len(valid) * 256 / elapsed, abs_tol=1e-6)
    assert math.isclose(s["attainment"], slo["pass"] / len(rows))
    for key, series in [
        ("ttft_ms", [x["ttft"] for x in valid]),
        ("tpot_ms", tpots),
        ("e2e_ms", [(x["end"] - x["sent"]) * 1000 for x in valid]),
        ("dispatch_lag_ms", [(x["sent"] - x["due"]) * 1000 for x in rows]),
        ("gap_ms", [g / 1000 for x in valid for g in x["gaps_us"]]),
    ]:
        for label, val in qs(series).items():
            assert math.isclose(s[key][label], val, abs_tol=0.000006), (
                key,
                label,
                val,
                s[key][label],
            )
    out = {
        k: d[k]
        for k in (
            "engine",
            "k",
            "phase",
            "param",
            "ratio",
            "trial",
            "ref",
            "budget",
            "prefill_min",
            "run",
            "start_unix",
        )
    }
    out.update(
        s,
        server=server_stats(d),
        ttft_only_fail=slo["ttft"],
        tpot_only_fail=slo["tpot"],
        both_fail=slo["both"],
        rejected=len(rows) - len(valid),
        request_decode_tps=qs(1000 / t for t in tpots),
        request_e2e_tps=qs(x["n"] / (x["end"] - x["sent"]) for x in valid),
        sampling_failures=sum(len(x) != 4 for x in d["samples"]),
        samples=len(d["samples"]),
        is_baseline=(d["budget"], d["prefill_min"]) == BASELINE[d["engine"]],
    )
    if d["phase"] == "A":
        assert len(rows) >= 4 * d["param"] and s["offered_seconds"] >= 90 and not s["errors"]
        assert out["is_baseline"]
        out["steady"] = steady(d)
    else:
        assert s["offered_seconds"] == 20
        assert math.isclose(d["param"], d["ratio"] * d["ref"])
        assert [x["due"] for x in rows] == poisson(d["param"], d["trial"])
        out["trace_sha256"] = hashlib.sha256(
            json.dumps([(x["due"], x["p"]) for x in rows]).encode()
        ).hexdigest()
        out["load"] = work_in_progress(d, valid)
    return out


def records(src):
    if src.is_dir():
        for file in sorted(src.glob("results/*/*.json.gz")):
            yield file.read_bytes()
    else:
        with tarfile.open(src, "r|gz") as arc:
            for m in arc:
                if re.fullmatch("(?:[.]/)?results/[^/]+/[^/]+[.]json[.]gz", m.name):
                    yield arc.extractfile(m).read()


def server_logs(src):
    if src.is_dir():
        for p in sorted(src.glob("logs/server-*.log")):
            yield p.stem[7:], p.read_text()
    else:
        with tarfile.open(src, "r|gz") as arc:
            for m in arc:
                found = re.fullmatch(r"(?:[.]/)?logs/server-([^/]+)[.]log", m.name)
                if found:
                    yield found[1], arc.extractfile(m).read().decode()


def audit_servers(src, rows):
    """Check actual settings and memory allotments against each trial's metadata."""
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["run"]].append(r)
    servers = {}
    for run, log in server_logs(src):
        if run not in by_run:
            continue
        tests = by_run[run]
        settings = {(x["engine"], x["k"], x["budget"], x["prefill_min"], x["phase"]) for x in tests}
        assert len(settings) == 1
        e, k, b, p, phase = settings.pop()
        argv = json.loads(log.splitlines()[0])
        assert argv[:3] == ["taskset", "-c", "0-9"]
        assert run.startswith(f"{e}-k{k}-b{b}-p{p or 0}-")
        assert run not in servers

        def arg(name, default=None, argv=argv):
            return argv[argv.index(name) + 1] if name in argv else default

        def last(pattern, log=log):
            return re.findall(pattern, log)[-1]

        obs = {
            "engine": e,
            "k": k,
            "phase": phase,
            "budget": b,
            "prefill_min": p,
            "cells": len(tests),
            "max_running": max(x["running_max"] for x in tests),
            "max_waiting": max(x["waiting_max"] for x in tests),
        }
        if e == "qwen":
            assert arg("--mtp-k") == str(k) and arg("--max-seqs") == "116"
            assert arg("--max-context") == "4096" and arg("--max-batch-tokens") == str(b)
            assert arg("--cuda-graphs") == "64" and arg("--memory-fraction") == "0.99"
            assert "--prefix-cache" not in argv and "--ignore-eos" in argv
            assert "--flash-attention" in argv and arg("--prefill-batch-min", "0") == str(p)
            assert arg("--max-pending") == "256" and arg("--max-waiting") == "128"
            assert "116 request slots" in log
            blocks = int(last(r"([0-9]+) KV blocks"))
            per = 1
            null = 0
        else:
            assert arg("--max-num-seqs") == "116" and arg("--max-model-len") == "4096"
            assert arg("--gpu-memory-utilization") == "0.99" and arg(
                "--max-num-batched-tokens"
            ) == str(b)
            assert "--disable-prefix-caching" in argv and "--enable-chunked-prefill" in argv
            assert (
                arg("--mamba-ssm-cache-dtype") == "float32"
                and arg("--mamba-cache-dtype") == "bfloat16"
            )
            assert arg("--max-num-queued-reqs") == "256"
            assert not any(
                arg.startswith(("--kv-cache-memory", "--num-gpu-blocks")) for arg in argv
            )
            assert json.loads(arg("--speculative-config", "{}")) == (
                {"method": "mtp", "num_speculative_tokens": k} if k else {}
            )
            assert "kv cache group sizes (4096, 4096, 4096, 1088)" in log
            assert not k or "GDN spec decode kernel: cuda" in log
            effective = json.loads(last(r"S6 effective vLLM argv (\[.*\])"))
            graph = json.loads(effective[effective.index("--compilation-config") + 1])
            assert graph["mode"] == 3 and graph["cudagraph_mode"] == "FULL_AND_PIECEWISE"
            assert max(graph["prefill_cudagraph_capture_token_sizes"]) == min(4096, b)
            assert max(graph["decode_cudagraph_capture_request_sizes"]) == 116
            blocks = int(last(r"Extended KV cache to ([0-9]+) blocks"))
            per = 1 + 3 * (1 + k)
            null = 1
            obs.update(
                loaded_aot="Directly load AOT compilation" in log,
                model_gib=float(last(r"Model loading took ([0-9.]+) GiB")),
                consumed_gib=float(last(r"Actual usage is ([0-9.]+) GiB for consumed memory")),
                post_warmup_free_gib=float(last(r"Memory after warmup: ([0-9.]+) GiB free")),
            )
        obs.update(
            blocks=blocks,
            block_mib=2.125 * (10 + bool(k)),
            pool_blocks_per_request=per,
            reserved_null_blocks=null,
            estimated_max_running=min(116, (blocks - null) // per),
        )
        assert obs["max_running"] <= obs["estimated_max_running"], (run, obs)
        servers[run] = obs
    assert set(servers) == set(by_run)
    return dict(sorted(servers.items()))


def key(r):
    return (
        r["engine"],
        r["k"],
        r["budget"],
        r["prefill_min"],
        r["phase"],
        r["param"] if r["phase"] == "A" else round(r["ratio"] * 100),
        r["trial"],
    )


def expect():
    for e, baseline in BASELINE.items():
        for k in (0, 3):
            for t in (1, 2, 3):
                for c in CS:
                    yield (e, k, *baseline, "A", c, t)
                for b in (2048, 4096, 8192):
                    for p in (0, 1536) if e == "qwen" else (None,):
                        for r in RATES if (b, p) == baseline else (75, 100):
                            yield (e, k, b, p, "C", r, t)


def run(src, partial=False):
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled to audit the data")
    seen = set()
    rows = []
    phase_a = defaultdict(list)
    pairs = {}
    for payload in records(src):
        d = json.loads(gzip.decompress(payload))
        try:
            r = inspect(d)
        except Exception:
            print("Error in", key(d))
            raise
        i = key(r)
        assert i not in seen, i
        seen.add(i)
        rows.append(r)
        if r["phase"] == "A":
            d.pop("requests")
            d.pop("before")
            d.pop("after")
            phase_a[r["engine"], r["k"]].append(d)
        else:
            pair = r["k"], r["ratio"], r["trial"]
            assert pairs.setdefault(pair, r["trace_sha256"]) == r["trace_sha256"]
    expected = set(expect())
    assert len(expected) == 276 and seen <= expected and (partial or seen == expected), (
        len(seen),
        seen - expected,
        sorted(expected - seen)[:5],
    )
    rates = {}
    for k in (0, 3):
        if all(len(phase_a[e, k]) == 27 for e in BASELINE):
            engines = {e: curve(phase_a[e, k]) for e in BASELINE}
            ref = min(x["peak"] for x in engines.values())
            assert all(r["ref"] == ref for r in rows if r["phase"] == "C" and r["k"] == k)
            rates[str(k)] = {"engines": engines, "ref": ref}
    rows.sort(key=key)
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "submitted",
            "completed",
            "rejected",
            "passes",
            "server_generated",
            "sampling_failures",
        )
    }
    counts.update(
        A=sum(r["phase"] == "A" for r in rows),
        C=sum(r["phase"] == "C" for r in rows),
        paired_traces=len(pairs),
    )
    print("Validated", len(rows), "of", len(expected), counts)
    return {
        "version": 1,
        "commit": "2f9718ddda3c9a31570085f02b843115350d9241",
        "slo": {
            "ttft_lt_ms": 1000,
            "tpot_lt_ms": 30,
            "denominator": "all requests incl. rejections",
            "goodput_window": "arrival window plus drain",
        },
        "counts": counts,
        "rates": rates,
        "servers": audit_servers(src, rows),
        "trials": rows,
    }


def write(output, data):
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=pathlib.Path, nargs="?", default=pathlib.Path("raw.tar.gz"))
    parser.add_argument("-o", "--output", type=pathlib.Path, default=pathlib.Path("results.json"))
    parser.add_argument(
        "--partial",
        action="store_true",
        help="audit an incomplete snapshot while the sweep is running",
    )
    args = parser.parse_args()
    write(args.output, run(args.raw, args.partial))
