"""Start the HTTP server, warm it up and measure a series of arrival rates on one GPU.

Worker options follow `--`. Results are rewritten after every rate so an interrupted sweep keeps
the finished runs. The server's own output goes to OUTPUT with a .server.log suffix.

    python tools/serving_sweep.py --model model --output /tmp/serving.json -- \\
      --flash-attention --mtp-k 3 --max-seqs 116 --max-batch-tokens 4096 \\
      --memory-fraction 0.99 --cuda-graphs 64 --prefill-batch-min 1536 --max-waiting 128
"""

import argparse
import hashlib
import json
import platform
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_serving as bench

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATES = "1:100,2:100,4:100,8:100,16:320,32:320,64:640"
SOURCES = ("src/*.cpp", "src/*.hpp", "src/*.cu", "src/*.cuh", "serving/*.py", "tools/*.py")


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def log(message):
    print(f"[{now()}] {message}", flush=True)


def command_output(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def rates(text):
    plan = []
    for item in text.split(","):
        rate, _, count = item.partition(":")
        plan.append((float(rate), int(count) if count else 100))
        if plan[-1][0] <= 0 or plan[-1][1] <= 0:
            raise argparse.ArgumentTypeError("rates and request counts must be positive")
    return plan


def environment(args, workload_path):
    gpu = command_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu_index),
            "--query-gpu=name,driver_version,power.limit",
            "--format=csv,noheader",
        ]
    )
    nvcc = command_output(["nvcc", "--version"])
    packages = {}
    for name in ("fastapi", "uvicorn", "prometheus-client", "transformers", "tokenizers"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    sources = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in SOURCES
        for path in sorted(ROOT.glob(pattern))
    }
    sources[str(workload_path)] = hashlib.sha256(workload_path.read_bytes()).hexdigest()
    binary = ROOT / args.binary
    config = Path(args.model) / "config.json"
    return {
        "gpu": gpu,
        "nvcc": nvcc.splitlines()[-1] if nvcc else None,
        "python": platform.python_version(),
        "packages": packages,
        "git_commit": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_dirty": bool(command_output(["git", "-C", str(ROOT), "status", "--porcelain"])),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest()
        if binary.exists()
        else None,
        "model": str(args.model),
        "model_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()
        if config.exists()
        else None,
        "source_sha256": sources,
    }


class Sampler(threading.Thread):
    """Scrape scheduler gauges and GPU utilization about once per interval during a run."""

    def __init__(self, metrics_url, gpu_index, interval, status_every, label):
        super().__init__(daemon=True)
        self.metrics_url = metrics_url
        self.gpu_index = gpu_index
        self.interval = interval
        self.status_every = status_every
        self.label = label
        self.samples = []
        self.done = threading.Event()

    def sample(self, started):
        row = {"seconds": round(time.monotonic() - started, 3)}
        try:
            gauges = bench.metrics_snapshot(self.metrics_url, 5)
            row.update(
                running=gauges.get("qwen_requests_running"),
                waiting=gauges.get("qwen_requests_waiting"),
                free_slots=gauges.get("qwen_free_slots"),
                free_pages=gauges.get("qwen_free_pages"),
            )
        except (OSError, ValueError) as exc:
            row["metrics_error"] = str(exc)
        gpu = command_output(
            [
                "nvidia-smi",
                "-i",
                str(self.gpu_index),
                "--query-gpu=utilization.gpu,memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ]
        )
        if gpu:
            try:
                util, memory, power = (float(v) for v in gpu.split(","))
                row.update(gpu_util=util, gpu_memory_mib=memory, gpu_power_w=power)
            except ValueError:
                row["gpu_error"] = gpu
        return row

    def run(self):
        started = time.monotonic()
        last_status = started
        while not self.done.wait(self.interval):
            row = self.sample(started)
            self.samples.append(row)
            if time.monotonic() - last_status >= self.status_every:
                last_status = time.monotonic()
                log(
                    f"{self.label}: running={row.get('running')}, waiting={row.get('waiting')}, "
                    f"GPU={row.get('gpu_util')}%"
                )

    def stop(self):
        self.done.set()
        self.join()
        return self.samples


def wait_ready(base, server, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with status {server.returncode} before readiness")
        try:
            with urlopen(base + "/ready", timeout=5) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(2)
    raise TimeoutError("server did not become ready")


def idle_gauges(metrics_url, timeout=120):
    """Wait for cancelled and finished requests to leave the scheduler."""
    deadline = time.monotonic() + timeout
    while True:
        gauges = bench.metrics_snapshot(metrics_url, 5)
        if not gauges["qwen_requests_running"] and not gauges["qwen_requests_waiting"]:
            return gauges
        if time.monotonic() > deadline:
            raise TimeoutError(f"requests still active after the run: {gauges}")
        time.sleep(0.5)


def brief(result):
    short = result["groups"].get("short", result)
    p95 = (short.get("first_content_ms") or {}).get("p95")
    worker = (result.get("server") or {}).get("worker") or {}
    api = (result.get("server") or {}).get("api_process") or {}
    return (
        f"{result['completed']}/{result['submitted']}, 429={result['http_429']}, "
        f"output={result['output_tokens_per_second']} tok/s, short first content p95={p95} ms, "
        f"host share={worker.get('host_fraction_of_busy')}, API CPU={api.get('cpu_utilization')}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="checkpoint and tokenizer directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", default="qwen35")
    parser.add_argument("--served-model-name", default="qwen35")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-pending", type=int, default=256)
    parser.add_argument(
        "--workload", type=Path, default=ROOT / "tools/workloads/serving-mixed.jsonl"
    )
    parser.add_argument(
        "--rates",
        type=rates,
        default=rates(DEFAULT_RATES),
        help=f"RATE:REQUESTS list; each run allows all its requests in flight ({DEFAULT_RATES})",
    )
    parser.add_argument("--warmup-requests", type=int, default=20)
    parser.add_argument("--ready-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument("--status-every", type=float, default=15.0)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--label", help="free-form description stored with the results")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    worker_flags = argv[split + 1 :]

    cases = bench.workload(argparse.Namespace(workload=args.workload, prompt=None), parser)
    base = f"http://127.0.0.1:{args.port}"
    api = base + "/v1"
    metrics_url = base + "/metrics"
    server_command = [
        sys.executable,
        "-m",
        "serving",
        "--model",
        str(args.model),
        "--served-model-name",
        args.served_model_name,
        "--binary",
        str(ROOT / args.binary),
        "--port",
        str(args.port),
        "--max-pending",
        str(args.max_pending),
        "--",
        *worker_flags,
    ]
    record = {
        "started_utc": now(),
        "label": args.label,
        "server_command": server_command,
        "worker_flags": worker_flags,
        "max_pending": args.max_pending,
        "workload": str(args.workload),
        "environment": environment(args, args.workload),
        "runs": [],
    }

    def save():
        args.output.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    server_log = args.output.with_suffix(".server.log").open("w")
    log("Starting the HTTP server: " + " ".join(server_command))
    server = subprocess.Popen(server_command, cwd=ROOT, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        started = time.monotonic()
        wait_ready(base, server, args.ready_timeout)
        idle = idle_gauges(metrics_url)
        record["ready_seconds"] = round(time.monotonic() - started, 1)
        record["slots"] = idle["qwen_free_slots"]
        record["kv_pages"] = idle["qwen_free_pages"]
        log(
            f"GPU server ready after {record['ready_seconds']} s: "
            f"{record['slots']:.0f} slots, {record['kv_pages']:.0f} KV pages"
        )

        default = [{"group": "default", "prompt": "하늘은 왜 파란가요?", "max_tokens": 16}]
        warmup = [
            ("warmup-default", default, 4, 4, None),
            ("warmup-mixed", cases, args.warmup_requests, 8, None),
        ]
        plan = warmup + [
            (f"rate-{rate:g}", cases, count, count, rate) for rate, count in args.rates
        ]
        for label, rows, count, concurrency, rate in plan:
            log(
                f"{label} starts: {count} requests, offered "
                f"{'burst' if rate is None else f'{rate:g}'} req/s, concurrency limit {concurrency}"
            )
            sampler = Sampler(
                metrics_url, args.gpu_index, args.sample_interval, args.status_every, label
            )
            sampler.start()
            try:
                result = bench.measure(
                    api,
                    args.served_model_name,
                    rows,
                    count,
                    concurrency,
                    rate,
                    args.request_timeout,
                    metrics_url,
                )
            finally:
                samples = sampler.stop()
            after = idle_gauges(metrics_url)
            result["label"] = label
            result["warmup"] = label.startswith("warmup")
            result["gauge_samples"] = samples
            result["resources_returned"] = (
                after["qwen_free_slots"] == record["slots"]
                and after["qwen_free_pages"] == record["kv_pages"]
            )
            if result["failed"]:
                log(f"Failed requests: {result['error_counts']}")
            log(f"{label} done: {brief(result)}")
            record["runs"].append(result)
            save()
    finally:
        record["finished_utc"] = now()
        save()
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(120)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        server_log.close()
    log(f"All runs have finished. Results: {args.output}")


if __name__ == "__main__":
    main()
