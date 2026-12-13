"""Shared CPU sweep inputs and per-trial measurements (run from repository root)."""

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import monotonic as now

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GRID = (1, 4, 8, 16, 32, 48, 64, 96, 116)
TOKEN = 12345


def inputs(online=False):
    cli = argparse.ArgumentParser()
    cli.add_argument("--inputs", type=Path, default=Path(__file__).with_name("wa.json.gz"))
    if online:
        cli.add_argument("--confirm", action="store_true", help="C=116, 256 output tokens")
    cli.add_argument("--model", required=True, help="local tokenizer directory")
    cli.add_argument("--ms", type=int, choices=[1, 5, 10, 20], default=1)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    os.environ["S789_MS"] = str(args.ms)
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with gzip.open(args.inputs) as f:
        data = json.load(f)[: 4 * max(GRID)]
    assert len({x["input_hash"] for x in data}) == 464
    for item in data:
        messages = [{"role": "user", "content": item["text"]}]
        ids = t.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        assert len(ids) == 512 and hashlib.sha256(encode(ids)).hexdigest() == item["input_hash"]
        item.update(ids=ids, messages=messages)
    return args, t, data


def encode(data):
    return json.dumps(data, separators=(",", ":")).encode()


def worker(k, slots=116):
    return [
        "taskset",
        "-c",
        os.environ.get("S789_WORKER_CPU", "10"),
        "build/s789-probe",
        "--model",
        "cpu-stream",
        "--max-seqs",
        str(slots),
        "--max-context",
        "32768",
        "--ignore-eos",
        "--max-batch-tokens",
        "4096",
        "--prefill-batch-min",
        "1536",
        "--mtp-k",
        str(k),
    ]


def quantiles(seq):
    a = sorted(seq)
    return {
        key: round(a[math.ceil(len(a) * q) - 1], 6) if a else None
        for key, q in [("p50", 0.5), ("p95", 0.95), ("p99", 0.99)]
    }


def stats_delta(a, b, elapsed, expected):
    assert b["running"] == b["waiting"] == 0 and b["preemptions"] == 0
    assert b["output_tokens"] - a["output_tokens"] == expected
    steps = {k: count - a["steps"][k] for k, count in b["steps"].items()}
    rows = b["rows"]["decode"] - a["rows"]["decode"]
    return {
        "steps": steps,
        "decode_batch": rows / (steps["decode"] + steps["mixed"]),
        "host_pct": {
            k: 100 * (v - a["host_seconds"][k]) / elapsed for k, v in b["host_seconds"].items()
        },
    }


def save(file, path, k, c, rep, n, length, out, elapsed, **metrics):
    row = dict(
        path=path,
        step_ms=int(os.environ["S789_MS"]),
        k=k,
        c=c,
        rep=rep,
        requests=n,
        prompt=length,
        output=out,
        seconds=elapsed,
        tok_s=n * out / elapsed,
        **metrics,
    )
    print(json.dumps(row, separators=(",", ":")), file=file, flush=True)
    print(path, k, c, rep, length, round(row["tok_s"]), flush=True)


class Probe:
    """Observe times on the receiving side of the real Python Worker."""

    def __init__(self, worker):
        self.reset()
        submit = worker.submit
        dispatch = worker._dispatch

        async def timed(job, params):
            job.submit_at = now()
            await submit(job, params)

        def receive(event):
            if event["type"] == "step":
                self.flush.append((now() - event["t"]) * 1000)
                return
            job = worker.requests.get(event["id"])
            if job:
                kind = event["type"]
                t = now()
                if kind == "accepted":
                    job.accept_at = t
                    self.accept.append((t - job.submit_at) * 1000)
                elif kind == "admitted":
                    self.admit.append((t - job.accept_at) * 1000)
                elif kind == "token":
                    prev = job.last_token
                    dispatch(event)
                    t = job.last_token
                    if prev is None:
                        self.first.append((t - job.started) * 1000)
                    else:
                        self.itl.append((t - prev) * 1000)
                    return
            dispatch(event)

        worker.submit = timed
        worker._dispatch = receive

    def reset(self):
        self.flush = []
        self.accept, self.admit, self.first, self.itl = [], [], [], []

    def summary(self):
        return {
            name + "_ms": quantiles(getattr(self, name))
            for name in ("accept", "admit", "first", "itl", "flush")
        }
