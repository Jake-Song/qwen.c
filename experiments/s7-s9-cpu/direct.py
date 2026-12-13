"""R0, R1 and long JSONL bursts with a native CPU worker."""

import asyncio
import fcntl
import json
import os
import subprocess
import tempfile

from common import GRID, TOKEN, Probe, encode, inputs, now, save, stats_delta, worker

from serving.metrics import Metrics
from serving.worker import Worker


def offline(f, data, k, c, rep):
    n = c
    payload = b"".join(
        encode({"id": i, "input_ids": x["ids"], "max_new_tokens": 32}) + b"\n"
        for i, x in enumerate(data[:n])
    )
    with tempfile.NamedTemporaryFile() as metrics:
        proc = subprocess.run(
            worker(k, c) + ["--warmup", "--metrics", metrics.name],
            input=payload,
            capture_output=True,
            check=True,
        )
        (trial,) = json.load(metrics)["trials"]
    rows = [json.loads(x) for x in proc.stdout.splitlines()]
    assert len(rows) == n and {r["id"] for r in rows} == set(range(n))
    assert all(r["output_ids"] == [TOKEN] * 32 and r["finish_reason"] == "length" for r in rows)
    assert trial["max_active"] == c and trial["output_tokens"] == 32 * n
    save(
        f,
        "R0",
        k,
        c,
        rep,
        n,
        512,
        32,
        trial["seconds"],
        steps=trial["steps"],
        max_active=trial["max_active"],
        decode_hist=trial["decode_batch_histogram"],
    )


async def run(args, data, f):
    os.sched_setaffinity(0, {0, 1, 2, 3})
    os.environ["S789_WORKER_CPU"] = "4"
    for k in [0, 3]:
        await run_depth(args, data, f, k)


async def run_depth(args, data, f, k):
    w = Worker(worker(k) + ["--serve"], 256, 64, Metrics())
    probe = Probe(w)
    await w.start()
    try:
        pipe_bytes = fcntl.fcntl(
            w.process.stdin.transport.get_extra_info("pipe"), fcntl.F_GETPIPE_SZ
        )

        async def batch(c, rep, length=512, out=32):
            n = c
            params = [
                {"input_ids": x["ids"] * (length // 512), "max_new_tokens": out, "temperature": 0}
                for x in data[:n]
            ]

            async def stream(i):
                job = w.reserve()
                try:
                    await w.submit(job, params[i])
                    for _ in range(out):
                        msg = await job.events.get()
                        assert msg["type"] == "token" and msg["token"] == TOKEN
                    assert (await job.events.get())["reason"] == "length"
                finally:
                    w.release(job)

            pending = iter(range(n))

            async def lane():
                for i in pending:
                    await stream(i)

            a = await w.stats()
            probe.reset()
            start = now()
            await asyncio.gather(*(lane() for _ in range(c)))
            elapsed = now() - start
            b = await w.stats()
            assert len(probe.first) == len(probe.accept) == len(probe.admit) == n
            assert len(probe.flush) == sum(b["steps"].values()) - sum(a["steps"].values())
            save(
                f,
                "R1" if length == 512 else "WB",
                k,
                c,
                rep,
                n,
                length,
                out,
                elapsed,
                pipe_bytes=pipe_bytes,
                **stats_delta(a, b, elapsed, n * out),
                **probe.summary(),
                accept_order_ms=[round(x, 4) for x in probe.accept] if length > 512 else [],
            )

        await batch(4, 0, out=8)
        for rep in [1] if args.smoke else [1, 2, 3]:
            for c in [4] if args.smoke else GRID[::-1] if rep == 2 else GRID:
                offline(f, data, k, c, rep)
                await batch(c, rep)
            for length in (8192, 16384, 30720):
                for c in [8] if args.smoke else [8, 16, 32]:
                    await batch(c, rep, length, 32)
    finally:
        await w.close()


if __name__ == "__main__":
    args, _, data = inputs()
    with open(f"build/direct-{args.ms}" + ("-smoke" if args.smoke else "") + ".jsonl", "w") as f:
        asyncio.run(run(args, data, f))
