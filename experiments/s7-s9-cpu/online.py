"""CPU-only loopback measurements. The ID endpoint is private to this benchmark."""

import asyncio
import itertools
import json
import os
import socket
import sys
from contextvars import ContextVar
from time import process_time

import aiohttp
import uvicorn
from common import GRID, TOKEN, Probe, encode, inputs, now, quantiles, save, stats_delta, worker
from pydantic import BaseModel

from serving.app import Completion, StreamOptions, create_app


class IdBody(BaseModel):
    model: str
    prompt: list[int]
    max_tokens: int
    stream: bool
    stream_options: StreamOptions
    max_completion_tokens: None = None
    temperature: float = 0
    seed: None = None


class IdResponse(Completion):
    async def prepare(self, job):
        return await self.prepare_ids(job, self.chat.prompt)


def serve(fd, k, model):
    os.sched_setaffinity(0, {6, 7, 8, 9})
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    app = create_app("qwen35", worker(k) + ["--serve"], lambda: tokenizer)
    w = app.state.worker
    probe = Probe(w)
    clock = ContextVar("reserve")
    reserve = w.reserve
    render = tokenizer.apply_chat_template
    waits, renders, lags = [], [], []

    def start_request():
        job = reserve()
        clock.set(job.started)
        return job

    def template(*args, **kwargs):
        t = now()
        waits.append((t - clock.get()) * 1000)
        ids = render(*args, **kwargs)
        renders.append((now() - t) * 1000)
        return ids

    tokenizer.apply_chat_template = template
    w.reserve = start_request

    @app.post("/v1/completions")
    async def ids(body: IdBody):
        return IdResponse(body, w, tokenizer)

    async def heartbeat():
        while True:
            t = now()
            await asyncio.sleep(0.005)
            lags.append(max(0, 1000 * (now() - t) - 5))

    state = {}

    @app.get("/start/{path}")
    async def start(path: str):
        assert not w.requests
        w.dispatch_batch = 16 if path in ("R3c", "R3b") else 1
        app.state.sse_coalesce = path == "R3c"
        state["a"] = await w.stats()
        probe.reset()
        waits.clear()
        renders.clear()
        lags.clear()
        state["task"] = asyncio.create_task(heartbeat())
        state["cpu"] = process_time()
        return True

    @app.get("/end")
    async def end():
        cpu = process_time() - state["cpu"]
        state["task"].cancel()
        b = await w.stats()
        assert not w.requests
        return dict(
            a=state["a"],
            b=b,
            cpu=cpu,
            server_tokens=len(probe.itl) + len(probe.first),
            accepted=len(probe.accept),
            n_flush=len(probe.flush),
            loop_ms=quantiles(lags),
            n_lag=len(lags),
            render_ms=quantiles(renders),
            reserve_to_thread_ms=quantiles(waits),
            rendered=len(renders),
            **probe.summary(),
        )

    config = uvicorn.Config(app, access_log=False, log_level="warning")
    uvicorn.Server(config).run(sockets=[socket.socket(fileno=fd)])


async def stream(client, url, payload, expected, out):
    chunks, times = [], []
    start = now()
    finish = usage = None
    done = False
    async with client.post(url, data=payload, headers={"Content-Type": "application/json"}) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            t = now()
            if not raw.startswith(b"data:"):
                continue
            event = raw[5:].strip()
            if event == b"[DONE]":
                done = True
                continue
            obj = json.loads(event)
            assert "error" not in obj, obj
            usage = obj.get("usage") or usage
            for choice in obj["choices"]:
                piece = choice["delta"].get("content")
                if piece:
                    chunks.append(piece)
                    times.append(t)
                finish = choice["finish_reason"] or finish
    assert done and finish == "length" and "".join(chunks) == expected
    assert (usage["completion_tokens"], usage["prompt_tokens"]) == (out, 512)
    return (times[0] - start) * 1000, [(b - a) * 1000 for a, b in itertools.pairwise(times)]


async def sweep(f, args, t, data):
    os.sched_setaffinity(0, {12, 13, 14, 15})
    for k in [0, 3]:
        await run_depth(f, args, t, data, k)


async def run_depth(f, args, t, data, k):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}"
        fd = sock.fileno()
        proc = await asyncio.create_subprocess_exec(
            sys.executable, __file__, "server", str(fd), str(k), args.model, pass_fds=(fd,)
        )
        try:
            connector = aiohttp.TCPConnector(limit=0, keepalive_timeout=2)
            async with aiohttp.ClientSession(
                connector=connector, timeout=aiohttp.ClientTimeout(total=30)
            ) as client:

                async def get(path):
                    async with client.get(base + path) as res:
                        res.raise_for_status()
                        return await res.json()

                for _ in range(300):
                    assert proc.returncode is None
                    try:
                        if (await get("/ready"))["ready"]:
                            break
                    except aiohttp.ClientConnectionError:
                        await asyncio.sleep(0.1)
                else:
                    raise TimeoutError("API startup")

                async def batch(path, c, rep, out):
                    expected = t.backend_tokenizer.decode([TOKEN] * out, skip_special_tokens=True)
                    url = base + ("/v1/completions" if path == "R2" else "/v1/chat/completions")
                    body = {
                        "model": "qwen35",
                        "max_tokens": out,
                        "temperature": 0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    payload = [
                        encode(
                            dict(body, prompt=x["ids"])
                            if path == "R2"
                            else dict(body, messages=x["messages"])
                        )
                        for x in data[:c]
                    ]
                    await get("/start/" + path)
                    start = now()
                    replies = await asyncio.gather(
                        *(stream(client, url, p, expected, out) for p in payload)
                    )
                    elapsed = now() - start
                    m = await get("/end")
                    diff = stats_delta(m.pop("a"), m.pop("b"), elapsed, c * out)
                    assert m["server_tokens"] == c * out and m["accepted"] == c
                    assert m["rendered"] == (0 if path == "R2" else c)
                    assert m["n_flush"] == sum(diff["steps"].values())
                    gaps = [x for _, g in replies for x in g]
                    save(
                        f,
                        path,
                        k,
                        c,
                        rep,
                        c,
                        512,
                        out,
                        elapsed,
                        **diff,
                        **m,
                        api_cores=m["cpu"] / elapsed,
                        client_first_ms=quantiles(a for a, _ in replies),
                        content_gap_ms=quantiles(gaps),
                        events=c + len(gaps),
                    )

                for path in ("R3", "R2", "R3c"):
                    await batch(path, 16, 0, 8)
                for rep in [1] if args.smoke else [1, 2, 3]:
                    for c in (
                        [116] if args.smoke or args.confirm else GRID[::-1] if rep == 2 else GRID
                    ):
                        paths = ["R2", "R3", "R3c"]
                        if c in [64, 116]:
                            paths.append("R3b")
                        for path in paths[rep - 1 :] + paths[: rep - 1]:
                            await batch(path, c, rep, 256 if args.confirm else 32)
        finally:
            if proc.returncode is None:
                proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=15)


if __name__ == "__main__":
    if sys.argv[1:2] == ["server"]:
        serve(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        args, t, data = inputs(online=True)
        with open(
            f"build/{'confirm' if args.confirm else 'online'}-{args.ms}"
            + ("-smoke" if args.smoke else "")
            + ".jsonl",
            "w",
        ) as f:
            asyncio.run(sweep(f, args, t, data))
