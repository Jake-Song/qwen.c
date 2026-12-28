"""Run the production scheduler, IPC and HTTP application with a small CPU test engine."""

import argparse
import asyncio
import json
import os
import select
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_test_binary(binary, sources):
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-pthread",
            "-Isrc",
            "-Ithird_party",
            *sources,
            "tests/serving_engine.cpp",
            "-o",
            str(binary),
        ],
        cwd=ROOT,
        check=True,
    )


def build_worker(directory):
    binary = directory / "qwen35"
    host_sources = [
        path for path in sorted((ROOT / "src").glob("*.cpp")) if path.name != "checkpoint.cpp"
    ]
    build_test_binary(binary, host_sources)
    return [
        str(binary),
        "--serve",
        "--model",
        "fixture",
        "--max-seqs",
        "2",
        "--max-batch-tokens",
        "8",
        "--max-context",
        "256",
        "--memory-fraction",
        "1",
        "--max-waiting",
        "1",
    ]


def check_slot_defaults(binary, directory):
    metrics = directory / "slots.json"
    requests = "".join(
        json.dumps({"id": i, "input_ids": [6], "max_new_tokens": 2}) + "\n" for i in range(110)
    )
    for flags, expected in [
        ([], 80),
        (["--flash-attention"], 106),
        (["--flash-attention", "--profile-moe"], 80),
        (["--max-seqs", "96", "--flash-attention"], 96),
    ]:
        subprocess.run(
            [binary, "--model", "fixture", "--metrics", str(metrics), *flags],
            input=requests,
            text=True,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        report = json.loads(metrics.read_text())
        assert report["slots"] == expected, (flags, report["slots"])
        if "--profile-moe" in flags:
            assert report["trials"][0]["moe_profile"]


def check_mtp_scheduler(binary, directory):
    jobs = [
        {"id": i, "input_ids": [token] * length, "max_new_tokens": limit}
        for i, (token, length, limit) in enumerate([(6, 2, 19), (1, 11, 9), (6, 1, 2),
                                                   (6, 9, 25), (1, 1, 1), (6, 4, 12)])
    ]
    data = "".join(json.dumps(r) + "\n" for r in jobs)
    reference = None
    for k, scheduler in [(0, []), (1, []), (2, []), (3, []), (6, []), (8, []),
                         (3, ["--prefill-batch-min", "7"]),
                         (3, ["--longest-output-first"])]:
        metrics = directory / "mtp.json"
        cmd = [binary, "--model", "fixture", "--max-seqs", "3", "--max-batch-tokens", "7",
               "--mtp-k", str(k), "--metrics", str(metrics), *scheduler]
        proc = subprocess.run(cmd, input=data, capture_output=True, text=True, check=True)
        outputs = {r["id"]: (r["output_ids"], r["finish_reason"])
                   for r in map(json.loads, proc.stdout.splitlines())}
        if k == 0:
            reference = outputs
        else:
            assert outputs == reference
            trial, = json.loads(metrics.read_text())["trials"]
            stats = trial["mtp"]
            assert len(stats["proposed_by_depth"]) == max(3, k)
            assert all(stats["accepted_by_depth"][d] > 0 for d in range(min(k, 3)))
            for d in range(k):
                assert stats["accepted_by_depth"][d] <= stats["eligible_by_depth"][d]
                assert stats["eligible_by_depth"][d] <= stats["proposed_by_depth"][d]
            assert sum(stats["accepted_by_depth"]) < sum(stats["proposed_by_depth"])
        assert outputs[1] == ([2, 3, 4, 5], "eos") and outputs[3] == ([6] * 25, "length")


    requests = [dict(id=i, input_ids=[6], max_new_tokens=n) for i, n in enumerate([2, 5, 5, 1])]
    data = "".join(json.dumps(request) + "\n" for request in requests)
    proc = subprocess.run(
        [binary, "--model", "fixture", "--max-seqs", "1", "--longest-output-first"],
        input=data, capture_output=True, text=True, check=True,
    )
    assert [json.loads(line)["id"] for line in proc.stdout.splitlines()] == [1, 2, 0, 3]


async def check_native(command):
    proc = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    events = []

    async def send(op, ident, **fields):
        proc.stdin.write(json.dumps({"op": op, "id": ident, **fields}).encode() + b"\n")
        await proc.stdin.drain()

    async def until(kind, ident=None):
        while line := await asyncio.wait_for(proc.stdout.readline(), 5):
            event = json.loads(line)
            events.append(event)
            if event["type"] == kind and event.get("id") == ident:
                return event
        raise AssertionError(f"worker exited before {kind} {ident}")

    async def submit(ident, prompt, limit, **fields):
        await send("submit", ident, input_ids=prompt, max_new_tokens=limit, **fields)

    try:
        ready = await until("ready")
        assert ready["slots"] == 2
        await submit("a", [6], 220)
        await until("token", "a")
        # A frame spanning two reads must not block an active decode while incomplete.
        proc.stdin.write(b'{"op":"stats","id":' + b" " * 65536)
        await proc.stdin.drain()
        await until("token", "a")
        proc.stdin.write(b'"fragment"}\n')
        await proc.stdin.drain()
        assert (await until("stats", "fragment"))["running"] == 1
        await submit("b", [6], 220)
        await until("token", "b")
        await send("stats", "active")
        stats = await until("stats", "active")
        assert stats["running"] == 2 and stats["free_slots"] == 0
        # Every token event precedes the stats reply that counted it.
        assert stats["output_tokens"] == sum(e["type"] == "token" for e in events)
        assert stats["rows"]["prefill"] == 2 and stats["rows"]["decode"] > 0
        assert sum(stats["steps"].values()) >= 3
        # The test engine sleeps 12 ms per step.
        assert sum(stats["engine_seconds"].values()) >= 0.012 * sum(stats["steps"].values())
        assert min(stats["host_seconds"].values()) >= 0
        mtp = stats["mtp"]
        assert len(mtp["proposed_by_depth"]) == max(3, mtp["depth"])
        assert (mtp["verification_rounds"] > 0) == (mtp["depth"] > 0)
        assert (stats["rows"]["draft"] > 0) == (mtp["depth"] > 0)

        await submit("queued", [1], 8)
        await submit("overflow", [6], 5)
        assert (await until("error", "overflow"))["code"] == "queue_full"
        await send("cancel", "queued")
        assert (await until("finish", "queued"))["reason"] == "cancelled"
        assert not any(e["type"] == "token" and e["id"] == "queued" for e in events)

        await submit("invalid", [99], 10)
        assert (await until("error", "invalid"))["code"] == "invalid_request"
        await submit("replacement", [1] * 19, 8, report_queue_time=True)
        await until("accepted", "replacement")
        await asyncio.sleep(0.02)
        await send("cancel", "a")
        assert (await until("finish", "a"))["reason"] == "cancelled"
        assert (await until("admitted", "replacement"))["queue_seconds"] >= 0.01
        # Prefill spans several steps in the freed slot while b keeps decoding.
        assert (await until("finish", "replacement"))["reason"] == "eos"
        tokens = [e["token"] for e in events if e["type"] == "token" and e["id"] == "replacement"]
        assert tokens == [2, 3, 4, 5], tokens
        await send("cancel", "b")
        assert (await until("finish", "b"))["reason"] == "cancelled"
        await send("stats", "idle")
        stats = await until("stats", "idle")
        assert (stats["waiting"], stats["running"]) == (0, 0)
        assert (stats["free_slots"], stats["free_pages"]) == (ready["slots"], ready["pages"])

        await submit("last", [6], 3)
        proc.stdin.close()
        assert (await until("finish", "last"))["reason"] == "length"
        assert await asyncio.wait_for(proc.wait(), 5) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def check_pipeline(command):
    from prefix_cache import worker

    async def replay(depth, sync):
        flags = ["--max-seqs", "4", "--max-batch-tokens", "13", "--mtp-k", str(depth)]
        if sync:
            flags.append("--sync-steps")
        async with worker(command + flags, False) as client:
            jobs = [
                ("decode", [6], 29, 0.0),
                ("eos", [1], 8, 0.0),
                ("chunked", [6] * 37, 21, 0.0),
                ("seeded", [3] * 6, 21, 0.7),
            ]
            await client.send([
                dict(op="submit", id=key, input_ids=prompt, max_new_tokens=limit,
                     temperature=temp, seed=937)
                for key, prompt, limit, temp in jobs
            ])
            events = []
            done = 0
            while done < len(jobs):
                event = await client.read()
                assert event["type"] != "error", event
                events.append(event)
                done += event["type"] == "finish"
            # Reuse slots after early EOS. All anchors must come from the new prompts.
            again = await client.generate([("reuse", [6, 6], 18)])
            stats = await client.stats()
            pipe = stats["pipeline"]
            assert pipe["enabled"] == (not sync)
            if sync:
                assert pipe["plans_built"] == pipe["plans_used"] == 0
            else:
                assert 0 < pipe["plans_used"] <= pipe["plans_built"]
            assert stats["steps"]["mixed"] > 0
            mtp = stats["mtp"]
            if depth:
                assert 0 < sum(mtp["accepted_by_depth"]) < sum(mtp["eligible_by_depth"])
            return (
                events, again, stats["steps"], stats["rows"], stats["output_tokens"],
                mtp["proposed_by_depth"], mtp["eligible_by_depth"], mtp["accepted_by_depth"],
            )

    for depth in (0, 1, 3, 8):
        reference = await replay(depth, True)
        actual = await replay(depth, False)
        assert actual == reference, f"pipeline diverged at MTP depth {depth}"
    print("Pipelined and synchronous results match for K=0,1,3,8")


def check_input_burst(command):
    # Wrap the ring repeatedly while a decode is active, then drain a final unterminated line.
    start = b'{"op":"submit","id":"run","input_ids":[6],"max_new_tokens":5}\n'
    burst = b"".join(
        b'{"op":"submit","id":"%d","input_ids":[1],"max_new_tokens":0}\n' % i
        for i in range(1024)
    )
    bad = b"\n \t\r\n{\n" + b"x" * 70000 + b"\n"
    last = b'{"op":"submit","id":"last","input_ids":[6],"max_new_tokens":2}'
    proc = subprocess.run(
        command, input=start + burst + bad + last, stdout=subprocess.PIPE, check=True, timeout=15
    )
    events = [json.loads(line) for line in proc.stdout.splitlines()]
    accepted = [e["id"] for e in events if e["type"] == "accepted"]
    assert accepted == ["run", *map(str, range(1024)), "last"]
    errors = [e for e in events if e["type"] == "error"]
    assert len(errors) == 2 and all(e["code"] == "invalid_request" for e in errors)
    assert "line limit" in errors[1]["message"]
    tokens = [e["id"] for e in events if e["type"] == "token"]
    assert tokens == ["run"] * 5 + ["last"] * 2
    # Each step gets a turn even when the producer can continuously refill the ring.
    count = 0
    for e in events:
        if e["type"] == "accepted":
            count += 1
        if e["type"] == "token" and e["id"] == "run":
            assert count <= 16
            count = 0
    assert events[-1] == {"type": "finish", "id": "last", "reason": "length"}


async def check_input_shutdown(command, saturate):
    # Hold the mock engine in step() while the reader drains several pipe capacities.
    # Fail that step with stdin still open, both with an idle reader and a full ring.
    gate, release = os.pipe()
    try:
        proc = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            pipesize=4096,
            pass_fds=(gate,),
            env=dict(os.environ, QWEN_TEST_FAIL_STEP_FD=str(gate)),
        )
        try:
            assert json.loads(await proc.stdout.readline())["type"] == "ready"
            proc.stdin.transport.set_write_buffer_limits(high=0)
            proc.stdin.write(b'{"op":"submit","id":"a","input_ids":[6],"max_new_tokens":2}\n')
            assert json.loads(await proc.stdout.readline())["type"] == "accepted"
            proc.stdin.write(b'{"op":"stats","id":"probe"}' + b" " * 65000 + b"\n")
            await proc.stdin.drain()
            if saturate:
                proc.stdin.write(b'{"op":"stats","id":"s"}\n' * 1024)
                await asyncio.sleep(0.05)
                assert proc.stdin.transport.get_write_buffer_size() > 0
            os.write(release, b"x")
            assert await proc.wait() == 1
            assert b"test step failure" in await proc.stderr.read()
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            proc.stdin.close()
    finally:
        os.close(gate)
        os.close(release)


def check_output_pressure(command, disconnect):
    # A 4 KiB pipe cannot hold even the first response batch. Pause the receiver
    # across multiple ring wraps, then read every event or disconnect it entirely.
    ident = '한글"\\\n' + "x" * 9000
    request = dict(op="submit", id=ident, input_ids=[6], max_new_tokens=2, report_queue_time=True)
    queries = [dict(op="stats", id=str(i)) for i in range(512)]
    with tempfile.TemporaryFile() as source:
        for item in [request, *queries]:
            source.write(json.dumps(item).encode() + b"\n")
        source.seek(0)
        with subprocess.Popen(
            command, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            pipesize=4096, bufsize=0,
        ) as proc:
            try:
                assert json.loads(proc.stdout.readline())["type"] == "ready"
                assert select.select([proc.stdout], [], [], 5)[0]
                time.sleep(0.1)
                assert proc.poll() is None
                if disconnect:
                    proc.stdout.close()
                    assert proc.wait(timeout=5) == 1
                    assert b"write stdout" in proc.stderr.read()
                    return
                raw, stderr = proc.communicate(timeout=10)
                assert proc.returncode == 0, stderr
            finally:
                if proc.poll() is None:
                    proc.kill()
    events = [json.loads(line) for line in raw.splitlines()]
    assert [e["type"] for e in events if e["id"] == ident] == [
        "accepted", "admitted", "token", "token", "finish"
    ]
    seen = tokens = 0
    for event in events:
        if event["type"] == "token":
            tokens += 1
        elif event["type"] == "stats":
            assert event["id"] == str(seen) and event["output_tokens"] == tokens
            seen += 1
    assert seen == len(queries) and tokens == 2


def check_output_shutdown(command, engine_failure):
    # Neither an idle input consumer nor a blocked stdout writer may prevent shutdown.
    gate, release = os.pipe()
    try:
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pipesize=4096,
            pass_fds=(gate,),
            env=dict(os.environ, QWEN_TEST_FAIL_STEP_FD=str(gate)),
        ) as proc:
            try:
                assert json.loads(proc.stdout.readline())["type"] == "ready"
                if engine_failure:
                    # The engine must reach step() while the accepted event is still blocked.
                    event = dict(op="submit", id="x" * 9000, input_ids=[6], max_new_tokens=2)
                    proc.stdin.write(json.dumps(event).encode() + b"\n")
                    proc.stdin.flush()
                    assert select.select([proc.stdout], [], [], 5)[0]
                    os.write(release, b"x")
                    expected = b"test step failure"
                else:
                    proc.stdout.close()
                    proc.stdin.write(b'{"op":"stats","id":"idle"}\n')
                    proc.stdin.flush()
                    expected = b"write stdout"
                assert proc.wait(timeout=5) == 1
                assert expected in proc.stderr.read()
            finally:
                if proc.poll() is None:
                    proc.kill()
    finally:
        os.close(gate)
        os.close(release)


def check_tokenizer_cache():
    from unittest.mock import MagicMock, patch

    from serving.tokenizer import AutoTokenizer, load_tokenizer

    raw = MagicMock(all_special_tokens=["<end>"], all_special_ids=[7])
    raw.get_vocab.return_value = {"word": 3, "<end>": 7}
    other = MagicMock()
    other.get_vocab.return_value = {"word": 42}
    with patch.object(AutoTokenizer, "from_pretrained", side_effect=[raw, other]) as load:
        tokenizer = load_tokenizer("fixture")
        load.assert_called_once_with("fixture", local_files_only=True)
        second = load_tokenizer("other")

    vocab = tokenizer.get_vocab()
    assert vocab == {"word": 3, "<end>": 7}
    assert tokenizer.get_vocab() is vocab
    raw.get_vocab.assert_called_once_with()
    try:
        vocab["word"] = 9
    except TypeError:
        pass
    else:
        raise AssertionError("cached vocabulary must be read-only")
    assert tokenizer.all_special_tokens == ("<end>",)
    assert tokenizer.all_special_ids == (7,)
    assert tokenizer.backend_tokenizer is raw.backend_tokenizer
    assert tokenizer.apply_chat_template is raw.apply_chat_template
    assert len(tokenizer) == len(raw)
    assert tokenizer("word") is raw.return_value
    assert second.get_vocab()["word"] == 42
    assert tokenizer.get_vocab()["word"] == 3


def tokenizer_fixture():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocabulary = {
        "[UNK]": 0,
        "short": 1,
        "<0xED>": 2,
        "<0x95>": 3,
        "<0x9C>": 4,
        "[EOS]": 5,
        "long": 6,
    }
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.decoder = decoders.ByteFallback()
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="[EOS]",
        unk_token="[UNK]",
        chat_template="{{ messages[-1].content }}",
    )


async def request(app, path, payload=None, on_chunk=None):
    # Drive ASGI directly so a test can stall one client's writes or inject a disconnect.
    inbound = asyncio.Queue()
    await inbound.put(
        {"type": "http.request", "body": json.dumps(payload).encode() if payload else b""}
    )
    status = None
    body = bytearray()

    async def send(event):
        nonlocal status
        if event["type"] == "http.response.start":
            status = event["status"]
        else:
            chunk = event.get("body", b"")
            body.extend(chunk)
            if on_chunk and chunk:
                await on_chunk(chunk, inbound)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST" if payload else "GET",
        "path": path,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "scheme": "http",
    }
    await asyncio.wait_for(app(scope, inbound.get, send), 10)
    return status, bytes(body)


def load_benchmark():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "benchmark_serving", ROOT / "tools/benchmark_serving.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sse_data(body):
    return [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]


def check_preemption_parity(binary, directory):
    # With four group blocks for two requests, both cross a boundary after emitting tokens.
    # Replaying must preserve teacher inputs, RNG offsets and every already-written logit row.
    block = 1088
    for depth in (0, 3):
        jobs = [
            {
                "id": i,
                "input_ids": [1, 3, 2, 6] * ((2 * block - 8) // 4),
                "max_new_tokens": 23,
                "temperature": 0.7,
                "seed": 73 + i,
            }
            for i in range(4)
        ]
        jobs[1]["teacher_ids"] = [i % 7 for i in range(23)]
        data = "".join(json.dumps(row) + "\n" for row in jobs)
        reference = None
        for fraction in ("1", "0.5"):
            dump = directory / f"preemption-{depth}-{fraction}"
            report = directory / "preemption.json"
            args = [
                binary,
                "--model",
                "fixture",
                "--max-context",
                str(4 * block),
                "--max-seqs",
                "2",
                "--max-batch-tokens",
                str(4 * block),
                "--mtp-k",
                str(depth),
                "--ignore-eos",
                "--dump-logits",
                str(dump),
                "--metrics",
                str(report),
                "--memory-fraction",
                fraction,
            ]
            proc = subprocess.run(
                args, input=data, text=True, capture_output=True, check=True, timeout=15
            )
            outputs = {row["id"]: row for row in map(json.loads, proc.stdout.splitlines())}
            assert len(outputs) == len(jobs)
            logits = [(dump / f"{i}.f32").read_bytes() for i in range(len(jobs))]
            assert all(len(row) == 23 * 7 * 4 for row in logits)
            trial = json.loads(report.read_text())["trials"][0]
            if reference is None:
                assert trial["preemptions"] == 0
                reference = outputs, logits
            else:
                assert trial["preemptions"] > 0 and trial["recomputed_tokens"] > 0
                assert (outputs, logits) == reference


async def check_stream_preemption(command):
    from prefix_cache import worker

    block = 1088
    for shared in (0, block):
        flags = [
            "--max-context",
            str(shared + 64 if shared else 4 * block),
            "--max-batch-tokens",
            str(4 * block),
            "--memory-fraction",
            "0.5",
            "--mtp-k",
            "3",
        ]
        async with worker(command + flags, bool(shared)) as client:
            if shared:
                await client.generate([("seed", [6] * (shared + 1), 1)])
            length = shared + 16 if shared else 2 * block - 8
            jobs = [(key, [6] * length, 23) for key in ("first", "second")]
            rows = await client.generate(jobs)
            assert all(
                row["tokens"] == [6] * 23 and row["cached"] == shared for row in rows.values()
            )
            stats = await client.stats()
            if shared:
                # The live KV allocation can reuse a single cached GDN group.
                assert stats["preemptions"] == stats["recomputed_tokens"] == 0
                assert stats["prefix_cache"]["gdn_evictions"] == [1, 0, 0]
                assert stats["prefix_cache"]["attention_evictions"] == 0
            else:
                assert stats["preemptions"] == 1 and stats["recomputed_tokens"] > 0
            assert stats["output_tokens"] == 46 + bool(shared)
            assert stats["suspended"] == stats["waiting"] == stats["running"] == 0
            free_blocks = 2 if shared else 4
            assert stats["free_slots"] == 2 and stats["free_pages"] == free_blocks * (block // 16)
            assert stats["prefix_cache"]["cached_tokens"] == 2 * shared


def check_parity(binary, model, depth=0):
    """Compare streamed IDs with CLI generation on identical greedy single-request steps."""
    command = [
        binary,
        "--model",
        str(model),
        "--max-seqs",
        "1",
        "--max-context",
        "64",
        "--max-batch-tokens",
        str(max(4, depth + 1)),
        "--mtp-k",
        str(depth),
    ]
    if depth:
        command.append("--ignore-eos")
    job = {"id": "parity", "input_ids": [6, 1, 2, 3, 4, 2, 1],
           "max_new_tokens": 32 if depth else 8}

    def run(args, payload):
        process = subprocess.run(
            args, input=json.dumps(payload) + "\n", stdout=subprocess.PIPE, text=True, check=True
        )
        return [json.loads(line) for line in process.stdout.splitlines()]

    (expected,) = run(command, job)
    events = run([*command, "--serve"], {**job, "op": "submit"})
    if depth:
        baseline = run([*command, "--serve", "--sync-steps"], {**job, "op": "submit"})
        assert baseline == events
    assert events[0]["type"] == "ready" and events[1]["type"] == "accepted"
    assert [e["token"] for e in events[2:-1]] == expected["output_ids"]
    assert events[-1] == {"type": "finish", "id": job["id"], "reason": expected["finish_reason"]}


async def check_http_cache(command):
    from serving.app import create_app

    app = create_app(
        "fixture",
        command + ["--prefix-cache", "--max-context", "2048", "--max-batch-tokens", "512"],
        tokenizer_fixture,
    )
    body = {
        "model": "fixture",
        "max_tokens": 4,
        "messages": [{"role": "user", "content": " ".join(["long"] * 1089)}],
    }
    async with app.router.lifespan_context(app):
        for index, stream in enumerate([False, True, False]):
            payload = {**body, "stream": stream}
            if stream:
                payload["stream_options"] = {"include_usage": True}
            status, raw = await request(app, "/v1/chat/completions", payload)
            assert status == 200, raw
            result = json.loads(sse_data(raw)[-2]) if stream else json.loads(raw)
            usage = result["usage"]
            assert usage["prompt_tokens"] == 1089
            assert usage["prompt_tokens_details"]["cached_tokens"] == (1088 if index else 0)
        status, metrics = await request(app, "/metrics")
        assert status == 200 and b"qwen_worker_prefix_cache_cached_tokens_total 2176.0" in metrics
        for group in (b"attention", b"gdn_0", b"gdn_1", b"gdn_2"):
            assert b'qwen_worker_prefix_cache_blocks{group="' + group + b'"} 1.0' in metrics


async def check_coalescing(command):
    from serving.app import ChatRequest, Completion, create_app
    from serving.worker import Generation

    body = ChatRequest(
        model="fixture", messages=[{"role": "user", "content": "short"}],
        stream=True, stream_options={"include_usage": True}, max_tokens=8,
    )
    app = create_app("fixture", command, tokenizer_fixture, dispatch_batch=16, sse_coalesce=True)
    async with app.router.lifespan_context(app):
        assert app.state.worker.dispatch_batch == 16
        status, raw = await request(app, "/v1/chat/completions", body.model_dump())
        assert status == 200 and sse_data(raw)[-1] == "[DONE]"
        # Put a split UTF-8 character and ordinary pieces in a single burst, with finish
        # already queued. A live worker alone cannot guarantee those arrival boundaries.
        for merge in [False, True]:
            job = Generation(16)
            completion = Completion(body, app.state.worker, app.state.tokenizer, coalesce=merge)
            events = completion.stream(job, {}, 1)
            await anext(events)  # role
            job.events.put_nowait({"type": "token", "token": 6})
            first = await asyncio.wait_for(anext(events), timeout=1)
            assert json.loads(first[6:])["choices"][0]["delta"]["content"] == "long"
            for token in (2, 3, 4, 6, 6):
                job.events.put_nowait({"type": "token", "token": token})
            job.events.put_nowait({"type": "finish", "reason": "length"})
            chunks = [item async for item in events]
            assert chunks[-1] == "data: [DONE]\n\n"
            assert json.loads(chunks[-2][6:])["usage"]["completion_tokens"] == 6
            assert json.loads(chunks[-3][6:])["choices"][0]["finish_reason"] == "length"
            pieces = [json.loads(item[6:])["choices"][0]["delta"]["content"] for item in chunks[:-3]]
            assert pieces == (["한longlong"] if merge else ["한", "long", "long"]), pieces


async def check_http(command):
    from serving.app import create_app

    app = create_app("fixture", command, tokenizer_fixture, max_pending=8, stream_buffer=4)
    chat = "/v1/chat/completions"

    def prompt(text, limit, stream=False):
        return {
            "model": "fixture",
            "messages": [{"role": "user", "content": text}],
            "max_tokens": limit,
            "stream": stream,
        }

    async def wait_for_free_slots():
        for _ in range(80):
            status, metrics = await request(app, "/metrics")
            assert status == 200
            for line in metrics.decode().splitlines():
                if line.startswith("qwen_free_slots ") and float(line.split()[1]) == 2:
                    return
            await asyncio.sleep(0.015)
        raise AssertionError("cancel did not release the GPU slot")

    async with app.router.lifespan_context(app):
        assert (await request(app, "/ready"))[0] == 200
        status, raw = await request(app, chat, prompt("short", 16))
        result = json.loads(raw)
        assert status == 200 and result["choices"][0]["message"]["content"] == "한", result
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 1 and result["usage"]["completion_tokens"] == 4
        streamed = prompt("short", 16, stream=True) | {"stream_options": {"include_usage": True}}
        status, raw = await request(app, chat, streamed)
        data = sse_data(raw)
        assert status == 200 and data[-1] == "[DONE]", raw
        usage = json.loads(data[-2])
        assert usage["usage"] == result["usage"] and usage["choices"] == []
        choices = [json.loads(item)["choices"][0] for item in data[:-2]]
        assert "".join(choice["delta"].get("content") or "" for choice in choices) == "한"
        assert choices[-1]["finish_reason"] == "stop"
        _, metrics = await request(app, "/metrics")
        lines = metrics.decode().splitlines()
        assert "qwen_queue_wait_seconds_count 2.0" in lines
        assert "qwen_worker_output_tokens_total 8.0" in lines
        assert "qwen_output_tokens_total 8.0" in lines
        for prefix in (
            'qwen_worker_steps_total{kind="prefill"}',
            'qwen_worker_engine_seconds_total{kind="decode"}',
            'qwen_worker_host_seconds_total{phase="output"}',
            'qwen_worker_batch_plans_total{phase="built"}',
            'qwen_worker_batch_plans_total{phase="used"}',
            "process_cpu_seconds_total",
            "qwen_api_event_loop_lag_seconds_count",
        ):
            assert any(line.startswith(prefix) for line in lines), prefix

        # The benchmark's server summary attributes a request's steps and tokens.
        bench = load_benchmark()
        before = bench.parse_metrics(metrics.decode())
        assert (await request(app, chat, prompt("short", 16)))[0] == 200
        after = bench.parse_metrics((await request(app, "/metrics"))[1].decode())
        server = bench.server_delta(before, after)
        worker = server["worker"]
        assert worker["output_tokens"] == 4 and worker["rows"]["prefill"] == 1
        assert sum(worker["steps"].values()) == 4
        assert worker["engine_ms_per_step"]["decode"] >= 12
        assert 0 <= worker["host_fraction_of_busy"] < 1
        assert server["api_process"]["cpu_seconds"] >= 0
        assert server["histograms"]["qwen_api_event_loop_lag_seconds"]["count"] >= 0
        reserved = [app.state.worker.reserve() for _ in range(app.state.worker.max_pending)]
        try:
            assert (await request(app, chat, prompt("short", 1)))[0] == 429
        finally:
            for job in reserved:
                app.state.worker.release(job)
        _, metrics = await request(app, "/metrics")
        assert (
            'qwen_rejected_requests_total{reason="overloaded"} 1.0' in metrics.decode().splitlines()
        )
        assert (await request(app, chat, prompt("long", 257)))[0] in (400, 422)

        async def disconnect(chunk, inbound):
            if b'"long"' in chunk:
                await inbound.put({"type": "http.disconnect"})

        status, partial = await request(
            app, chat, prompt("long", 220, stream=True), on_chunk=disconnect
        )
        assert status == 200 and b"[DONE]" not in partial
        await wait_for_free_slots()

        blocked, release = asyncio.Event(), asyncio.Event()

        async def slow_writer(chunk, inbound):
            if b'"long"' in chunk:
                blocked.set()
                await release.wait()

        slow = asyncio.create_task(
            request(app, chat, prompt("long", 220, stream=True), slow_writer)
        )
        try:
            await asyncio.wait_for(blocked.wait(), 5)
            # A second client can complete while the first client stalls an SSE write.
            status, body = await request(app, chat, prompt("short", 8))
            assert status == 200 and json.loads(body)["choices"][0]["message"]["content"] == "한"
            await wait_for_free_slots()
        finally:
            release.set()
            _, raw = await slow
        data = sse_data(raw)
        assert data[-1] == "[DONE]" and any("error" in json.loads(item) for item in data[:-1])

        async def fail_worker(chunk, inbound):
            if b'"long"' in chunk and app.state.worker.ready:
                app.state.worker.process.terminate()

        _, raw = await request(app, chat, prompt("long", 220, stream=True), on_chunk=fail_worker)
        data = sse_data(raw)
        assert (
            data[-1] == "[DONE]" and json.loads(data[-2])["error"]["code"] == "worker_unavailable"
        )
        assert (await request(app, "/ready"))[0] == 503


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-only", action="store_true", help="run without Python serving dependencies"
    )
    parser.add_argument(
        "--gpu-model", type=Path, help="also compare CLI and worker on this CUDA checkpoint"
    )
    parser.add_argument(
        "--binary", default=str(ROOT / "qwen35"), help="CUDA executable for --gpu-model"
    )
    parser.add_argument(
        "--gpu-mtp-k", type=int, default=0, choices=range(9),
        help="compare pipelined and synchronous MTP with an MTP-capable --gpu-model",
    )
    args = parser.parse_args()
    if args.gpu_mtp_k and not args.gpu_model:
        parser.error("--gpu-mtp-k requires --gpu-model")
    with tempfile.TemporaryDirectory() as tmp:
        allocation_test = Path(tmp) / "kv-allocation"
        build_test_binary(allocation_test, ["src/scheduler.cpp", "tests/kv_allocation.cpp"])
        subprocess.run([allocation_test], check=True, timeout=60)
        command = build_worker(Path(tmp))
        check_slot_defaults(command[0], Path(tmp))
        check_mtp_scheduler(command[0], Path(tmp))
        check_preemption_parity(command[0], Path(tmp))
        asyncio.run(check_stream_preemption(command))
        asyncio.run(check_native(command + ["--mtp-k", "3"]))
        asyncio.run(check_native(command))
        asyncio.run(check_pipeline(command))
        check_input_burst(command)
        for saturate in (False, True):
            asyncio.run(asyncio.wait_for(check_input_shutdown(command, saturate), timeout=10))
        for disconnect in (False, True):
            check_output_pressure(command, disconnect)
        for engine_failure in (False, True):
            check_output_shutdown(command, engine_failure)
        check_parity(command[0], "fixture")
        check_parity(command[0], "fixture", 3)
        from prefix_cache import check_logits
        from prefix_cache import command as prefix_command
        from prefix_cache import verify

        block = 1088
        for flash in (False, True):
            prefix_args = prefix_command(command[0], "fixture", block)
            if flash:
                prefix_args.append("--flash-attention")
            for depth in (0, 3):
                asyncio.run(verify(prefix_args, block, depth))
                check_logits(command[0], "fixture", block, depth, flash)
        print("Native online scheduler checks passed")
        if not args.native_only:
            import sys

            sys.path.insert(0, str(ROOT))
            check_tokenizer_cache()
            asyncio.run(check_http(command))
            asyncio.run(check_coalescing(command))
            asyncio.run(check_http_cache(command))
            print("HTTP serving checks passed")
    if args.gpu_model:
        check_parity(args.binary, args.gpu_model, args.gpu_mtp_k)
        print("CUDA CLI and worker token IDs match")


if __name__ == "__main__":
    main()
