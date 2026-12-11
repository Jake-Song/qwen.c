"""Check prompt-cache hits, hybrid state restores and page ownership on a native qwen35 worker."""

import argparse
import asyncio
import json
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path


class Client:
    def __init__(self, proc):
        self.proc = proc

    async def read(self):
        line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=300)
        if not line:
            raise AssertionError("worker exited before the expected event")
        return json.loads(line)

    async def send(self, commands):
        self.proc.stdin.write(b"".join(json.dumps(c).encode() + b"\n" for c in commands))
        await self.proc.stdin.drain()

    async def generate(self, jobs):
        await self.send(
            [
                {
                    "op": "submit",
                    "id": key,
                    "input_ids": prompt,
                    "max_new_tokens": limit,
                    "report_queue_time": True,
                }
                for key, prompt, limit in jobs
            ]
        )
        results = {key: {"tokens": []} for key, _, _ in jobs}
        finished = set()
        while len(finished) < len(jobs):
            e = await self.read()
            row = results[e["id"]]
            if e["type"] == "admitted":
                assert "cached" not in row, e
                row["cached"] = e["cached_tokens"]
            elif e["type"] == "token":
                row["tokens"].append(e["token"])
            elif e["type"] == "finish":
                assert e["reason"] == "length", e
                finished.add(e["id"])
            else:
                assert e["type"] == "accepted", e
        return results

    async def stats(self):
        await self.send([{"op": "stats", "id": "stats"}])
        e = await self.read()
        assert e["type"] == "stats", e
        return e


def cache_flags(cache, every=False):
    """False disables the prefix cache, True sizes the pool from memory, N caps it at N blocks.

    `every` saves GDN states at every prompt boundary instead of the default sparse retention.
    """
    if cache is False:
        return []
    retention = ["--prefix-retention", "all"] if every else []
    return ["--prefix-cache", *retention, *([] if cache is True else ["--kv-blocks", str(cache)])]


@asynccontextmanager
async def worker(command, cache, every=False):
    proc = await asyncio.create_subprocess_exec(
        *command,
        *cache_flags(cache, every),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        client = Client(proc)
        ready = await client.read()
        assert ready["type"] == "ready", ready
        client.prefix_block = ready["prefix_block_tokens"]
        yield client
    finally:
        proc.stdin.close()
        if await asyncio.wait_for(proc.wait(), timeout=30):
            raise AssertionError("worker failed")


async def verify(command, block, depth):
    base = [1 + i % 4 for i in range(2 * block)]
    # The seed's one-token output budget still has to populate MTP's shifted KV for later hits.
    groups = [
        [("seed", base + [1, 1], 1)],
        [("repeat", base + [1, 1], 6)],
        [("fork", base + [2, 3], 6)],
        [("exact_boundary", base, 6)],
        [("reader_a", base + [1, 3, 6], 6), ("reader_b", base + [1, 4, 1], 6)],
        [("solo_a", base + [1, 3, 6], 6)],
        [("solo_b", base + [1, 4, 1], 6)],
        [("different", [6] * (2 * block + 2), 6)],
        [("different_parent", [6] + base[1:] + [1, 1], 6)],
        [("short", base[: block - 1], 1)],
    ]
    command = [*command, "--mtp-k", str(depth)]
    reference = {}
    cold_drafts = None
    for cache, every in ((False, False), (True, True), (True, False)):
        results = {}
        async with worker(command, cache, every) as client:
            assert client.prefix_block == block
            for jobs in groups:
                results.update(await client.generate(jobs))
                if depth and jobs[0][0] == "repeat":
                    # The seed generated only one token and could not run a draft verification.
                    counts = (await client.stats())["mtp"]
                    drafts = (counts["proposed_by_depth"], counts["accepted_by_depth"])
                    if not cache:
                        cold_drafts = drafts
                    else:
                        assert drafts == cold_drafts, (drafts, cold_drafts)
            aligned = [3] * (2 * block)
            seed = await client.generate([("aligned_seed", aligned, 1)])
            results.update(seed)
            token = seed["aligned_seed"]["tokens"][0]
            for key, guard in (("extension", token), ("new_guard", 1 if token != 1 else 2)):
                results.update(await client.generate([(key, aligned + [guard, 1], 6)]))
            stats = await client.stats()
        logical = (
            sum(len(prompt) for jobs in groups for _, prompt, _ in jobs) + 3 * len(aligned) + 4
        )
        hit = sum(row["cached"] for row in results.values())
        assert stats["rows"]["prefill"] + hit == logical
        assert stats["prefix_cache"]["cached_tokens"] == hit
        outputs = {key: row["tokens"] for key, row in results.items()}
        if not cache:
            assert hit == 0
            reference = outputs
            continue
        for key, actual in outputs.items():
            controls = [reference[key]]
            # Skipping prefill changes which rows reach a mixed batch together. Even with the
            # cache disabled, the BF16 model can choose different tokens alone and in a pair.
            if key in ("reader_a", "reader_b"):
                controls.append(reference[key.replace("reader", "solo")])
            assert actual in controls, (key, actual, controls)
        expected = {
            "seed": 0,
            "repeat": 2 * block,
            "fork": block if depth else 2 * block,
            "exact_boundary": block,
            "reader_a": 2 * block,
            "reader_b": 2 * block,
            "solo_a": 2 * block,
            "solo_b": 2 * block,
            "different": 0,
            "different_parent": 0,
            "short": 0,
            "aligned_seed": 0,
            "extension": 2 * block,
            "new_guard": block if depth else 2 * block,
        }
        if not every:
            # Sparse retention keeps no GDN state at the first boundary until a request finds
            # its KV cached without one. That request, the MTP fork or the exact boundary
            # prompt, starts cold and pins the junction for the next.
            expected["fork" if depth else "exact_boundary"] = 0
        actual = {k: r["cached"] for k, r in results.items()}
        assert actual == expected, (every, {k: (actual[k], v) for k, v in expected.items() if actual[k] != v})
        if depth:
            assert sum(stats["mtp"]["proposed_by_depth"]) > 0
    print(
        f"K={depth}: generated IDs match uncached controls on repeats, forks and concurrent readers"
        " with sparse and all-boundary retention.",
        flush=True,
    )

    # With space for one full block per reader, both cold prompts advance in lockstep. The
    # final rows have the same batch geometry after restoring the shared checkpoint.
    pair = [("a", base + [1, 3, 6], 6), ("b", base + [1, 4, 1], 6)]
    # Every-boundary retention cuts both prompts at the first boundary.
    async with worker([*command, "--max-batch-tokens", str(2 * block)], True, True) as client:
        cold = await client.generate(pair)
        warm = await client.generate(pair)
        for key in cold:
            assert cold[key]["cached"] == 0 and warm[key]["cached"] == 2 * block
            assert cold[key]["tokens"] == warm[key]["tokens"], (key, cold[key], warm[key])
    print(
        f"K={depth}: both simultaneous readers match exactly with aligned prefill batches.",
        flush=True,
    )

    # Leave room for two full-context requests and one boundary of the three GDN groups. Two
    # readers share the checkpoint, then unrelated prompts reserve the whole two-slot pool and
    # force cache-only pages of every group back to the free list.
    async with worker(command, 2 * 8 + 3) as client:
        await client.generate(groups[0])
        paired = [
            ("a", base + [1] * (block + 2), 6),
            ("b", base + [1] * block + [4, 1], 6),
        ]
        results = await client.generate(paired)
        assert all(row["cached"] == 2 * block for row in results.values())
        pressure = [("p", [4] * (8 * block - 6), 6), ("q", [3] * (8 * block - 6), 6)]
        results = await client.generate(pressure)
        assert all(not row["cached"] for row in results.values())
        stats = await client.stats()
        cache = stats["prefix_cache"]
        assert cache["pool_blocks"] == 2 * 8 + 3 and cache["attention_evictions"] > 0
        assert all(count > 0 for count in cache["gdn_evictions"]), cache
        assert stats["running"] == stats["waiting"] == 0
        # Rebuild the prefix, fork it, then cancel one reader while the other is decoding.
        await client.generate(groups[0])
        await client.send(
            [
                {
                    "op": "submit",
                    "id": key,
                    "input_ids": base + [1, 1],
                    "max_new_tokens": limit,
                    "report_queue_time": True,
                }
                for key, limit in (("cancel", 4 * block), ("survivor", 6))
            ]
        )
        finished, survivor = {}, []
        cancel_sent = False
        while len(finished) != 2:
            e = await client.read()
            if e["type"] == "admitted":
                assert e["cached_tokens"] == 2 * block
            elif e["type"] == "token":
                if e["id"] == "survivor":
                    survivor.append(e["token"])
                elif not cancel_sent:
                    await client.send([{"op": "cancel", "id": "cancel"}])
                    cancel_sent = True
            elif e["type"] == "finish":
                finished[e["id"]] = e["reason"]
            else:
                assert e["type"] == "accepted", e
        assert finished == {"cancel": "cancelled", "survivor": "length"}
        assert survivor == reference["repeat"]
    print(
        f"K={depth}: active readers survive eviction and cancellation; the full KV pool remains admissible.",
        flush=True,
    )


def command(binary, model, block):
    return [
        binary,
        "--model",
        model,
        "--serve",
        "--ignore-eos",
        "--max-seqs",
        "2",
        "--max-context",
        str(8 * block),
        "--max-batch-tokens",
        str(block),
    ]


def check_logits(binary, model, block, depth, flash):
    # Force identical input histories and batch geometry. A warm request must produce the
    # same full-vocabulary logits as recomputing every layer from position zero.
    prompt = [1 + i % 4 for i in range(2 * block + 3)]
    request = {"input_ids": prompt, "teacher_ids": [6, 4, 2], "max_new_tokens": 3}
    branch = prompt.copy()
    branch[block + 1] += 1
    data = "".join(
        json.dumps({**request, "id": i, "input_ids": ids}) + "\n"
        for i, ids in enumerate((prompt, prompt, branch))
    )
    expected = None
    with tempfile.TemporaryDirectory() as directory:
        # Three KV blocks and both boundaries of the three GDN groups. Sparse retention keeps
        # only the second boundary, so the branch at the first one starts cold.
        for cache, every in ((False, False), (3 + 2 * 3, True), (3 + 2 * 3, False)):
            dump = Path(directory) / f"{cache}-{every}"
            metrics = Path(directory) / "worker.json"
            args = [
                binary,
                "--model",
                model,
                "--ignore-eos",
                "--max-seqs",
                "1",
                "--max-context",
                str(3 * block),
                "--max-batch-tokens",
                str(block),
                "--mtp-k",
                str(depth),
                *cache_flags(cache, every),
                "--dump-logits",
                str(dump),
                "--metrics",
                str(metrics),
            ]
            if flash:
                args.append("--flash-attention")
            subprocess.run(args, input=data, text=True, check=True, stdout=subprocess.DEVNULL)
            stats = json.loads(metrics.read_text())["trials"][0]["prefix_cache"]
            assert stats["hits"] == (0 if not cache else 2 if every else 1)
            assert stats["cached_tokens"] == (0 if not cache else 3 * block if every else 2 * block)
            cold, warm, fork = [(dump / f"{i}.f32").read_bytes() for i in (0, 1, 2)]
            assert warm and warm == cold, "a warm repeat changed the teacher-forced logits"
            if expected is None:
                expected = (cold, fork)
            else:
                assert (warm, fork) == expected, "prefix caching changed the cold-reference logits"
    print(
        f"K={depth}: full-vocabulary logits match byte-for-byte across {block}-token checkpoints.",
        flush=True,
    )


async def checkpoint_size(cmd):
    async with worker(cmd, True) as client:
        return client.prefix_block


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--block", type=int, default=16, help="physical KV block size in tokens")
    parser.add_argument("--mtp-k", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument(
        "--check-logits", action="store_true", help="also compare CUDA logits for a long prompt"
    )
    args = parser.parse_args()
    flags = ["--flash-attention"] if args.flash_attention else []
    block = asyncio.run(checkpoint_size(command(args.binary, args.model, args.block) + flags))
    cmd = command(args.binary, args.model, block) + flags
    for k in args.mtp_k:
        asyncio.run(verify(cmd, block, k))
        if args.check_logits:
            check_logits(args.binary, args.model, block, k, args.flash_attention)
