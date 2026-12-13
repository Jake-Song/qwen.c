"""Check all Pi prompt IDs against the saved run, then measure rendering and decoding."""

import argparse
import gzip
import hashlib
import json
import os
import tarfile
from time import thread_time_ns

from common import now
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer

from tools.prefix_sim import EXPECTED_TRACE, prompt_ids, token_hash


def load():
    with tarfile.open("benchmarks/pi-coding-inputs.tar.gz") as tar:
        sessions = [
            json.loads(gzip.decompress(tar.extractfile(m).read()))
            for m in tar
            if m.name.endswith(".json.gz")
        ]
    with tarfile.open("benchmarks/vast-a100-pi-coding-sparse-raw.tar.gz") as tar:
        saved = json.loads(
            gzip.decompress(tar.extractfile("results/qwen-0/sessions4-r1.json.gz").read())
        )
    expected = {r["turn"]: r["input_sha256"] for r in saved["requests"]}
    assert (
        len(expected) == 79
        and hashlib.sha256(json.dumps(sorted(expected.items())).encode()).hexdigest()
        == EXPECTED_TRACE
    )
    return {
        f"{s['id']}/{i}": (p, expected[f"{s['id']}/{i}"])
        for s in sessions
        for i, p in enumerate(s["payloads"], 1)
    }


def timed(fn, *args):
    start = now()
    cpu = thread_time_ns()
    value = fn(*args)
    return value, {"wall_ms": (now() - start) * 1000, "cpu_ms": (thread_time_ns() - cpu) / 1e6}


def decode_stream(backend, ids):
    decoder = DecodeStream(skip_special_tokens=True)
    return "".join(decoder.step(backend, i) or "" for i in ids)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True)
    args = cli.parse_args()
    os.sched_setaffinity(0, {2})
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    trace = load()
    ids = {key: prompt_ids(tok, p) for key, (p, _) in trace.items()}
    assert len(ids) == 79 and all(token_hash(v) == trace[key][1] for key, v in ids.items())
    # Use the next turn only as a record of an earlier assistant reply, never as a generated prediction.
    end = tok.convert_tokens_to_ids("<|im_end|>")
    replies = {}
    for key, prompt in ids.items():
        session, turn = key.split("/")
        nxt = ids.get(f"{session}/{int(turn) + 1}")
        if nxt and nxt[: len(prompt)] == prompt:
            replies[key] = nxt[len(prompt) : nxt.index(end, len(prompt))]
    assert replies
    with open("build/pi.jsonl", "w") as f:
        for rep in [1, 2, 3]:
            for key, (p, digest) in sorted(trace.items(), reverse=rep == 2):
                prompt, render = timed(prompt_ids, tok, p)
                assert token_hash(prompt) == digest
                row = {
                    "key": key,
                    "rep": rep,
                    "tokens": len(prompt),
                    "render": render,
                    "sha256": digest,
                }
                if key in replies:
                    seq = replies[key]
                    text, stream = timed(decode_stream, tok.backend_tokenizer, seq)
                    ref, bulk = timed(tok.backend_tokenizer.decode, seq, True)
                    assert text == ref
                    row.update(reply_tokens=len(seq), stream=stream, bulk=bulk)
                print(json.dumps(row), file=f)
    print(len(ids), sum(map(len, ids.values())), len(replies), sum(map(len, replies.values())))


if __name__ == "__main__":
    main()
