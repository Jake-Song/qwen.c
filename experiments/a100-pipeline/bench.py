"""Measure sync vs pipelined native qwen.c serving on one A100, excluding model startup."""
import argparse
import gzip
import hashlib
import json
import subprocess as sp
import time
from pathlib import Path

from tools.prefix_sim import EXPECTED_TRACE as TRACE

REV = "59d61f3ce65a6d9863b86d2e96597125219dc754"


def line(obj):
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


def prompts(path):
    import struct
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    digests = sorted(
        (k, hashlib.sha256(struct.pack(f"<{len(v)}I", *v)).hexdigest()) for k, v in data.items()
    )
    assert hashlib.sha256(json.dumps(digests).encode()).hexdigest() == TRACE
    return sorted((k, v) for k, v in data.items() if k.endswith("/1"))


def read(p):
    raw = p.stdout.readline()
    if not raw:
        raise RuntimeError(f"unexpected worker exit {p.poll()}")
    e = json.loads(raw)
    if e["type"] == "error":
        raise RuntimeError(e)
    return e


def stats(p):
    p.stdin.write(line(dict(op="stats", id="stats")))
    p.stdin.flush()
    e = read(p)
    assert e["type"] == "stats" and not e["running"] and not e["waiting"]
    return e


def wave(p, inputs, length):
    ids = dict(inputs)
    data = b"".join(line(dict(op="submit", id=k, input_ids=v, max_new_tokens=length,
                              seed=123, temperature=0)) for k, v in inputs)
    output = {k: {"input": len(ids[k]), "tokens": [], "arrival_ms": []} for k in ids}
    accepted, done = set(), set()
    start = time.perf_counter_ns()
    p.stdin.write(data)
    p.stdin.flush()
    while len(done) < len(inputs):
        e = read(p)
        ms = (time.perf_counter_ns() - start) / 1e6
        k = e["id"]
        assert k in ids and k not in done
        r = output[k]
        if e["type"] == "accepted":
            assert k not in accepted
            accepted.add(k)
            r["accepted_ms"] = ms
        elif e["type"] == "token":
            assert k in accepted
            r["tokens"].append(e["token"])
            r["arrival_ms"].append(ms)
        else:
            assert e["type"] == "finish" and e["reason"] == "length"
            assert len(r["tokens"]) == length
            r["finish_ms"] = ms
            done.add(k)
    return dict(elapsed_ms=ms, requests=output)


def run(args, all_inputs, k, mode, rep):
    dest = args.out / f"k{k}-{mode}-{rep}"
    if dest.with_suffix(".json.gz").exists():
        return
    cmd = [args.binary, "--model", args.model, "--serve", "--ignore-eos", "--flash-attention",
           "--mtp-k", str(k), "--max-seqs", "8", "--max-context", "4096",
           "--max-batch-tokens", "2048", "--memory-fraction", "0.96", "--cuda-graphs", "32"]
    if mode == "sync":
        cmd += ["--sync-steps"]
    print("starting", dest.name, time.ctime(), flush=True)
    trials = []
    with dest.with_suffix(".log").open("w") as log, sp.Popen(
        cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=log
    ) as p:
        try:
            ready = read(p)
            assert ready["type"] == "ready" and ready["slots"] == 8
            print("ready", ready, time.ctime(), flush=True)
            for c in (1, 4, 8):
                for _ in range(args.warmups):
                    wave(p, all_inputs[:c], min(96, args.tokens))
            for c in ([1, 4, 8] if rep == 1 else [8, 4, 1]):
                before = stats(p)
                assert before["pipeline"]["enabled"] == (mode == "async")
                waves = []
                for i in range(args.waves):
                    batch = [all_inputs[(i + j) % len(all_inputs)] for j in range(c)]
                    waves.append(wave(p, batch, args.tokens))
                after = stats(p)
                n = c * args.waves * args.tokens
                assert after["output_tokens"] - before["output_tokens"] == n
                elapsed = sum(w["elapsed_ms"] for w in waves) / 1000
                print(dest.name, "C", c, round(n / elapsed, 2), "tok/s", flush=True)
                trials.append(dict(c=c, waves=waves, before=before, after=after))
            p.stdin.close()
            assert p.wait(timeout=45) == 0
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    with gzip.open(dest.with_suffix(".tmp"), "wt") as f:
        json.dump(dict(mode=mode, k=k, rep=rep, cmd=cmd, ready=ready, trials=trials,
                       revision=REV, trace=TRACE, commit=args.commit), f)
    dest.with_suffix(".tmp").replace(dest.with_suffix(".json.gz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--binary", default="./qwen35")
    cli.add_argument("--model", default="model")
    cli.add_argument("--ids", type=Path, default=Path("ids.json.gz"))
    cli.add_argument("--out", type=Path, default=Path("results"))
    cli.add_argument("--commit", required=True)
    cli.add_argument("--tokens", type=int, default=192)
    cli.add_argument("--warmups", type=int, default=1)
    cli.add_argument("--waves", type=int, default=4)
    cli.add_argument("--depths", nargs="+", type=int, default=[3, 0])
    cli.add_argument("--reps", type=int, default=2)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True)
    data = prompts(args.ids)
    assert len(data) == 8
    for depth in args.depths:
        for rep in range(1, args.reps + 1):
            for mode in (["sync", "async"] if rep % 2 else ["async", "sync"]):
                run(args, data, depth, mode, rep)
    print("done", flush=True)
