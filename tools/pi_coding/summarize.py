"""Pool measured runs and verify identical prompt IDs across the Pi serving matrix."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from replay import load_sessions, percentiles, summarize


def counters(path, names):
    totals = Counter()
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line:
            continue
        sample, value, *_ = line.rsplit(" ", 1)
        name = sample.partition("{")[0]
        if name in names:
            totals[names[name]] += int(float(value))
    return totals


def read_cell(directory, engine, k, expected, tokens):
    names = (
        {"qwen_worker_mtp_proposed_total": "proposed", "qwen_worker_mtp_accepted_total": "accepted"}
        if engine == "qwen"
        else {
            "vllm:spec_decode_num_draft_tokens_total": "proposed",
            "vllm:spec_decode_num_accepted_tokens_total": "accepted",
        }
    )
    profiles = {}
    for profile in ("serial", "sessions4", "burst96"):
        records, trials, seconds, mtp = [], [], 0.0, Counter()
        files = sorted(directory.glob(f"{profile}-r*.json.gz"))
        if not files:
            raise ValueError(f"missing runs: {directory}/{profile}")
        for path in files:
            with gzip.open(path, "rt") as f:
                run = json.load(f)
            summary, rows = run["summary"], run["requests"]
            if summary["other_failures"] or not summary["completed"]:
                raise ValueError(f"invalid run: {path}")
            if profile == "sessions4" and {r["turn"] for r in rows if "error" not in r} != expected:
                raise ValueError(f"incomplete four-session replay: {path}")
            stem = path.name.removesuffix(".json.gz")
            before = counters(directory / f"{stem}.before.prom", names)
            after = counters(directory / f"{stem}.after.prom", names)
            mtp.update(after - before)
            for row in rows:
                if "error" not in row:
                    tokens[row["turn"]].add((row["input_sha256"], row["input_tokens"]))
            trial = int(stem.removeprefix(f"{profile}-r"))
            trials.append({"trial": trial, "stream_error_counts": {}, **summary})
            records.extend(rows)
            seconds += summary["seconds"]
        overall = summarize(records, seconds)
        overall["mtp_draft_tokens"] = mtp["proposed"]
        overall["mtp_accepted_tokens"] = mtp["accepted"]
        if bool(mtp["proposed"]) != bool(k):
            raise ValueError(f"MTP setting differs from engine counters: {directory}/{profile}")
        profiles[profile] = {"pooled": overall, "trials": trials}
    return profiles


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    expected = {key for s in load_sessions(args.trace) for key, _ in s}
    tokens = defaultdict(set)
    cells = {}
    for engine in ("qwen", "vllm"):
        for k in (0, 3):
            name = f"{engine}-{k}"
            cells[name] = read_cell(args.results / name, engine, k, expected, tokens)
    plans = {
        tuple(sorted(t["trial"] for t in report["trials"]))
        for cell in cells.values()
        for report in cell.values()
    }
    expected_trials = tuple(range(1, len(cells["qwen-0"]["serial"]["trials"]) + 1))
    if plans != {expected_trials}:
        raise ValueError("the cells do not contain the same complete series of trials")
    if set(tokens) != expected or any(len(values) != 1 for values in tokens.values()):
        raise ValueError("tokenized Pi input differs between runs")
    sizes = [next(iter(v))[1] for v in tokens.values()]
    digests = sorted((key, next(iter(v))[0]) for key, v in tokens.items())
    print(f"Verified {len(expected)} distinct prompts across all four cells.")
    result = {
        "unique_prompts": len(expected),
        "unique_prompt_tokens": sum(sizes),
        "prompt_tokens": {**percentiles(sizes), "min": min(sizes), "max": max(sizes)},
        "tokenized_trace_sha256": hashlib.sha256(json.dumps(digests).encode()).hexdigest(),
        "cells": cells,
    }
    environment = args.results.parent / "environment.json"
    if environment.is_file():
        result["environment"] = json.loads(environment.read_text())
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
