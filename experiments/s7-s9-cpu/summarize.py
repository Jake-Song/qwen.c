"""Verify the complete CPU grid and write one CSV row per three paired trials."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from common import GRID, quantiles

MS = (1, 5, 10, 20)
HERE = Path(__file__).resolve().parent


def expected():
    for ms in MS:
        for k in (0, 3):
            for c in GRID:
                for path in ("R0", "R1", "R2", "R3", "R3c"):
                    yield ms, k, c, 512, 32, path
                if c in (64, 116):
                    yield ms, k, c, 512, 32, "R3b"
            for length in (8192, 16384, 30720):
                for c in (8, 16, 32):
                    yield ms, k, c, length, 32, "WB"
            if ms in (1, 20):
                for path in ("R2", "R3", "R3b", "R3c"):
                    yield ms, k, 116, 512, 256, path


def measurements(directory):
    if directory is None:
        with gzip.open(HERE / "trials.jsonl.gz", "rt") as f:
            yield from map(json.loads, f)
        return
    for stem in [f"{p}-{ms}" for ms in MS for p in ("direct", "online")] + [
        "confirm-1",
        "confirm-20",
        "pi",
    ]:
        with (directory / f"{stem}.jsonl").open() as f:
            for row in map(json.loads, f):
                if row["rep"]:
                    yield row


def summary(rows):
    groups = defaultdict(dict)
    pi = defaultdict(dict)
    keys = ["step_ms", "k", "c", "prompt", "output", "path"]
    for r in rows:
        if "key" in r:
            assert r["key"] not in pi[r["rep"]]
            pi[r["rep"]][r["key"]] = r
            continue
        key = tuple(r[x] for x in keys)
        assert r["rep"] not in groups[key] and r["requests"] == r["c"]
        tokens = r["c"] * r["output"]
        if "events" in r:
            assert r["server_tokens"] == tokens and r["c"] <= r["events"] <= tokens
            if r["path"] != "R3c":
                assert r["events"] == tokens
            r["events_per_token"] = r["events"] / tokens
            r["api_us_per_token"] = r["cpu"] * 1e6 / tokens
        groups[key][r["rep"]] = r
    assert set(groups) == set(expected()) and set(pi) == {1, 2, 3}
    for rep, turns in pi.items():
        assert len(turns) == 79 and sum(r["tokens"] for r in turns.values()) == 589952
        replies = [r for r in turns.values() if "stream" in r]
        assert len(replies) == 71 and sum(r["reply_tokens"] for r in replies) == 14795
        print(
            "Pi",
            rep,
            quantiles(r["render"]["cpu_ms"] for r in turns.values()),
            "CPU ms",
            *[
                round(sum(r[m]["cpu_ms"] for r in turns.values() if m in r), 3)
                for m in ("render", "stream", "bulk")
            ],
        )
    result = []
    for key in expected():
        trials = groups[key]
        assert set(trials) == {1, 2, 3}
        row = dict(zip(keys, key, strict=True))
        for field in (
            "tok_s",
            "decode_batch",
            "api_us_per_token",
            "events_per_token",
            "api_cores",
            "host_pct.input",
            "host_pct.output",
            "accept_ms.p95",
            "admit_ms.p95",
            "flush_ms.p95",
            "first_ms.p50",
            "itl_ms.p95",
            "client_first_ms.p50",
            "client_first_ms.p95",
            "content_gap_ms.p95",
            "loop_ms.p99",
            "reserve_to_thread_ms.p95",
            "render_ms.p50",
            "render_ms.p95",
        ):
            values = []
            for trial in trials.values():
                v = trial
                for name in field.split("."):
                    v = v.get(name, {})
                if isinstance(v, (int, float)):
                    values.append(v)
            row[field] = round(median(values), 5) if len(values) == 3 else None
        if row["path"] in ("R3b", "R3c"):
            baseline = groups[(*key[:-1], "R3")]
            ratios = [100 * (trials[i]["tok_s"] / baseline[i]["tok_s"] - 1) for i in trials]
            row["paired_gain_pct"] = round(median(ratios), 3)
            row["wins"] = sum(v > 0 for v in ratios)
        result.append(row)
    print(
        len(groups),
        "cases",
        len(groups) * 3,
        "trials",
        sum(r["requests"] for r in rows if "path" in r),
        "requests",
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, help="package fresh results from this directory")
    parser.add_argument("--out", type=Path, default=HERE / "summary.csv")
    args = parser.parse_args()
    rows = list(measurements(args.build))
    result = summary(rows)
    if args.build:
        raw = b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in rows)
        (HERE / "trials.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, [*result[0], "paired_gain_pct", "wins"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
