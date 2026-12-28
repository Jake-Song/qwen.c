"""Pool matched sync/async waves and check output identity. Times in milliseconds."""
import argparse
import gzip
import json
import math
from pathlib import Path


def p(xs, pct):
    ordered = sorted(xs)
    return ordered[math.ceil(len(xs) * pct / 100) - 1]


def summarize(trials):
    seconds = 0
    ttft, itl, e2e, tpot = [], [], [], []
    tokens = built = used = 0
    runs = []
    for t in trials:
        before, after = t["before"], t["after"]
        built += after["pipeline"]["plans_built"] - before["pipeline"]["plans_built"]
        used += after["pipeline"]["plans_used"] - before["pipeline"]["plans_used"]
        n = after["output_tokens"] - before["output_tokens"]
        elapsed = sum(w["elapsed_ms"] for w in t["waves"]) / 1000
        tokens += n
        seconds += elapsed
        runs.append(n / elapsed)
        for w in t["waves"]:
            for r in w["requests"].values():
                a = r["arrival_ms"]
                ttft.append(a[0])
                itl.extend(y - x for x, y in zip(a, a[1:]))
                tpot.append((a[-1] - a[0]) / (len(a) - 1))
                e2e.append(r["finish_ms"])
    assert len(itl) + len(ttft) == tokens
    out = dict(tps=tokens / seconds, run_tps=runs, requests=len(ttft), tokens=tokens,
               elapsed_s=seconds, plans_built=built, plans_used=used)
    for key, values in {"ttft": ttft, "itl": itl, "tpot": tpot, "e2e": e2e}.items():
        for pct in (50, 95, 99):
            out[f"{key}_p{pct}"] = p(values, pct)
    return out


def compare(root):
    groups = {}
    for path in sorted(root.glob("k*-*.json.gz")):
        with gzip.open(path, "rt") as f:
            record = json.load(f)
        for t in record["trials"]:
            key = record["k"], t["c"]
            group = groups.setdefault(key, {})
            group.setdefault(record["mode"], {})[record["rep"]] = (record, t)
    if not groups:
        raise ValueError("No benchmark data")
    report = []
    for (k, c), modes in sorted(groups.items()):
        sync, new = modes["sync"], modes["async"]
        assert sync.keys() == new.keys()
        mismatches = []
        for rep, (record, ref) in sync.items():
            other, test = new[rep]
            assert record["cmd"] == other["cmd"] + ["--sync-steps"]
            for key in ("commit", "trace", "revision"):
                assert record[key] == other[key]
            assert len(ref["waves"]) == len(test["waves"])
            for i, (w, v) in enumerate(zip(ref["waves"], test["waves"])):
                assert list(w["requests"]) == list(v["requests"])
                for name, r in w["requests"].items():
                    s = v["requests"][name]
                    assert r["input"] == s["input"] and len(r["tokens"]) == len(s["tokens"])
                    if r["tokens"] != s["tokens"]:
                        mismatches.append([rep, i, name])
        a = summarize([t for _, t in sync.values()])
        b = summarize([t for _, t in new.values()])
        delta = {key: 100 * (b[key] / a[key] - 1) for key in a
                 if (key == "tps" or "_p" in key) and a[key] != 0}
        report.append(dict(k=k, concurrency=c, sync=a, pipeline=b, change_pct=delta,
                           output_mismatches=mismatches, commit=record["commit"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = compare(args.directory)
    (args.directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in result:
        print("K", row["k"], "C", row["concurrency"], "mismatches", len(row["output_mismatches"]))
        for key in ("tps", "ttft_p50", "ttft_p95", "itl_p95", "tpot_p50", "e2e_p50", "e2e_p95"):
            print(f"  {key} {row['sync'][key]:.3f} -> {row['pipeline'][key]:.3f}"
                  f" ({row['change_pct'].get(key, 0):+.2f}%)")
