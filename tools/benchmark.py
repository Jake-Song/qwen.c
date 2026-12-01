"""Run the seeded 256-request A100 workload and verify all output lengths."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile


def workload():
    rng = random.Random(0)
    prompts = [[rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))] for _ in range(256)]
    return [{"id": i, "input_ids": p, "max_new_tokens": rng.randint(100, 1024)} for i, p in enumerate(prompts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", default="./qwen35")
    parser.add_argument("--moe-decode-tile", type=int, choices=(8, 16))
    parser.add_argument("--profile-moe", action="store_true",
                        help="run one diagnostic trial with paired replays on real 80-request decode steps")
    args = parser.parse_args()
    rows = workload()
    expected = {r["id"]: r["max_new_tokens"] for r in rows}
    counts = (sum(len(r["input_ids"]) for r in rows), sum(expected.values()))
    digest = hashlib.sha256(json.dumps([[r["input_ids"] for r in rows], list(expected.values())]).encode()).hexdigest()
    if counts != (142827, 133966) or digest != "199c6f016a1bff739fe399ef430e2e67b723ccc922222a34259e5aaa10a10243":
        raise ValueError(f"Unexpected workload {counts}, SHA-256 {digest}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        requests, metrics = root / "requests.jsonl", root / "metrics.json"
        requests.write_text("".join(json.dumps(r) + "\n" for r in rows))
        repeats = 1 if args.profile_moe else 3
        cmd = [args.binary, "--model", args.model, "--input", str(requests), "--metrics", str(metrics),
               "--max-seqs", "80", "--max-batch-tokens", "2048", "--max-context", "4096",
               "--temperature", "0.6", "--seed", "0", "--ignore-eos", "--warmup", "--repeat", str(repeats)]
        if args.moe_decode_tile is not None:
            cmd.extend(["--moe-decode-tile", str(args.moe_decode_tile)])
        if args.profile_moe:
            cmd.append("--profile-moe")
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        outputs = list(map(json.loads, proc.stdout.splitlines()))
        if Counter(r["id"] for r in outputs) != Counter(expected.keys()):
            raise ValueError("Missing or duplicate request results")
        for r in outputs:
            if r["finish_reason"] != "length" or len(r["output_ids"]) != expected[r["id"]]:
                raise ValueError(f"Incorrect completion length for {r['id']}")
        report = json.loads(metrics.read_text())
        trials = report["trials"]
        if len(trials) != repeats or any((t["input_tokens"], t["output_tokens"]) != counts for t in trials):
            raise ValueError("Incomplete benchmark trial")
        report["median_output_tokens_per_second"] = median(t["output_tokens_per_second"] for t in trials)
        report["workload"] = dict(sha256=digest, seed=0, temperature=0.6, ignore_eos=True, input_range=[100, 1024],
                                  output_range=[100, 1024], revision="59d61f3ce65a6d9863b86d2e96597125219dc754")
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{report['median_output_tokens_per_second']:.2f} output tokens/s")


if __name__ == "__main__":
    main()
