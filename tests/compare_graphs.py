"""Check that CUDA graph replay returns the same tokens and logits as direct launches."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--binary", default="./qwen35")
    p.add_argument("--output", type=Path)
    p.add_argument("--requests", type=int, default=24)
    p.add_argument("--max-seqs", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--max-prompt", type=int, default=90)
    p.add_argument("--mixed-graph-buckets", type=int, default=0)
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="further qwen35 flags for both runs, e.g. --mtp-k 3")
    args = p.parse_args()
    vocab = json.loads((args.model / "config.json").read_text())["text_config"]["vocab_size"]
    rng = random.Random(1)
    # Staggered lengths so that requests finish at different steps and batch sizes vary.
    rows = [
        dict(
            id=i,
            input_ids=[rng.randrange(min(vocab, 10000)) for _ in range(rng.randint(3, args.max_prompt))],
            max_new_tokens=rng.randint(args.max_new_tokens // 2, args.max_new_tokens),
            temperature=0.6 if i % 2 else 0,
            seed=i,
        )
        for i in range(args.requests)
    ]
    report = {}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        requests = tmp / "requests.jsonl"
        requests.write_text("".join(json.dumps(r) + "\n" for r in rows))
        runs = {}

        for label, graphs in (("direct", "0"), ("graphs", "256")):
            dump, metrics = tmp / label, tmp / f"{label}.json"
            cmd = [
                args.binary, "--model", str(args.model), "--input", str(requests),
                "--flash-attention", "--max-seqs", str(args.max_seqs), "--ignore-eos",
                "--cuda-graphs", graphs, "--mixed-graph-buckets",
                str(args.mixed_graph_buckets if label == "graphs" else 0),
                "--dump-logits", str(dump), "--metrics", str(metrics),
                *args.extra,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
            outputs = {r["id"]: r["output_ids"] for r in map(json.loads, proc.stdout.splitlines())}
            logits = {r["id"]: np.fromfile(dump / f"{r['id']}.f32", dtype="<f4") for r in rows}
            runs[label] = outputs, logits
            trial = json.loads(metrics.read_text())["trials"][-1]
            report[label] = trial["cuda_graphs"]
            if args.mixed_graph_buckets:
                report[f"{label}_mixed"] = trial["mixed_cuda_graphs"]

        (direct, direct_logits), (graphed, graphed_logits) = runs["direct"], runs["graphs"]
        report["same_tokens"] = direct == graphed
        report["same_logits"] = all(
            np.array_equal(direct_logits[i], graphed_logits[i]) for i in direct_logits
        )
        report["positions"] = sum(len(v) for v in direct.values())
        report["passed"] = (
            report["same_tokens"] and report["same_logits"] and report["graphs"]["replays"] > 0
        )
        if args.mixed_graph_buckets:
            report["passed"] = report["passed"] and report["graphs_mixed"]["replays"] > 0

    print(json.dumps(report))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
