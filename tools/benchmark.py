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
    parser.add_argument("--max-seqs", type=int,
                        help="active request slot limit (default: 106 with --flash-attention, "
                             "80 otherwise or with --profile-moe)")
    parser.add_argument("--repeat", type=int,
                        help="number of timed trials (default: 3, or 1 when profiling)")
    parser.add_argument("--moe-exact-tiles", action="store_true",
                        help="accepted for older commands; routed expert GEMMs always run only the routed tiles")
    parser.add_argument("--cuda-graphs", type=int,
                        help="CUDA graphs kept for FlashAttention steps (binary default 256, 0 disables)")
    parser.add_argument("--flash-attention", action="store_true",
                        help="run full attention with FlashAttention 2")
    parser.add_argument("--max-batch-tokens", type=int, default=2048,
                        help="maximum rows in each scheduler step (default: 2048)")
    parser.add_argument("--longest-output-first", action="store_true",
                        help="schedule larger output budgets first within the offline batch")
    parser.add_argument("--prefill-batch-min", type=int,
                        help="coalesce small prefill batches for at most two decode steps")
    parser.add_argument("--mtp-k", type=int, choices=range(9), default=0,
                        help="number of MTP draft tokens per verification round")
    parser.add_argument("--memory-fraction", type=float, default=0.94,
                        help="fraction of GPU memory available for the model, recurrent state and KV")
    parser.add_argument("--recurrent-delta", action="store_true",
                        help="use the token-by-token Gated DeltaNet scan for prefill")
    parser.add_argument("--profile-moe", action="store_true",
                        help="measure MoE stages on selected 80-request decode steps")
    parser.add_argument("--profile-phases", action="store_true",
                        help="run one diagnostic trial with CUDA event timing of each layer's mixer and MoE")
    args = parser.parse_args()
    if args.max_seqs is None:
        args.max_seqs = 106 if args.flash_attention and not args.profile_moe else 80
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
        if args.profile_moe and args.profile_phases:
            parser.error("--profile-moe and --profile-phases are separate diagnostic runs")
        repeats = args.repeat
        if repeats is None:
            repeats = 1 if args.profile_moe or args.profile_phases else 3
        cmd = [args.binary, "--model", args.model, "--input", str(requests), "--metrics", str(metrics),
               "--max-seqs", str(args.max_seqs), "--max-batch-tokens", str(args.max_batch_tokens),
               "--max-context", "4096",
               "--temperature", "0.6", "--seed", "0", "--ignore-eos", "--warmup", "--repeat", str(repeats)]
        if args.longest_output_first:
            cmd.append("--longest-output-first")
        if args.prefill_batch_min is not None:
            cmd += ["--prefill-batch-min", str(args.prefill_batch_min)]
        if args.mtp_k:
            cmd += ["--mtp-k", str(args.mtp_k)]
        if args.cuda_graphs is not None:
            cmd += ["--cuda-graphs", str(args.cuda_graphs)]
        if args.memory_fraction != 0.94:
            cmd += ["--memory-fraction", str(args.memory_fraction)]
        if args.moe_exact_tiles:
            cmd.append("--moe-exact-tiles")
        if args.flash_attention:
            cmd.append("--flash-attention")
        if args.recurrent_delta:
            cmd.append("--recurrent-delta")
        if args.profile_moe:
            cmd.append("--profile-moe")
        if args.profile_phases:
            cmd.append("--profile-phases")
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
        graphs = trials[-1].get("cuda_graphs")
        if graphs:
            print(f"  CUDA graphs: {graphs['captures']} captured, {graphs['replays']} replayed, "
                  f"{graphs['direct']} direct, {graphs['cached']} held")
        last = trials[-1]["step_kinds"]
        for kind, k in last.items():
            if not k["steps"]:
                continue
            line = (f"  {kind:8s} {k['steps']:5d} steps {k['seconds']:8.2f} s  "
                    f"p50 {k['ms']['p50']:8.2f} ms  decode {k['decode_rows']:6d}  prefill {k['prefill_rows']:6d}")
            if "gpu_seconds" in k:
                line += "  gpu " + " ".join(f"{name}={sec:.2f}" for name, sec in k["gpu_seconds"].items())
                line += (f"  host_enqueue={k['host_enqueue_seconds']:.2f}"
                         f" (p50 {k['host_enqueue_ms']['p50']:.2f} ms, {k['host_enqueue_to_gpu_ratio']['p50']:.3f} of gpu)")
            print(line)


if __name__ == "__main__":
    main()
