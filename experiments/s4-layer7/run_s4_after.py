"""S4 Post-Fix Verification & Benchmark (Right-Aligned GQA-Packed Split-KV).

Runs on A100-SXM4-80GB:
  0. Unit test: ./build/test-flash-packed (12 cases vs varlen & CPU FP32 ref)
  1. Real-model parity check: K=3 graphs=0 vs graphs=256 exact token match on Pi B=4 (256 tokens)
  2. Part C: Pi 16 serial acceptance mode (EOS allowed, max 768, K=0,1,2,3) -> verify 3,087 tokens match
  3. Part A: Pi Coding fixed-batch sweep (B in {1, 2, 4, 8, 16, 32} x K in {0, 1, 2, 3}, repeat=3)
  4. Part B: W-A 512-token key sweep (B in {1, 4, 16, 32, 64, 96} x K in {0, 3}, repeat=3)
  5. Part E: nsys GPU timeline breakdown on Pi (B=1, 4, 32 x K=3) and W-A (B=1, 32 x K=3)
"""

import argparse
import json
import shutil
import statistics
import subprocess
from pathlib import Path

from analyze_nsys import analyze_sqlite
from run_s4 import (
    aggregate_repeats,
    prepare_pi_serial,
    prepare_wa_prompts,
    run_qwen,
    summarize_trial,
    write_jsonl,
)


def check_graph_parity(binary: Path, model_dir: Path, cases, out_dir: Path):
    inp = out_dir / "parity_b4_k3.jsonl"
    write_jsonl(inp, cases, max_new_tokens=64)
    outputs = {}
    for label, cg in [("direct", "0"), ("graphs", "256")]:
        cmd = [
            str(binary),
            "--model",
            str(model_dir),
            "--input",
            str(inp),
            "--flash-attention",
            "--cuda-graphs",
            cg,
            "--max-seqs",
            "4",
            "--max-batch-tokens",
            "4096",
            "--max-context",
            "20480",
            "--memory-fraction",
            "0.96",
            "--mtp-k",
            "3",
            "--ignore-eos",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Parity run {label} failed:\n{proc.stderr}")
        parsed = {}
        for line in proc.stdout.splitlines():
            if line.strip():
                obj = json.loads(line)
                parsed[obj["id"]] = obj["output_ids"]
        outputs[label] = parsed
    same = outputs["direct"] == outputs["graphs"]
    n_toks = sum(len(v) for v in outputs["direct"].values())
    print(f"[Parity] Pi B=4 K=3 direct vs CUDA Graph ({n_toks} tokens): exact_match={same}", flush=True)
    if not same:
        for k in outputs["direct"]:
            if outputs["direct"][k] != outputs["graphs"][k]:
                print(f"  MISMATCH {k}: direct={outputs['direct'][k][:10]} graphs={outputs['graphs'][k][:10]}")
        raise AssertionError("CUDA Graph replay diverged from direct execution on K=3!")
    return {"exact_match": same, "tokens_checked": n_toks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--nvtx-binary", type=Path, required=True)
    p.add_argument("--unit-test", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pi-tar", type=Path, required=True)
    p.add_argument("--wa-gz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,power.limit,power.default_limit,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    print(f"[S4-after] GPU: {gpu_info}", flush=True)

    # 0. Unit test
    print("\n=== Step 0: flash_packed CUDA Unit Tests ===", flush=True)
    ut = subprocess.run([str(args.unit_test)], capture_output=True, text=True)
    print(ut.stdout, end="", flush=True)
    if ut.returncode != 0:
        print(ut.stderr, flush=True)
        raise RuntimeError(f"Unit test failed with exit code {ut.returncode}")

    pi_serial = prepare_pi_serial(args.model, args.pi_tar)
    wa_prompts = prepare_wa_prompts(args.model, args.wa_gz, 128)

    results = {
        "gpu": gpu_info,
        "unit_test_stdout": ut.stdout.strip().splitlines(),
        "parity_check": {},
        "part_c_pi_acceptance": {},
        "part_a_pi_fixed": {},
        "part_b_wa_sweep": {},
        "part_e_nsys": {},
    }

    # 1. Real-model K=3 direct vs CUDA Graph parity
    print("\n=== Step 1: Real-Model K=3 Direct vs Graph Parity ===", flush=True)
    results["parity_check"] = check_graph_parity(args.binary, args.model, pi_serial[:4], raw_dir)

    # 2. Part C: Pi 16 serial acceptance mode (verify greedy outputs match across K=0,1,2,3)
    print("\n=== Step 2: Pi 16 Serial Acceptance Mode ===", flush=True)
    for k in [0, 1, 2, 3]:
        inp = raw_dir / f"pi_accept_k{k}.jsonl"
        met = raw_dir / f"pi_accept_k{k}.json"
        write_jsonl(inp, pi_serial, max_new_tokens=768)
        data, dt = run_qwen(
            args.binary,
            args.model,
            inp,
            met,
            [
                "--max-seqs",
                "1",
                "--max-batch-tokens",
                "4096",
                "--max-context",
                "20480",
                "--memory-fraction",
                "0.96",
                "--mtp-k",
                str(k),
                "--warmup",
                "--repeat",
                "1",
            ],
        )
        ts = [summarize_trial(tr, 1, k) for tr in data["trials"]]
        agg = aggregate_repeats(ts, k)
        agg["output_tokens"] = data["trials"][0]["output_tokens"]
        agg["seconds"] = data["trials"][0]["seconds"]
        results["part_c_pi_acceptance"][f"K{k}"] = agg
        print(
            f"  Accept K={k}: out={agg['output_tokens']} tok, e2e={agg['output_tok_s_p50']:.1f} tok/s, "
            f"round={agg['wall_ms_p50']:.2f}ms"
            + (f", alpha={agg['mean_alpha']:.3f}, by_depth={agg['accept_rate_by_depth']}" if k > 0 else ""),
            flush=True,
        )
    (args.out_dir / "results_after.json").write_text(json.dumps(results, indent=2))

    # 3. Part A: Pi Coding fixed-batch sweep (B in {1, 2, 4, 8, 16, 32} x K in {0, 1, 2, 3})
    print("\n=== Step 3: Pi Coding Fixed-Batch Sweep (After Fix) ===", flush=True)
    for k in [0, 1, 2, 3]:
        for b in [1, 2, 4, 8, 16, 32]:
            cases = pi_serial[:4] if b == 1 else (pi_serial[:b] if b <= 16 else pi_serial + pi_serial)
            inp = raw_dir / f"pi_b{b}_k{k}.jsonl"
            met = raw_dir / f"pi_b{b}_k{k}.json"
            write_jsonl(inp, cases, max_new_tokens=256)
            data, dt = run_qwen(
                args.binary,
                args.model,
                inp,
                met,
                [
                    "--max-seqs",
                    str(b),
                    "--max-batch-tokens",
                    "4096",
                    "--max-context",
                    "20480",
                    "--memory-fraction",
                    "0.96",
                    "--mtp-k",
                    str(k),
                    "--ignore-eos",
                    "--warmup",
                    "--repeat",
                    "3",
                ],
            )
            ts = [summarize_trial(tr, b, k) for tr in data["trials"]]
            agg = aggregate_repeats(ts, k)
            results["part_a_pi_fixed"][f"B{b}_K{k}"] = agg
            extra = (
                f"ver={agg['verify_ms_p50']:.2f} drf={agg['draft_ms_p50']} "
                f"d0_dir={agg['draft_direct_rate'][0]:.2f} alpha={agg['mean_alpha']:.2f}"
                if k > 0
                else ""
            )
            print(
                f"  Pi B={b:2d} K={k}: round={agg['wall_ms_p50']:.2f}ms "
                f"steady={agg['steady_decode_tok_s_p50']:.1f} tok/s {extra} ({dt:.1f}s)",
                flush=True,
            )
    (args.out_dir / "results_after.json").write_text(json.dumps(results, indent=2))

    # 4. Part B: W-A 512-token key sweep
    print("\n=== Step 4: W-A 512-token Key Sweep (After Fix) ===", flush=True)
    for k in [0, 3]:
        for b in [1, 4, 16, 32, 64, 96]:
            cases = wa_prompts[:b]
            inp = raw_dir / f"wa_b{b}_k{k}.jsonl"
            met = raw_dir / f"wa_b{b}_k{k}.json"
            write_jsonl(inp, cases, max_new_tokens=128)
            data, dt = run_qwen(
                args.binary,
                args.model,
                inp,
                met,
                [
                    "--max-seqs",
                    str(b),
                    "--max-batch-tokens",
                    "4096",
                    "--max-context",
                    "1088",
                    "--memory-fraction",
                    "0.98",
                    "--mtp-k",
                    str(k),
                    "--ignore-eos",
                    "--warmup",
                    "--repeat",
                    "3",
                ],
            )
            ts = [summarize_trial(tr, b, k) for tr in data["trials"]]
            agg = aggregate_repeats(ts, k)
            results["part_b_wa_sweep"][f"B{b}_K{k}"] = agg
            extra = (
                f"ver={agg['verify_ms_p50']:.2f} drf={agg['draft_ms_p50']} "
                f"d0_dir={agg['draft_direct_rate'][0]:.2f} alpha={agg['mean_alpha']:.2f}"
                if k > 0
                else ""
            )
            print(
                f"  WA B={b:2d} K={k}: round={agg['wall_ms_p50']:.2f}ms "
                f"steady={agg['steady_decode_tok_s_p50']:.1f} tok/s {extra} ({dt:.1f}s)",
                flush=True,
            )
    (args.out_dir / "results_after.json").write_text(json.dumps(results, indent=2))

    # 5. Part E: nsys GPU timeline breakdown on Pi (B=1, 4, 32) and W-A (B=1, 32)
    print("\n=== Step 5: nsys GPU Timeline Breakdown (After Fix) ===", flush=True)
    nsys_bin = shutil.which("nsys")
    if not nsys_bin:
        print("[S4-after] WARNING: nsys not found; skipping Step 5", flush=True)
    else:
        nsys_dir = raw_dir / "nsys"
        nsys_dir.mkdir(exist_ok=True)
        nsys_cases = [
            ("pi_B1_K3", pi_serial[:1], 1, 3, 20480),
            ("pi_B4_K3", pi_serial[:4], 4, 3, 20480),
            ("pi_B32_K3", pi_serial + pi_serial, 32, 3, 20480),
            ("wa_B1_K3", wa_prompts[:1], 1, 3, 1088),
            ("wa_B32_K3", wa_prompts[:32], 32, 3, 1088),
        ]
        for label, cases, b, k, ctx in nsys_cases:
            inp = nsys_dir / f"{label}.jsonl"
            met = nsys_dir / f"{label}.json"
            rep_base = nsys_dir / label
            sqlite_path = nsys_dir / f"{label}.sqlite"
            write_jsonl(inp, cases, max_new_tokens=64)
            cmd = [
                nsys_bin,
                "profile",
                "--force-overwrite=true",
                "--trace=cuda,nvtx",
                "--cuda-graph-trace=node",
                "--stats=false",
                "-o",
                str(rep_base),
                str(args.nvtx_binary),
                "--model",
                str(args.model),
                "--input",
                str(inp),
                "--metrics",
                str(met),
                "--flash-attention",
                "--cuda-graphs",
                "256",
                "--max-seqs",
                str(b),
                "--max-batch-tokens",
                "4096",
                "--max-context",
                str(ctx),
                "--memory-fraction",
                "0.96",
                "--mtp-k",
                str(k),
                "--ignore-eos",
                "--warmup",
                "--repeat",
                "1",
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                results["part_e_nsys"][label] = {"error": proc.stderr[-400:]}
                continue
            rep_file = Path(f"{rep_base}.nsys-rep")
            exp = subprocess.run(
                [nsys_bin, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_path), str(rep_file)],
                capture_output=True,
                text=True,
            )
            if exp.returncode != 0:
                results["part_e_nsys"][label] = {"error": exp.stderr[-400:]}
                continue
            summary = analyze_sqlite(sqlite_path, k)
            mdata = json.loads(met.read_text())
            summary["i2_crosscheck"] = summarize_trial(mdata["trials"][0], b, k)
            results["part_e_nsys"][label] = summary
            print(
                f"  nsys {label:10s}: round={summary.get('round_ms_p50')}ms "
                f"ver_gpu={summary.get('verify_gpu_ms_p50')}ms "
                f"cats={summary.get('verify_cats_ms_p50')} "
                f"drf_gpu={summary.get('draft_gpu_ms_p50')}",
                flush=True,
            )
            rep_file.unlink(missing_ok=True)
            sqlite_path.unlink(missing_ok=True)

    (args.out_dir / "results_after.json").write_text(json.dumps(results, indent=2))
    print(f"\n[S4-after] All done! Saved {args.out_dir / 'results_after.json'}", flush=True)


if __name__ == "__main__":
    main()
