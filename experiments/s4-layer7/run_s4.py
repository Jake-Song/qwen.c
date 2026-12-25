"""S4 MTP Round Breakdown benchmark driver for Colab A100.

Runs:
  A. Pi Coding serial prompts (real coding acceptance): B in {1, 2, 4, 8, 16, 32} x K in {0, 1, 2, 3}
  B. W-A 512-token prompts (clean T_ver vs T_0(4B) & high-B crossover):
     K=0 for B in {1, 2, 4, 8, 16, 32, 64, 96, 116, 128}
     K in {1, 2, 3} for B in {1, 4, 8, 16, 32, 64, 96}
  C. Acceptance mode: Pi 16 serial turns, B=1, EOS allowed, max_new_tokens=768, K in {0, 1, 2, 3}
  D. Prefill MTP overhead: 2K and 8K prompt, max_new_tokens=1, K in {0, 1, 3} (prefix cache off & on)
  E. nsys GPU-level timeline breakdown (--cuda-graph-trace=node) for B in {1, 4, 16, 32} x K in {0, 3}
"""

import argparse
import array
import gzip
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from analyze_nsys import analyze_sqlite

EXPECTED_PI_SHA256 = "09967d9506a0f8c86cac31d2fd11c5a05f6152759ae3dda4e82f2c7c7e4e83db"


def token_hash(ids):
    packed = array.array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed.tobytes()).hexdigest()


def prompt_ids(tokenizer, body):
    messages = []
    for original in body["messages"]:
        message = dict(original)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = dict(call["function"])
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
                calls.append({**call, "function": fn})
            message["tool_calls"] = calls
        messages.append(message)
    return tokenizer.apply_chat_template(
        messages,
        tools=body.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=False,
    )


def prepare_pi_serial(model_dir: Path, pi_tar: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    digests = []
    total_tokens = 0
    serial = []
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(pi_tar) as tf:
            tf.extractall(tmp)
        for path in sorted(Path(tmp).glob("*.json.gz")):
            with gzip.open(path, "rt") as f:
                sess = json.load(f)
            turns = []
            for idx, payload in enumerate(sess["payloads"]):
                key = f"{sess['id']}/{idx + 1}"
                ids = prompt_ids(tok, payload)
                total_tokens += len(ids)
                digests.append((key, token_hash(ids)))
                turns.append((key, ids))
            serial.append(turns[0])
            serial.append(turns[-1])
    digests.sort()
    sha = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
    assert sha == EXPECTED_PI_SHA256, f"Pi token hash mismatch: {sha} != {EXPECTED_PI_SHA256}"
    print(f"[S4] Verified 79 Pi turns ({total_tokens} tokens), sha256={sha[:16]}...", flush=True)
    print(f"[S4] Extracted {len(serial)} Pi serial turns, lengths={[len(x[1]) for x in serial]}", flush=True)
    return serial


def prepare_wa_prompts(model_dir: Path, wa_gz: Path, count: int = 128):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    with gzip.open(wa_gz, "rt") as f:
        items = json.load(f)
    prompts = []
    for i, item in enumerate(items[:count]):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": item["text"]}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
            enable_thinking=False,
        )
        prompts.append((f"wa-{i}", ids))
    lens = sorted({len(x[1]) for x in prompts})
    print(f"[S4] Prepared {len(prompts)} W-A prompts, unique lengths={lens[:5]}", flush=True)
    return prompts


def write_jsonl(path: Path, cases, max_new_tokens: int):
    with path.open("w") as f:
        for idx, (cid, ids) in enumerate(cases):
            row = {"id": f"{cid}#{idx}", "input_ids": ids, "max_new_tokens": max_new_tokens}
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def summarize_trial(trial: dict, batch_b: int, k_depth: int):
    cols = trial["step_trace_columns"]
    idx = {c: i for i, c in enumerate(cols)}
    trace = trial["step_trace"]

    expected_decode = batch_b * (k_depth + 1)
    steady = []
    all_decode = []
    for row in trace:
        dec = row[idx["decode_rows"]]
        pre = row[idx["prefill_rows"]]
        seg = row[idx["segments"]]
        if pre == 0 and dec > 0:
            all_decode.append(row)
            if seg == batch_b and dec == expected_decode:
                steady.append(row)

    # Drop the first 2 steady rounds (potential graph capture) if plenty of rounds exist
    use = steady[2:] if len(steady) > 8 else steady
    if not use:
        use = all_decode

    def med(col):
        vals = [r[idx[col]] for r in use]
        return statistics.median(vals) if vals else 0.0

    def mean(col):
        vals = [r[idx[col]] for r in use]
        return statistics.fmean(vals) if vals else 0.0

    res = {
        "seconds": trial["seconds"],
        "output_tokens": trial["output_tokens"],
        "output_tok_s": trial["output_tokens_per_second"],
        "steps": trial["steps"],
        "preemptions": trial["preemptions"],
        "steady_rounds": len(use),
        "total_steady_rounds": len(steady),
        "wall_ms_p50": med("wall_ms"),
        "wall_ms_mean": mean("wall_ms"),
        "cuda_graphs": trial["cuda_graphs"],
    }

    if k_depth > 0:
        mtp = trial["mtp"]
        res["verify_ms_p50"] = med("verify_ms")
        res["verify_ms_mean"] = mean("verify_ms")
        res["cpu_match_ms_p50"] = med("cpu_match_ms")
        res["post_draft_ms_p50"] = med("post_draft_ms")
        res["emitted_per_round_mean"] = mean("emitted")
        res["tokens_per_req_round"] = (mean("emitted") / batch_b) if batch_b else 0.0
        draft_ms_p50 = []
        draft_ms_mean = []
        draft_rows_mean = []
        draft_direct_rate = []
        for d in range(k_depth):
            draft_ms_p50.append(med(f"draft{d}_ms"))
            draft_ms_mean.append(mean(f"draft{d}_ms"))
            draft_rows_mean.append(mean(f"draft{d}_rows"))
            draft_direct_rate.append(mean(f"draft{d}_direct"))
        res["draft_ms_p50"] = draft_ms_p50
        res["draft_ms_mean"] = draft_ms_mean
        res["draft_sum_ms_p50"] = sum(draft_ms_p50)
        res["draft_rows_mean"] = draft_rows_mean
        res["draft_direct_rate"] = draft_direct_rate
        res["mtp_totals"] = mtp
        proposed = mtp["proposed_by_depth"][:k_depth]
        eligible = mtp["eligible_by_depth"][:k_depth]
        accepted = mtp["accepted_by_depth"][:k_depth]
        res["accept_rate_by_depth"] = [
            (accepted[d] / proposed[d]) if proposed[d] else 0.0 for d in range(k_depth)
        ]
        res["cond_accept_by_depth"] = [
            (accepted[d] / eligible[d]) if eligible[d] else 0.0 for d in range(k_depth)
        ]
        rounds = mtp["verification_rounds"] or 1
        res["mean_alpha"] = sum(accepted) / rounds
        t_round_s = res["wall_ms_p50"] / 1000.0
        res["steady_decode_tok_s"] = (
            (batch_b * (1.0 + res["mean_alpha"]) / t_round_s) if t_round_s > 0 else 0.0
        )
    else:
        t_round_s = res["wall_ms_p50"] / 1000.0
        res["steady_decode_tok_s"] = (batch_b / t_round_s) if t_round_s > 0 else 0.0
    return res


def run_qwen(binary: Path, model_dir: Path, input_jsonl: Path, metrics_json: Path, extra_args):
    cmd = [
        str(binary),
        "--model",
        str(model_dir),
        "--input",
        str(input_jsonl),
        "--metrics",
        str(metrics_json),
        "--flash-attention",
        "--cuda-graphs",
        "256",
        *extra_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    data = json.loads(metrics_json.read_text())
    return data, dt


def aggregate_repeats(trial_summaries, k_depth: int):
    def med(key):
        return round(statistics.median([t[key] for t in trial_summaries]), 4)

    out = {
        "repeats": len(trial_summaries),
        "steady_rounds": [t["steady_rounds"] for t in trial_summaries],
        "preemptions": sum(t["preemptions"] for t in trial_summaries),
        "output_tok_s_p50": med("output_tok_s"),
        "wall_ms_p50": med("wall_ms_p50"),
        "wall_ms_mean": med("wall_ms_mean"),
        "steady_decode_tok_s_p50": med("steady_decode_tok_s"),
        "cuda_graphs_last": trial_summaries[-1]["cuda_graphs"],
    }
    if k_depth > 0:
        out["verify_ms_p50"] = med("verify_ms_p50")
        out["cpu_match_ms_p50"] = med("cpu_match_ms_p50")
        out["post_draft_ms_p50"] = med("post_draft_ms_p50")
        out["draft_ms_p50"] = [
            round(statistics.median([t["draft_ms_p50"][d] for t in trial_summaries]), 4)
            for d in range(k_depth)
        ]
        out["draft_sum_ms_p50"] = round(sum(out["draft_ms_p50"]), 4)
        out["draft_rows_mean"] = [
            round(statistics.median([t["draft_rows_mean"][d] for t in trial_summaries]), 2)
            for d in range(k_depth)
        ]
        out["draft_direct_rate"] = [
            round(statistics.median([t["draft_direct_rate"][d] for t in trial_summaries]), 4)
            for d in range(k_depth)
        ]
        out["mean_alpha"] = med("mean_alpha")
        out["tokens_per_req_round"] = med("tokens_per_req_round")
        out["accept_rate_by_depth"] = [
            round(statistics.median([t["accept_rate_by_depth"][d] for t in trial_summaries]), 4)
            for d in range(k_depth)
        ]
        out["cond_accept_by_depth"] = [
            round(statistics.median([t["cond_accept_by_depth"][d] for t in trial_summaries]), 4)
            for d in range(k_depth)
        ]
        out["mtp_totals_last"] = trial_summaries[-1]["mtp_totals"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--nvtx-binary", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pi-tar", type=Path, required=True)
    p.add_argument("--wa-gz", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(exist_ok=True)

    # Record environment & GPU info
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,power.limit,power.default_limit,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    print(f"[S4] GPU: {gpu_info}", flush=True)

    pi_serial = prepare_pi_serial(args.model, args.pi_tar)
    wa_prompts = prepare_wa_prompts(args.model, args.wa_gz, 128)

    results = {
        "gpu": gpu_info,
        "pi_serial_lengths": [len(x[1]) for x in pi_serial],
        "part_a_pi_fixed": {},
        "part_b_wa_sweep": {},
        "part_c_pi_acceptance": {},
        "part_d_prefill_mtp": {},
        "part_e_nsys": {},
    }

    # ------------------------------------------------------------------
    # Part A: Pi Coding fixed-batch sweep (B in {1, 2, 4, 8, 16, 32} x K in {0, 1, 2, 3})
    # ------------------------------------------------------------------
    print("\n=== Part A: Pi Coding Fixed-Batch Sweep ===", flush=True)
    for k in [0, 1, 2, 3]:
        for b in [1, 2, 4, 8, 16, 32]:
            if b == 1:
                # 4 representative prompts (2 short ~1.8K, 2 long ~11-12K) run serially
                cases = pi_serial[:4]
            elif b <= 16:
                cases = pi_serial[:b]
            else:
                cases = pi_serial + pi_serial  # 32 requests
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

    # Save checkpoint after Part A
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Part B: W-A 512-token sweep (T_0(4B) baseline + high-B optimal K curve)
    # ------------------------------------------------------------------
    print("\n=== Part B: W-A 512-token Sweep (T_0(4B) & High-B Crossover) ===", flush=True)
    wa_grid = [
        (0, [1, 2, 4, 8, 16, 32, 64, 96, 116]),
        (1, [1, 4, 8, 16, 32, 64, 96]),
        (2, [1, 4, 8, 16, 32, 64, 96]),
        (3, [1, 4, 8, 16, 32, 64, 96]),
    ]
    for k, bs in wa_grid:
        for b in bs:
            cases = wa_prompts[:b]
            inp = raw_dir / f"wa_b{b}_k{k}.jsonl"
            met = raw_dir / f"wa_b{b}_k{k}.json"
            write_jsonl(inp, cases, max_new_tokens=128)
            try:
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
            except RuntimeError as exc:
                print(f"  WA B={b:3d} K={k}: SKIPPED ({exc.args[0].splitlines()[-1]})", flush=True)
                results["part_b_wa_sweep"][f"B{b}_K{k}"] = {"error": str(exc)[-300:]}
                continue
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
                f"  WA B={b:3d} K={k}: round={agg['wall_ms_p50']:.2f}ms "
                f"steady={agg['steady_decode_tok_s_p50']:.1f} tok/s {extra} ({dt:.1f}s)",
                flush=True,
            )

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Part C: Acceptance Mode (all 16 Pi serial turns, B=1, EOS allowed, max_new_tokens=768)
    # ------------------------------------------------------------------
    print("\n=== Part C: Pi 16 Serial Acceptance Mode (EOS allowed, max 768) ===", flush=True)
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

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Part D: Prefill MTP Overhead (2K & 8K prompt, inspect prefill step with max_new_tokens=8)
    # Using max_new_tokens=8 ensures propose=True so finish_mtp fills draft KV and proposes K drafts.
    # ------------------------------------------------------------------
    print("\n=== Part D: Prefill MTP Overhead (2K & 8K) ===", flush=True)
    long_prompt = max(pi_serial, key=lambda x: len(x[1]))[1]
    for plen in [2048, 8192]:
        base_case = [(f"pre-{plen}", long_prompt[:plen])]
        for pcache in [False, True]:
            for k in [0, 1, 3]:
                inp = raw_dir / f"prefill_{plen}_pc{int(pcache)}_k{k}.jsonl"
                met = raw_dir / f"prefill_{plen}_pc{int(pcache)}_k{k}.json"
                write_jsonl(inp, base_case, max_new_tokens=8)
                extra = [
                    "--max-seqs",
                    "1",
                    "--max-batch-tokens",
                    "8192",
                    "--max-context",
                    "16384",
                    "--memory-fraction",
                    "0.96",
                    "--mtp-k",
                    str(k),
                    "--ignore-eos",
                    "--warmup",
                    "--repeat",
                    "5",
                ]
                if pcache:
                    extra.append("--prefix-cache")
                data, _ = run_qwen(args.binary, args.model, inp, met, extra)
                wall_ms, ver_ms, d0_ms, d_sum_ms, d0_rows = [], [], [], [], []
                for tr in data["trials"]:
                    cols = tr["step_trace_columns"]
                    idx = {c: i for i, c in enumerate(cols)}
                    pre_steps = [r for r in tr["step_trace"] if r[idx["prefill_rows"]] > 0]
                    wall_ms.append(sum(r[idx["wall_ms"]] for r in pre_steps))
                    if k > 0:
                        ver_ms.append(sum(r[idx["verify_ms"]] for r in pre_steps))
                        d0_ms.append(sum(r[idx["draft0_ms"]] for r in pre_steps))
                        d_sum_ms.append(
                            sum(
                                sum(r[idx[f"draft{d}_ms"]] for d in range(k))
                                for r in pre_steps
                            )
                        )
                        d0_rows.append(sum(r[idx["draft0_rows"]] for r in pre_steps))
                entry = {
                    "wall_ms_p50": round(statistics.median(wall_ms), 3),
                    "wall_ms_all": [round(x, 3) for x in wall_ms],
                }
                if k > 0:
                    entry["verify_ms_p50"] = round(statistics.median(ver_ms), 3)
                    entry["draft0_ms_p50"] = round(statistics.median(d0_ms), 3)
                    entry["draft_sum_ms_p50"] = round(statistics.median(d_sum_ms), 3)
                    entry["draft0_rows"] = d0_rows[0] if d0_rows else 0
                key = f"L{plen}_pc{int(pcache)}_K{k}"
                results["part_d_prefill_mtp"][key] = entry
                print(f"  Prefill {key}: {entry}", flush=True)

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Part E: nsys GPU-level Timeline Profiling (B in {1, 4, 16, 32} x K in {0, 3})
    # ------------------------------------------------------------------
    print("\n=== Part E: nsys GPU Timeline Breakdown ===", flush=True)
    nsys_bin = shutil.which("nsys")
    if not nsys_bin:
        print("[S4] WARNING: nsys not found on PATH; skipping Part E", flush=True)
    else:
        nsys_dir = raw_dir / "nsys"
        nsys_dir.mkdir(exist_ok=True)
        for b in [1, 4, 16, 32]:
            for k in [0, 3]:
                cases = wa_prompts[:b]
                inp = nsys_dir / f"nsys_b{b}_k{k}.jsonl"
                met = nsys_dir / f"nsys_b{b}_k{k}.json"
                rep_base = nsys_dir / f"b{b}_k{k}"
                sqlite_path = nsys_dir / f"b{b}_k{k}.sqlite"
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
                    "2048",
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
                    print(f"  [nsys ERROR B={b} K={k}]: {proc.stderr[-500:]}", flush=True)
                    results["part_e_nsys"][f"B{b}_K{k}"] = {"error": proc.stderr[-500:]}
                    continue
                rep_file = Path(f"{rep_base}.nsys-rep")
                exp = subprocess.run(
                    [nsys_bin, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_path), str(rep_file)],
                    capture_output=True,
                    text=True,
                )
                if exp.returncode != 0:
                    print(f"  [nsys export ERROR B={b} K={k}]: {exp.stderr[-500:]}", flush=True)
                    results["part_e_nsys"][f"B{b}_K{k}"] = {"error": exp.stderr[-500:]}
                    continue
                summary = analyze_sqlite(sqlite_path, k)
                # Also attach wall-clock I2 summary from the same run for cross-check
                mdata = json.loads(met.read_text())
                summary["i2_crosscheck"] = summarize_trial(mdata["trials"][0], b, k)
                results["part_e_nsys"][f"B{b}_K{k}"] = summary
                print(
                    f"  nsys B={b:2d} K={k}: round={summary.get('round_ms_p50')}ms "
                    f"gpu_kern={summary.get('gpu_kernel_ms_p50')}ms "
                    f"idle={summary.get('gpu_idle_ms_p50')}ms ({summary.get('gpu_idle_pct_p50')}%) "
                    f"gaps={summary.get('inter_phase_gaps_ms_p50', summary.get('inter_step_gap_ms_p50'))}",
                    flush=True,
                )
                # Remove huge .nsys-rep & .sqlite after parsing to save disk space
                rep_file.unlink(missing_ok=True)
                sqlite_path.unlink(missing_ok=True)

    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[S4] All done! Saved {args.out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
