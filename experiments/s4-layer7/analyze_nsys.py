"""Analyze nsys SQLite exports for S4 MTP round GPU-active vs GPU-idle breakdown."""

import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals.sort()
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def sum_intervals_in_window(merged, win_start, win_end):
    total = 0
    for s, e in merged:
        if e <= win_start:
            continue
        if s >= win_end:
            break
        a = max(s, win_start)
        b = min(e, win_end)
        if b > a:
            total += b - a
    return total


def classify_kernel(name):
    low = name.lower()
    if "delta_scan" in low or "delta_inputs" in low or "convolution_k4" in low or "gated_norm" in low or "fla_" in low:
        return "gdn"
    if "expert_gemm" in low or "route_" in low or "tile_offsets" in low or "pack_experts" in low or "combine" in low or "swiglu" in low:
        return "moe"
    if "flash_fwd" in low or "prepare_attention" in low or "gate_attention" in low or "attention" in low:
        return "attention"
    if "gemm" in low or "cutlass" in low or "ampere_bf16" in low or "sm80_xmma" in low or "cublas" in low or "nvjet" in low or "splitk" in low:
        return "dense_gemm"
    if "mtp" in low or "sample" in low or "argmax" in low or "gumbel" in low:
        return "mtp_sample"
    if "norm" in low or "embed" in low or "residual" in low:
        return "norm_embed"
    return "other"


def load_strings(conn):
    cur = conn.cursor()
    return {row[0]: row[1] for row in cur.execute("SELECT id, value FROM StringIds")}


def analyze_sqlite(path: Path, k_depth: int):
    conn = sqlite3.connect(str(path))
    strings = load_strings(conn)
    cur = conn.cursor()

    # Load all GPU kernels (CUPTI_ACTIVITY_KIND_KERNEL)
    kernels = []
    for start, end, short_id, demangled_id, grid_x, grid_y, grid_z in cur.execute(
        """
        SELECT start, end, shortName, demangledName, gridX, gridY, gridZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        ORDER BY start
        """
    ):
        name = strings.get(demangled_id) or strings.get(short_id) or str(short_id)
        kernels.append((start, end, name, grid_x, grid_y, grid_z))

    # Load GPU memcpy/memset if present
    memops = []
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for start, end, copy_kind, byte_count in cur.execute(
            "SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
        ):
            memops.append((start, end, copy_kind, byte_count))

    # Load NVTX CPU ranges (NVTX_EVENTS, eventType=59 for PushPop ranges)
    nvtx_ranges = []
    if "NVTX_EVENTS" in tables:
        for start, end, text, text_id in cur.execute(
            """
            SELECT start, end, text, textId
            FROM NVTX_EVENTS
            WHERE end IS NOT NULL AND end > start
            ORDER BY start
            """
        ):
            label = text if text else strings.get(text_id, "")
            if label:
                nvtx_ranges.append((start, end, label))

    conn.close()

    # Build merged GPU busy intervals (kernels only, and kernels+memops)
    kernel_merged = merge_intervals([(s, e) for s, e, *_ in kernels])
    all_gpu_merged = merge_intervals(
        [(s, e) for s, e, *_ in kernels] + [(s, e) for s, e, *_ in memops]
    )

    # Group NVTX engine_step ranges to identify rounds.
    # Because warmup runs first (tiny 2-token outputs) and steady-state decode runs in the middle,
    # filter engine_step ranges that are followed by finish_mtp (for K>0) or take the middle 60% of
    # the last contiguous cluster of decode steps.
    engine_steps = [(s, e) for s, e, lbl in nvtx_ranges if lbl == "engine_step"]
    finish_mtps = [(s, e) for s, e, lbl in nvtx_ranges if lbl == "finish_mtp"]
    drafts_by_d = {
        d: [(s, e) for s, e, lbl in nvtx_ranges if lbl == f"draft[{d}]"]
        for d in range(max(k_depth, 1))
    }

    if len(engine_steps) < 10:
        return {
            "file": path.name,
            "error": f"too few engine_step NVTX ranges: {len(engine_steps)}",
            "total_kernels": len(kernels),
            "total_nvtx": len(nvtx_ranges),
        }

    # Skip warmup and prefill: take steady-state decode rounds from the middle of the main trial.
    # Warmup has <= 5 steps; prefill is the first 1-3 steps of the main run (noticeably longer or before decode).
    # Find the longest steady-state run by skipping the first 25% and last 15% of engine_steps.
    n_steps = len(engine_steps)
    lo = max(8, int(n_steps * 0.25))
    hi = max(lo + 1, int(n_steps * 0.85))

    round_records = []
    for idx in range(lo, hi - 1):
        s_start, s_end = engine_steps[idx]
        next_start, _ = engine_steps[idx + 1]
        round_dur = next_start - s_start
        if round_dur <= 0:
            continue

        # Find finish_mtp inside [s_end - 1ms, next_start]
        fm = None
        for fs, fe in finish_mtps:
            if fs >= s_start and fe <= next_start + 50_000:
                fm = (fs, fe)
                break

        d_spans = []
        if k_depth > 0 and fm is not None:
            for d in range(k_depth):
                found = None
                for ds, de in drafts_by_d[d]:
                    if ds >= fm[0] and de <= fm[1] + 50_000:
                        found = (ds, de)
                        break
                d_spans.append(found)
            if any(x is None for x in d_spans):
                continue

        # Compute GPU active & idle time within the entire round [s_start, next_start]
        gpu_kern_ns = sum_intervals_in_window(kernel_merged, s_start, next_start)
        gpu_all_ns = sum_intervals_in_window(all_gpu_merged, s_start, next_start)
        gpu_idle_ns = round_dur - gpu_all_ns

        # Verify GPU active inside [s_start, s_end]
        ver_wall_ns = s_end - s_start
        ver_gpu_ns = sum_intervals_in_window(kernel_merged, s_start, s_end)
        ver_idle_ns = ver_wall_ns - sum_intervals_in_window(all_gpu_merged, s_start, s_end)

        # Kernel category breakdown inside Verify and inside Draft[d]
        ver_cats = {}
        for ks, ke, kname, *_ in kernels:
            if ke <= s_start:
                continue
            if ks >= s_end:
                break
            dur = min(ke, s_end) - max(ks, s_start)
            if dur > 0:
                cat = classify_kernel(kname)
                ver_cats[cat] = ver_cats.get(cat, 0) + dur

        rec = {
            "round_ms": round_dur / 1e6,
            "gpu_kernel_ms": gpu_kern_ns / 1e6,
            "gpu_all_ms": gpu_all_ns / 1e6,
            "gpu_idle_ms": gpu_idle_ns / 1e6,
            "gpu_idle_pct": 100.0 * gpu_idle_ns / round_dur,
            "verify_wall_ms": ver_wall_ns / 1e6,
            "verify_gpu_ms": ver_gpu_ns / 1e6,
            "verify_idle_ms": ver_idle_ns / 1e6,
            "verify_cats_ms": {k: v / 1e6 for k, v in ver_cats.items()},
        }

        if k_depth > 0 and d_spans:
            # Gaps between consecutive GPU-executing phases
            # gap_0: verify end -> draft[0] start (CPU match + draft0 prep)
            # gap_d: draft[d-1] end -> draft[d] start (CPU next-draft prep)
            # gap_tail: draft[K-1] end -> next engine_step start (post_draft + loop overhead)
            gaps_ms = []
            prev_end = s_end
            draft_wall_ms = []
            draft_gpu_ms = []
            draft_idle_ms = []
            draft_kern_counts = []
            for d, (ds, de) in enumerate(d_spans):
                gaps_ms.append((ds - prev_end) / 1e6)
                d_kern = sum_intervals_in_window(kernel_merged, ds, de)
                d_all = sum_intervals_in_window(all_gpu_merged, ds, de)
                d_cnt = sum(1 for ks, ke, *_ in kernels if ke > ds and ks < de)
                draft_wall_ms.append((de - ds) / 1e6)
                draft_gpu_ms.append(d_kern / 1e6)
                draft_idle_ms.append(((de - ds) - d_all) / 1e6)
                draft_kern_counts.append(d_cnt)
                prev_end = de
            gaps_ms.append((next_start - prev_end) / 1e6)

            rec["draft_wall_ms"] = draft_wall_ms
            rec["draft_gpu_ms"] = draft_gpu_ms
            rec["draft_idle_ms"] = draft_idle_ms
            rec["draft_kernel_counts"] = draft_kern_counts
            rec["inter_phase_gaps_ms"] = gaps_ms
            rec["sum_inter_phase_gaps_ms"] = sum(gaps_ms)
        else:
            rec["inter_step_gap_ms"] = (next_start - s_end) / 1e6

        round_records.append(rec)

    if not round_records:
        return {
            "file": path.name,
            "error": "no valid steady-state rounds matched",
            "n_engine_steps": n_steps,
            "n_finish_mtp": len(finish_mtps),
        }

    # Aggregate medians across steady-state rounds
    def med(vals):
        return round(statistics.median(vals), 4)

    summary = {
        "file": path.name,
        "k_depth": k_depth,
        "steady_rounds": len(round_records),
        "round_ms_p50": med([r["round_ms"] for r in round_records]),
        "gpu_kernel_ms_p50": med([r["gpu_kernel_ms"] for r in round_records]),
        "gpu_all_ms_p50": med([r["gpu_all_ms"] for r in round_records]),
        "gpu_idle_ms_p50": med([r["gpu_idle_ms"] for r in round_records]),
        "gpu_idle_pct_p50": med([r["gpu_idle_pct"] for r in round_records]),
        "verify_wall_ms_p50": med([r["verify_wall_ms"] for r in round_records]),
        "verify_gpu_ms_p50": med([r["verify_gpu_ms"] for r in round_records]),
        "verify_idle_ms_p50": med([r["verify_idle_ms"] for r in round_records]),
    }
    all_cats = sorted({c for r in round_records for c in r["verify_cats_ms"]})
    summary["verify_cats_ms_p50"] = {
        c: med([r["verify_cats_ms"].get(c, 0.0) for r in round_records]) for c in all_cats
    }

    if k_depth > 0:
        summary["draft_wall_ms_p50"] = [
            med([r["draft_wall_ms"][d] for r in round_records]) for d in range(k_depth)
        ]
        summary["draft_gpu_ms_p50"] = [
            med([r["draft_gpu_ms"][d] for r in round_records]) for d in range(k_depth)
        ]
        summary["draft_idle_ms_p50"] = [
            med([r["draft_idle_ms"][d] for r in round_records]) for d in range(k_depth)
        ]
        summary["draft_kernel_counts_p50"] = [
            med([r["draft_kernel_counts"][d] for r in round_records]) for d in range(k_depth)
        ]
        summary["inter_phase_gaps_ms_p50"] = [
            med([r["inter_phase_gaps_ms"][i] for r in round_records]) for i in range(k_depth + 1)
        ]
        summary["sum_inter_phase_gaps_ms_p50"] = med(
            [r["sum_inter_phase_gaps_ms"] for r in round_records]
        )
    else:
        summary["inter_step_gap_ms_p50"] = med([r["inter_step_gap_ms"] for r in round_records])

    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--k", type=int, required=True)
    args = p.parse_args()
    print(json.dumps(analyze_sqlite(args.sqlite, args.k), indent=2))


if __name__ == "__main__":
    main()
