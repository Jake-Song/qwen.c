"""Lower bound of the MoE phase (40 layers) in one 80-request pure decode step on A100.

Each group of the phase takes max(FLOP / 312 TFLOP/s, HBM bytes / 1,935 GB/s). Weights stay in
HBM and every weight the step needs is read once; activations, launches and syncs cost nothing.
Every group is memory bound, so the bound is the weight bytes of the experts each layer uses.

Pass routing, stage times and a step trace with --measurements to compare against a run.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

BW, TENSOR = 1.935e12, 312e12

# Qwen3.5-35B-A3B text dimensions.
HIDDEN, VOCAB, EXPERTS, TOP, MID, SHARED, LAYERS, FULL = 2048, 248320, 256, 8, 512, 512, 40, 10
Q, KV, CHANNELS, VWIDTH, VHEADS, DV, CONV = 16 * 256, 2 * 256, 8192, 4096, 32, 128, 4
ROWS = 80

EXPERT = (2 * MID * HIDDEN + HIDDEN * MID) * 2  # gate_up [1024, 2048] + down [2048, 512], BF16
GATE_UP, DOWN = 2 * MID * HIDDEN * 2, HIDDEN * MID * 2
ROUTER_SHARED = (EXPERTS + 2 * SHARED + 1) * HIDDEN * 2  # router, shared gate/up, scalar gate
SHARED_DOWN = HIDDEN * SHARED * 2
FIXED = ROUTER_SHARED + SHARED_DOWN


def checkpoint_bytes():
    moe = (EXPERTS * HIDDEN + EXPERTS * EXPERT // 2 + 3 * SHARED * HIDDEN + HIDDEN) * 2
    full = (2 * Q * HIDDEN + 2 * KV * HIDDEN + HIDDEN * Q) * 2 + 2 * 256 * 2
    # The linear-attention norm weight and A_log are FP32, dt_bias is BF16.
    linear = (CHANNELS * HIDDEN + VWIDTH * HIDDEN + 2 * VHEADS * HIDDEN + HIDDEN * VWIDTH) * 2
    linear += CHANNELS * CONV * 2 + DV * 4 + VHEADS * 4 + VHEADS * 2
    layers = LAYERS * (moe + 2 * HIDDEN * 2) + FULL * full + (LAYERS - FULL) * linear
    return 2 * VOCAB * HIDDEN * 2 + HIDDEN * 2 + layers


def group_us(nbytes, flop):
    return max(flop / TENSOR, nbytes / BW) * 1e6


def bound_ms(active):
    """Bound for a step whose layers use `active` distinct experts on average."""
    return LAYERS * (active * EXPERT + FIXED) / BW * 1e3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-report", type=Path, help="check model dimensions against a run"
    )
    parser.add_argument(
        "--measurements",
        nargs=3,
        type=Path,
        metavar=("ROUTING", "BREAKDOWN", "TRACE"),
        help="compare the bounds with these three profiling reports",
    )
    args = parser.parse_args()
    if args.checkpoint_report:
        recorded = json.loads(args.checkpoint_report.read_text())["checkpoint"]
        if checkpoint_bytes() != recorded["text_weight_bytes"]:
            raise ValueError("model dimensions do not match the recorded checkpoint size")

    print("Per layer, 80 tokens:")
    groups = [
        ("router + shared gate/up + scalar gate", ROUTER_SHARED, 2 * ROWS * HIDDEN * 1281),
        ("E routed experts, 640 rows", EXPERT, ROWS * TOP * EXPERT),
        ("shared down", SHARED_DOWN, 2 * ROWS * SHARED * HIDDEN),
    ]
    for name, nbytes, flop in groups:
        scale = "E x " if name.startswith("E ") else ""
        print(
            f"  {name:38s} {scale}{nbytes:,} B  memory {scale}{nbytes / BW * 1e6:.2f} us"
            f"  compute {flop / TENSOR * 1e6:.2f} us"
        )
    per_expert = LAYERS * EXPERT / BW * 1e3
    print(
        f"T = {LAYERS * FIXED / BW * 1e3:.3f} ms + {per_expert:.4f} ms x E"
        "  (E: distinct experts per layer)\n"
    )

    uniform = EXPERTS * (1 - (1 - TOP / EXPERTS) ** ROWS)
    print(
        f"uniform routing E {uniform:.1f}: {bound_ms(uniform):.2f} ms;"
        f" maximum reuse E {TOP}: {bound_ms(TOP):.2f} ms"
    )

    if not args.measurements:
        return
    routing, breakdown_path, trace_path = args.measurements
    replay = json.loads(routing.read_text())["same_route_replay"]
    active = {}
    for sample in replay["samples"]:
        counts = [layer["expert_counts"] for layer in sample["layers"]]
        if any(sum(c) != ROWS * TOP for c in counts):
            raise ValueError("a layer does not hold 640 assignments")
        used = [sum(n > 0 for n in c) for c in counts]
        tiles = mean(sum(math.ceil(n / 16) for n in c) for c in counts)
        active[sample["decode80_step"]] = mean(used)
        print(
            f"decode80 #{sample['decode80_step']:<3d} (step {sample['step']:4d}):"
            f" E {mean(used):5.1f} (layers {min(used)}-{max(used)}), exact tiles {tiles:5.1f},"
            f" bound {bound_ms(mean(used)):5.2f} ms"
        )

    # Stage times of the same three steps on the instance used for the all-step figures. Router
    # and shared stages were stored only by the earlier same-route replay; they do not depend on
    # the tile count mode.
    breakdown = json.loads(breakdown_path.read_text())["runs"]
    exact = breakdown["moe-16-exact"]
    e3 = mean(s["active_experts_mean"] for s in exact["samples"])
    stages = exact["mean_stage_ms_across_40_layers"]["16"]

    def replayed(key):
        return mean(sum(layer[key] for layer in s["layers"]) for s in replay["samples"])

    router, shared = replayed("router_ms"), replayed("shared_combine_ms")
    rows = [
        ("router GEMM + top-8", router, LAYERS * ROUTER_SHARED / BW * 1e3),
        ("tile offsets, host sync, permute, pointers", stages["pack"], 0),
        ("expert gate/up GEMM", stages["gate_up_gemm"], LAYERS * e3 * GATE_UP / BW * 1e3),
        ("SwiGLU", stages["swiglu"], 0),
        ("expert down GEMM", stages["down_gemm"], LAYERS * e3 * DOWN / BW * 1e3),
        ("shared SwiGLU, down, combine", shared, LAYERS * SHARED_DOWN / BW * 1e3),
    ]
    print(f"\nRecorded three steps, exact tiles, E {e3:.1f}:")
    for name, measured, low in rows:
        print(
            f"  {name:44s} measured {measured:6.2f}  bound {low:6.2f}  gap {measured - low:5.2f} ms"
        )
    measured3 = sum(r[1] for r in rows)
    print(
        f"  {'total':44s} measured {measured3:6.2f}  bound {bound_ms(e3):6.2f}"
        f"  gap {measured3 - bound_ms(e3):5.2f} ms"
    )

    # Average E over the decode80 steps. In the bounded-tile trace the MoE time of a step
    # grows linearly with E; the 1st and 64th steps share their routing with the replay.
    trace = json.loads(trace_path.read_text())
    cols = trace["columns"]
    a, b = cols.index("moe_after_full_attention_ms"), cols.index("moe_after_delta_net_ms")
    moe = [r[a] + r[b] for r in trace["steps"] if r[0] == ROWS and r[1] == 0]
    slope = (moe[63] - moe[0]) / (active[64] - active[1])
    print(
        f"\nbounded trace: {len(moe)} decode80 steps, slope {slope:.4f} ms per expert;"
        f" #513 at {moe[512]:.2f} ms -> E {active[1] + (moe[512] - moe[0]) / slope:.1f}"
    )
    calibrated = active[1] + (mean(moe) - moe[0]) / slope

    # Upper limit from the exact path: every extra expert costs at least its weight read.
    kind = breakdown["phases-16-exact"]["trials"][0]["step_kinds"]["decode80"]
    phase = (
        (
            kind["gpu_seconds"]["moe_after_full_attention"]
            + kind["gpu_seconds"]["moe_after_delta_net"]
        )
        / kind["steps"]
        * 1e3
    )
    ceiling = e3 + (phase - measured3) / per_expert
    print(
        f"all-step mean {mean(moe):.2f} ms -> E {calibrated:.1f};"
        f" exact path {phase:.2f} ms vs recorded steps {measured3:.2f} ms -> E <= {ceiling:.1f}"
    )
    lo, hi = sorted((ceiling, calibrated))
    print(
        f"all-step bound {bound_ms(lo):.2f}-{bound_ms(hi):.2f} ms;"
        f" measured {phase:.2f} ms is {phase / bound_ms(hi):.2f}-{phase / bound_ms(lo):.2f}x"
    )


if __name__ == "__main__":
    main()
