"""Check the shared attention/GDN cache pool on Qwen3.5-35B-A3B against a baseline build.

Run with a binary from the change under test and one from an earlier commit:

    python tests/shared_pool.py --model model --binary ./qwen35 --baseline old/qwen35

The regression step requires identical output IDs and full-vocabulary logits across batch
geometries, FlashAttention, MTP and prefix caching. The preemption step shrinks the pool with
--memory-fraction until every resident request waits for its second KV block, then compares
teacher-forced logits with the batch-geometry noise of an unconstrained 4-way run.
"""

import argparse
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# Qwen3.5-35B-A3B: one request slot holds 30 GDN layer checkpoints of 2,146,304 bytes.
SLOT_BYTES = 30 * 2146304


def run(binary, model, requests, *flags, dump=None, metrics=None):
    cmd = [binary, "--model", model, "--ignore-eos", *map(str, flags)]
    if dump:
        cmd += ["--dump-logits", str(dump)]
    if metrics:
        cmd += ["--metrics", str(metrics)]
    data = "".join(json.dumps(r) + "\n" for r in requests)
    p = subprocess.run(cmd, check=False, input=data, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd} failed:\n{p.stderr[-4000:]}")
    return {r["id"]: r for r in map(json.loads, p.stdout.splitlines())}, p.stderr


def prompts(seed, lengths):
    rng = random.Random(seed)
    # Ordinary vocabulary IDs, away from the special tokens at the top of the range.
    return [[rng.randrange(100, 150000) for _ in range(n)] for n in lengths]


def regression(args, label, flags, slots, lengths, new_tokens, baseline_flags=None):
    reqs = [
        {"id": i, "input_ids": p, "max_new_tokens": new_tokens}
        for i, p in enumerate(prompts(len(lengths) * 7 + slots, lengths))
    ]
    context = max(lengths) + new_tokens + 16
    common = ["--max-seqs", slots, "--max-context", context, "--max-batch-tokens", 2048]
    old = flags if baseline_flags is None else baseline_flags
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a, _ = run(args.baseline, args.model, reqs, *common, *old, dump=tmp / "old")
        b, _ = run(args.binary, args.model, reqs, *common, *flags, dump=tmp / "new")
        ids = all(a[i]["output_ids"] == b[i]["output_ids"] for i in a)
        logits = all(
            (tmp / "old" / f"{i}.f32").read_bytes() == (tmp / "new" / f"{i}.f32").read_bytes()
            for i in range(len(reqs))
        )
    print(f"{label}: output IDs equal={ids}, logits byte-equal={logits}", flush=True)
    assert ids and logits, label


def logsoftmax(x):
    x = x.astype(np.float64) - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def preemption(args):
    # Eight 1,000-token prompts start with one 1,088-token block and need a second during
    # decode. A pool of at most eight blocks leaves every resident waiting at that boundary.
    reqs = [
        {"id": i, "input_ids": p, "max_new_tokens": 200}
        for i, p in enumerate(prompts(99, [1000] * 8))
    ]
    base = ["--max-context", 1300, "--max-batch-tokens", 2048, "--flash-attention"]
    total = (
        int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
        )
        * 2**20
    )
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        greedy, log = run(args.binary, args.model, reqs, "--max-seqs", 8, *base)
        before, after, transient = map(
            int,
            re.search(
                r"free before/after (\d+)/(\d+) bytes, sampled transient headroom (\d+)", log
            ).groups(),
        )
        for r in reqs:
            r["teacher_ids"] = greedy[r["id"]]["output_ids"]
        # Leave room for eight slots; startup variation adds a few blocks on top.
        fraction = 1 - (min(before, after) - transient - 8 * SLOT_BYTES) / total
        configs = {
            "seqs8": ["--max-seqs", 8],
            "seqs4": ["--max-seqs", 4],
            "seqs8_tight": ["--max-seqs", 8, "--memory-fraction", f"{fraction:.6f}"],
        }
        for name, flags in configs.items():
            res, log = run(
                args.binary,
                args.model,
                reqs,
                *flags,
                *base,
                dump=tmp / name,
                metrics=tmp / f"{name}.json",
            )
            assert all(len(r["output_ids"]) == 200 for r in res.values()), name
            m = json.loads((tmp / f"{name}.json").read_text())["trials"][0]
            out[name] = {
                "preemptions": m["preemptions"],
                "recomputed_tokens": m["recomputed_tokens"],
                "kv_pages": int(re.search(r"(\d+) KV pages", log).group(1)),
            }
        vocab = json.loads((Path(args.model) / "config.json").read_text())["text_config"][
            "vocab_size"
        ]

        def load(name, i):
            return np.fromfile(tmp / name / f"{i}.f32", dtype="<f4").reshape(-1, vocab)

        for name in ("seqs4", "seqs8_tight"):
            kls, agree, rows = [], 0, 0
            for i in range(len(reqs)):
                lp, lq = logsoftmax(load("seqs8", i)), logsoftmax(load(name, i))
                kls.append((np.exp(lp) * (lp - lq)).sum(-1))
                agree += int((lp.argmax(-1) == lq.argmax(-1)).sum())
                rows += lp.shape[0]
            kl = np.concatenate(kls)
            out[name] |= {
                "kl_mean": float(kl.mean()),
                "kl_p99": float(np.quantile(kl, 0.99)),
                "kl_max": float(kl.max()),
                "argmax_agree": agree / rows,
            }
    print(json.dumps(out, indent=1), flush=True)
    tight, noise = out["seqs8_tight"], out["seqs4"]
    assert tight["preemptions"] > 0, "the constrained pool did not preempt"
    assert tight["kl_mean"] <= 2 * noise["kl_mean"], "recomputation exceeds batch noise"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", default="./qwen35")
    parser.add_argument("--baseline", help="qwen35 from an earlier commit for the regression")
    args = parser.parse_args()
    if args.baseline:
        lengths = [17, 600, 1088, 1089, 2500]
        regression(args, "singleton recurrent", [], 1, lengths, 24)
        regression(args, "singleton flash", ["--flash-attention"], 1, lengths, 24)
        regression(args, "batch4 flash", ["--flash-attention"], 4, lengths, 24)
        regression(args, "batch4 flash mtp3", ["--flash-attention", "--mtp-k", 3], 4, lengths, 24)
        # Baselines before the per-group limit was removed take the limit as a value. They save
        # a GDN state at every boundary, which cuts prefill chunks there, as `all` does.
        regression(
            args,
            "batch4 flash prefix",
            ["--flash-attention", "--prefix-cache", "--prefix-retention", "all"],
            4,
            lengths,
            24,
            baseline_flags=["--flash-attention", "--prefix-cache", 16],
        )
    preemption(args)
