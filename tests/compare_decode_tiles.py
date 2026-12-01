"""Compare full-vocabulary logits for the 80-request MoE decode path on fixed histories."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

from validate import logsoftmax


def summarize(reference, candidate):
    lp, lq = logsoftmax(reference), logsoftmax(candidate)
    kl = (np.exp(lp) * (lp - lq)).sum(axis=-1)
    if not np.isfinite(kl).all():
        raise ValueError("Nonfinite logits or KL")
    return [(int(a == b), float(k), float(d)) for a, b, k, d in zip(
        reference.argmax(-1), candidate.argmax(-1), kl, np.abs(reference - candidate).max(-1))]


def metrics(rows):
    hits, kl, diff = zip(*rows)
    return dict(positions=len(rows), top1_matches=sum(hits), max_kl=max(kl),
                mean_kl=float(np.mean(kl)), max_abs_logit_diff=max(diff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qwen35")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="teacher-forced HF reference directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((args.reference / "cases.json").read_text())["cases"]
    vocab = json.loads((args.model / "config.json").read_text())["text_config"]["vocab_size"]
    steps = min(len(c["reference_token_ids"]) for c in cases)
    if steps < 2 or len(cases) > 80:
        raise ValueError("Expected fixed reference histories with at least one decode step")
    prompts = [c["prompt_token_ids"] for c in cases]
    forced = [c["reference_token_ids"][:steps] for c in cases]
    rng = random.Random(0)
    for _ in range(len(cases), 80):
        ids = [rng.randrange(min(10001, vocab)) for _ in range(16 + steps)]
        prompts.append(ids[:16])
        forced.append(ids[16:])
    data = "".join(json.dumps(dict(id=i, input_ids=p, max_new_tokens=steps, teacher_ids=t)) + "\n"
                   for i, (p, t) in enumerate(zip(prompts, forced)))
    pair = {"prefill": [], "decode80": []}
    hf = {16: [], 8: []}
    with tempfile.TemporaryDirectory() as root:
        root = Path(root)
        for tile in (16, 8):
            trial_file = root / f"metrics-{tile}.json"
            cmd = [args.binary, "--model", str(args.model), "--max-seqs", "80", "--max-batch-tokens", "2048",
                   "--max-context", str(max(map(len, prompts)) + steps), "--moe-decode-tile", str(tile),
                   "--ignore-eos", "--dump-logits", str(root / str(tile)), "--metrics", str(trial_file)]
            subprocess.run(cmd, input=data, text=True, stdout=subprocess.DEVNULL, check=True)
            trial = json.loads(trial_file.read_text())["trials"][0]
            if trial["steps"] != steps or trial["decode80_steps"] != steps - 1 or trial["output_tokens"] != 80 * steps:
                raise AssertionError("Expected one prefill followed by full 80-request decode steps")
        for i in range(80):
            logits = {tile: np.fromfile(root / str(tile) / f"{i}.f32", dtype="<f4").reshape(steps, vocab)
                      for tile in (16, 8)}
            comparison = summarize(logits[16], logits[8])
            pair["prefill"].append(comparison[0])
            pair["decode80"].extend(comparison[1:])
            if i < len(cases):
                ref = np.fromfile(args.reference / f"{i}.f32", dtype="<f4", count=steps*vocab).reshape(steps, vocab)
                for tile in (16, 8):
                    hf[tile].extend(summarize(ref, logits[tile])[1:])
    report = dict(tile16_to_tile8={name: metrics(rows) for name, rows in pair.items()},
                  hf_to_decode80={str(tile): metrics(rows) for tile, rows in hf.items()})
    groups = [*report["tile16_to_tile8"].values(), *report["hf_to_decode80"].values()]
    report["passed"] = all(group["top1_matches"] == group["positions"] and group["max_kl"] <= 0.05
                           for group in groups)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
