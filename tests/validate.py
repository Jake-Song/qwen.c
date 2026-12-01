"""Check teacher-forced logits and cached generation under different batch schedules."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def logsoftmax(x):
    x = x.astype(np.float64) - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def check_sampling(binary, model, cases):
    def generate(slots, order, seed):
        batch = [
            dict(
                id=i,
                input_ids=cases[i]["prompt_token_ids"],
                max_new_tokens=3,
                temperature=0.7,
                seed=seed,
            )
            for i in order
        ]
        cmd = [
            binary,
            "--model",
            str(model),
            "--max-seqs",
            str(slots),
            "--max-batch-tokens",
            "5",
            "--ignore-eos",
        ]
        proc = subprocess.run(
            cmd,
            input="".join(json.dumps(r) + "\n" for r in batch),
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
        return {r["id"]: r["output_ids"] for r in map(json.loads, proc.stdout.splitlines())}

    ids = list(range(len(cases)))
    first = generate(1, ids, 19)

    if generate(2, reversed(ids), 19) != first:
        raise AssertionError("Seeded tiny-model sampling changed with request order")
    if generate(2, ids, 20) == first:
        raise AssertionError("Changing the sampling seed had no effect")


def check_decode80_dispatch(binary, model, root):
    # Three 80-row steps: all prefill, 79 decode + one new prompt, then all decode.
    limits = [1] + [3] * 79 + [2]
    requests = [dict(id=i, input_ids=[i + 1], max_new_tokens=n) for i, n in enumerate(limits)]
    data = "".join(json.dumps(row) + "\n" for row in requests)
    outputs = []

    for tile, extra in ((16, []), (8, []), (16, ["--moe-exact-tiles"])):
        metrics = root / f"decode80-{tile}{'-exact' if extra else ''}.json"
        cmd = [
            binary,
            "--model",
            str(model),
            "--max-seqs",
            "80",
            "--max-batch-tokens",
            "80",
            "--max-context",
            "8",
            "--ignore-eos",
            "--moe-decode-tile",
            str(tile),
            "--metrics",
            str(metrics),
            *extra,
        ]
        proc = subprocess.run(cmd, input=data, text=True, stdout=subprocess.PIPE, check=True)
        trial = json.loads(metrics.read_text())["trials"][0]

        if (
            trial["steps"] != 3
            or trial["decode80_steps"] != 1
            or trial["decode_batch_histogram"] != {"79": 1, "80": 1}
        ):
            raise AssertionError(
                "Misclassified a mixed or single-token prefill batch as pure decode"
            )

        outputs.append(
            {r["id"]: r["output_ids"] for r in map(json.loads, proc.stdout.splitlines())}
        )

    if any(o != outputs[0] for o in outputs) or [len(outputs[0][i]) for i in range(81)] != limits:
        raise AssertionError("Unexpected output with a tightly sized MoE tile workspace")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary", default="./qwen35")
    p.add_argument(
        "--test-generation",
        action="store_true",
        help="check both stop IDs and seeded sampling on the tiny fixture",
    )
    args = p.parse_args()
    cases = json.loads((args.reference / "cases.json").read_text())["cases"]
    vocab = json.loads((args.model / "config.json").read_text())["text_config"]["vocab_size"]
    maximum = max(len(c["prompt_token_ids"]) for c in cases)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        for label, slots, order in [
            ("singleton", 1, list(range(len(cases)))),
            ("mixed", 2, list(range(len(cases)))),
            ("reordered", 2, list(reversed(range(len(cases))))),
        ]:
            requests = []

            for i in order:
                case = cases[i]
                forced = case["reference_token_ids"]
                requests.append(
                    dict(
                        id=i,
                        input_ids=case["prompt_token_ids"],
                        max_new_tokens=len(forced),
                        teacher_ids=forced,
                    )
                )

            dump = tmp / label
            cmd = [
                args.binary,
                "--model",
                str(args.model),
                "--max-seqs",
                str(slots),
                "--max-batch-tokens",
                str(min(128, max(5, maximum // 2))),
                "--max-context",
                str(maximum + 12),
                "--dump-logits",
                str(dump),
                "--ignore-eos",
            ]
            data = "".join(json.dumps(r) + "\n" for r in requests)
            proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, text=True, check=True)
            results = {r["id"]: r for r in map(json.loads, proc.stdout.splitlines())}

            if set(results) != set(order):
                raise AssertionError("Missing completions")

            for j, i in enumerate(order):
                ref = np.fromfile(args.reference / f"{i}.f32", dtype="<f4").reshape(-1, vocab)
                actual = np.fromfile(dump / f"{j}.f32", dtype="<f4").reshape(ref.shape)
                lp, lq = logsoftmax(ref), logsoftmax(actual)
                kl = (np.exp(lp) * (lp - lq)).sum(-1)

                if not np.isfinite(kl).all():
                    raise ValueError("Nonfinite candidate distribution")

                for pos, token in enumerate(cases[i]["reference_token_ids"]):
                    sampled = results[i]["output_ids"][pos]

                    if (
                        sampled != int(actual[pos].argmax())
                        or results[i]["finish_reason"] != "length"
                    ):
                        raise AssertionError("Inconsistent greedy sampling or stop reason")

                    rows.append(
                        dict(
                            run=label,
                            case=i,
                            position=pos,
                            expected=token,
                            actual=sampled,
                            kl=float(kl[pos]),
                        )
                    )

        if args.test_generation:
            model = tmp / "eos-model"
            model.mkdir()

            for path in args.model.iterdir():
                if path.is_file() and path.name != "generation_config.json":
                    (model / path.name).symlink_to(path.resolve())

            stops = [case["reference_token_ids"][0] for case in cases[:2]]

            if len(set(stops)) != 2:
                raise AssertionError("EOS test requires two distinct first tokens")

            (model / "generation_config.json").write_text(json.dumps({"eos_token_id": stops}))
            batch = [
                dict(id=i, input_ids=c["prompt_token_ids"], max_new_tokens=4)
                for i, c in enumerate(cases[:2])
            ]
            batch.append(dict(id=2, input_ids=[1], max_new_tokens=0))
            cmd = [args.binary, "--model", str(model), "--max-seqs", "1", "--max-batch-tokens", "5"]
            proc = subprocess.run(
                cmd,
                input="".join(json.dumps(r) + "\n" for r in batch),
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            result = {
                r["id"]: (r["output_ids"], r["finish_reason"])
                for r in map(json.loads, proc.stdout.splitlines())
            }

            if result != {0: ([stops[0]], "eos"), 1: ([stops[1]], "eos"), 2: ([], "length")}:
                raise AssertionError(f"Unexpected EOS results: {result}")

            check_sampling(args.binary, args.model, cases)
            check_decode80_dispatch(args.binary, args.model, tmp)
    report = dict(
        positions=len(rows),
        matches=sum(r["actual"] == r["expected"] for r in rows),
        max_kl=max(r["kl"] for r in rows),
        rows=rows,
    )
    report["passed"] = report["matches"] == len(rows) and report["max_kl"] <= 0.05

    if args.test_generation:
        report["generation_checks"] = [
            "both_eos_ids",
            "zero_output_length",
            "slot_reuse",
            "per_request_seed",
            "decode80_mixed_and_tight_workspace",
        ]

    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "rows"})

    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
