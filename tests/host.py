"""Exercise checkpoint and request validation without initializing CUDA."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="tiny fixture created by reference.py")
    p.add_argument("--binary", default="./qwen35")
    args = p.parse_args()

    def run(model, *flags, data="", error=None):
        proc = subprocess.run(
            [args.binary, "--model", str(model), *flags], input=data, capture_output=True, text=True
        )

        if error is None:
            proc.check_returncode()
        elif proc.returncode == 0 or error not in proc.stderr:
            raise AssertionError((proc.returncode, proc.stderr, error))

        return proc.stdout

    assert json.loads(run(args.model, "--inspect"))["text_tensors"] == 72
    run(args.model, "--moe-decode-tile", "8", "--inspect")
    run(args.model, "--moe-decode-tile", "12", error="decode tile must be 8 or 16")
    run(args.model, "--profile-moe", error="requires --metrics FILE and one diagnostic trial")
    run(args.model, "--moe-exact-tiles", "--inspect")
    run(args.model, "--profile-phases", error="requires --metrics FILE and excludes --profile-moe")
    run(
        args.model,
        "--profile-phases",
        "--profile-moe",
        "--metrics",
        "/dev/null",
        error="requires --metrics FILE and excludes --profile-moe",
    )
    run(args.model, data="")
    request = {"id": "a", "input_ids": [2], "max_new_tokens": 3}
    run(args.model, data=(json.dumps(request) + "\n") * 2, error="duplicate id")

    for patch, error in [
        ({"input_ids": []}, "empty prompt"),
        ({"input_ids": [256]}, "outside vocabulary"),
        ({"max_new_tokens": 200}, "context limit"),
        ({"temperature": -1}, "invalid temperature"),
    ]:
        run(args.model, data=json.dumps(request | patch), error=error)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        for path in args.model.iterdir():
            if path.is_file():
                (root / path.name).symlink_to(path.resolve())

        index_path = root / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index_path.unlink()
        bad = "model.language_model.norm.weight"
        filename = index["weight_map"][bad]
        index["weight_map"][bad] = "../foreign.safetensors"
        index_path.write_text(json.dumps(index))
        run(root, "--inspect", error="invalid checkpoint shard")
        index["weight_map"][bad] = filename
        index_path.write_text(json.dumps(index))
        shard = root / filename
        data = shard.read_bytes()
        size = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8 : 8 + size])
        header[bad]["data_offsets"][1] += 1
        new_header = json.dumps(header).encode()
        shard.unlink()
        shard.write_bytes(struct.pack("<Q", len(new_header)) + new_header + data[8 + size :])
        run(root, "--inspect", error="invalid byte range")
    print("Host checkpoint and JSONL checks passed")


if __name__ == "__main__":
    main()
