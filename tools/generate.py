"""Generate text from JSONL prompts using the checkpoint's own chat template."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, help="JSONL file, defaults to stdin")
    parser.add_argument("--binary", default="./qwen35")
    args, native_args = parser.parse_known_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with tempfile.TemporaryDirectory() as tmp:
        batch = Path(tmp) / "requests.jsonl"
        source = args.input.open() if args.input else sys.stdin
        try:
            with batch.open("w") as output:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    messages = [{"role": "user", "content": row.pop("prompt")}]
                    row["input_ids"] = tokenizer.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True, return_dict=False
                    )
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            if args.input:
                source.close()
        cmd = [args.binary, "--model", args.model, "--input", str(batch), *native_args]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                row = json.loads(line)
                row["text"] = tokenizer.decode(row["output_ids"], skip_special_tokens=True)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            if proc.wait():
                raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
