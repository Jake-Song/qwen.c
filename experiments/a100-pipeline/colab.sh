#!/usr/bin/env bash
# From the repository root: bash experiments/a100-pipeline/colab.sh LOCAL_TOKENIZER_DIR
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
dir=experiments/a100-pipeline
mkdir -p build
out=$(mktemp -d "$PWD/build/colab-pipeline-XXXXXX")
echo "Local files: $out"
git diff --quiet HEAD -- Makefile src third_party || { echo "Uncommitted engine changes"; exit 1; }
git rev-parse HEAD > "$out/commit.txt"
mkdir -p "$out/trace"
tar xzf benchmarks/pi-coding-inputs.tar.gz -C "$out/trace"
HF_HUB_OFFLINE=1 "${PYTHON:-python3}" - "${1:?local Qwen tokenizer directory}" "$out" <<'PY'
import gzip, json, sys
from pathlib import Path
from tools.prefix_sim import load_trace, EXPECTED_TRACE
out = Path(sys.argv[2])
prompts, digest = load_trace(sys.argv[1], out/"trace")
assert digest == EXPECTED_TRACE
with gzip.open(out/"ids.json.gz", "wt") as f:
    json.dump(prompts, f)
print("Verified trace", digest, len(prompts))
PY
tar czf "$out/qpipe.tar.gz" Makefile tools/prefix_sim.py src/*.hpp src/*.cpp src/*.cu src/*.cuh src/flash_shim \
    third_party/json.hpp third_party/flash-attention third_party/cutlass/include \
    third_party/cutlass/LICENSE.txt third_party/LICENSE-jsonhpp \
    -C "$PWD/$dir" bench.py summarize.py -C "$out" ids.json.gz commit.txt
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then exit 0; fi
session="qpipe-$(date +%s)"
export COLAB_CLI_ASSIGN_RETRIES=0
cleanup() {
    colab stop -s "$session" || echo "Check session $session"
    colab sessions
}
colab new -s "$session" --gpu A100 --high-mem || { colab sessions; exit 1; }
trap cleanup EXIT
colab upload -s "$session" "$out/qpipe.tar.gz" qpipe.tar.gz
status=0
colab exec -s "$session" -f "$dir/remote.py" --timeout 1800 || status=$?
colab download -s "$session" qpipe-results.tar.gz "$out/results.tar.gz"
tar xzf "$out/results.tar.gz" -C "$out"
if [[ "$status" != 0 ]]; then exit "$status"; fi
python3 "$dir/summarize.py" "$out/results"
