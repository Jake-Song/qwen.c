#!/usr/bin/env bash
# Start one of the Pi benchmark endpoints. Run from a shell with CUDA and vLLM 0.34.0.
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(qwen|vllm)$ || ! $2 =~ ^(0|3)$ ]]; then
    echo "usage: bash serve.sh {qwen|vllm} {0|3} MODEL_DIRECTORY" >&2
    exit 2
fi
engine=$1
drafts=$2
model=$(realpath "$3")
directory=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$directory/../.." && pwd)
python=${PYTHON:-python3}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
if [[ $engine == qwen ]]; then
    exec "$python" "$directory/qwen_server.py" --model "$model" --binary "$repo/qwen35" \
        --max-pending 32 -- --flash-attention --mtp-k "$drafts" --max-seqs 8 --max-context 32768 \
        --max-batch-tokens 2048 --memory-fraction 0.96 --cuda-graphs 32 --max-waiting 32
fi
# The existing A100 reference registers vLLM's stock compile-capable Qwen3.5 implementation.
helpers=$(mktemp -d)
trap 'rm -rf -- "$helpers"' EXIT
tar -xzf "$repo/benchmarks/a100-http-vllm-qwen-116-user-tps-raw.tar.gz" -C "$helpers" \
    --strip-components=2 ./http/serve_vllm.py ./http/qwen35_compile_worker.py
export PYTHONPATH="$helpers:$PYTHONPATH"
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0
export TORCHINDUCTOR_COMPILE_THREADS=6 MAX_JOBS=8
spec=()
if [[ $drafts == 3 ]]; then spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}'); fi
"$python" "$helpers/serve_vllm.py" "$model" --host 127.0.0.1 --port 8000 --served-model-name qwen35 \
    --dtype bfloat16 --language-model-only --max-model-len 32768 --max-num-seqs 8 \
    --max-num-batched-tokens 2048 --gpu-memory-utilization 0.96 --enable-prefix-caching \
    --enable-chunked-prefill --mamba-cache-mode align --mamba-ssm-cache-dtype float32 \
    --mamba-cache-dtype bfloat16 --generation-config vllm --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder --default-chat-template-kwargs '{"enable_thinking":false}' \
    --max-num-queued-reqs 32 --enable-prompt-tokens-details \
    --worker-extension-cls qwen35_compile_worker.Qwen35CompileWorker "${spec[@]}"
