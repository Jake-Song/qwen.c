import argparse
import sys

import uvicorn
from transformers import AutoTokenizer

from .app import create_app


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Serve one local qwen35 checkpoint. Pass native worker options after --."
    )
    parser.add_argument("--model", required=True, help="local checkpoint and tokenizer directory")
    parser.add_argument("--served-model-name", default="qwen35")
    parser.add_argument("--binary", default="./qwen35")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--max-pending", type=positive, default=256, help="maximum in-flight HTTP generations"
    )
    parser.add_argument(
        "--stream-buffer",
        type=positive,
        default=64,
        help="maximum unread output tokens per request",
    )
    parser.add_argument(
        "--dispatch-batch",
        type=positive,
        default=1,
        help="yield to other tasks after at most this many worker events",
    )
    parser.add_argument(
        "--sse-coalesce",
        action="store_true",
        help="merge text already queued for the same request into one SSE event",
    )
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    if args.dispatch_batch > args.stream_buffer:
        parser.error("--dispatch-batch must not exceed --stream-buffer")
    worker_command = [args.binary, *argv[split + 1 :], "--model", args.model, "--serve"]

    def tokenizer():
        return AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    app = create_app(
        args.served_model_name,
        worker_command,
        tokenizer,
        max_pending=args.max_pending,
        stream_buffer=args.stream_buffer,
        dispatch_batch=args.dispatch_batch,
        sse_coalesce=args.sse_coalesce,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
