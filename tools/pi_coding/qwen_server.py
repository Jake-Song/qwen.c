"""Pi benchmark frontend for qwen.c's persistent worker. Use the vLLM 0.34 Qwen tool parser."""

import argparse
import asyncio
import json
import time
from types import MappingProxyType

import uvicorn
from fastapi.responses import StreamingResponse
from jinja2 import TemplateError
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

from serving.app import Completion, create_app, error_response, sse
from serving.worker import ServiceError


class PiTokenizer:
    """Share read-only metadata across per-request parsers for one fixed model."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        # The backend materializes a new Python dictionary on every get_vocab().
        self._vocab = MappingProxyType(tokenizer.get_vocab())
        self.all_special_tokens = tuple(tokenizer.all_special_tokens)
        self.all_special_ids = tuple(tokenizer.all_special_ids)

    def get_vocab(self):
        return self._vocab

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __len__(self):
        return len(self._tokenizer)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


def load_tokenizer(model):
    return PiTokenizer(AutoTokenizer.from_pretrained(model, local_files_only=True))


def prompt_ids(tokenizer, body):
    messages = []
    for original in body["messages"]:
        message = dict(original)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = dict(call["function"])
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
                calls.append({**call, "function": fn})
            message["tool_calls"] = calls
        messages.append(message)
    return tokenizer.apply_chat_template(
        messages,
        tools=body.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        enable_thinking=False,
    )


class ToolCompletion(Completion):
    async def prepare(self, job):
        body = self.chat
        if not body.get("stream") or body.get("temperature") != 0 or not body.get("max_tokens"):
            raise ServiceError(
                "expected a streaming greedy Pi request with max_tokens", "invalid_request", 400
            )
        try:
            parsed = ChatCompletionRequest.model_validate(body)
            ids = await asyncio.to_thread(prompt_ids, self.tokenizer, body)
        except (TypeError, ValueError, KeyError, TemplateError) as exc:
            raise ServiceError(str(exc), "invalid_request", 400) from exc
        if len(ids) + parsed.max_tokens > self.worker.max_context:
            raise ServiceError("request exceeds context window", "invalid_request", 400)
        await self.worker.submit(
            job,
            {
                "input_ids": ids,
                "max_new_tokens": parsed.max_tokens,
                "temperature": 0,
            },
        )
        return StreamingResponse(self.output(job, parsed, ids), media_type="text/event-stream")

    async def output(self, job, request, prompt):
        base = {
            "id": job.id,
            "model": request.model,
            "created": int(time.time()),
            "object": "chat.completion.chunk",
        }

        def chunk(delta, token_ids=None, reason=None, **extra):
            choice = {"index": 0, "delta": delta, "finish_reason": reason}
            if request.return_token_ids and token_ids is not None:
                choice["token_ids"] = token_ids
            return sse({**base, "choices": [choice], **extra})

        metadata = {"prompt_token_ids": prompt} if request.return_token_ids else {}
        yield chunk({"role": "assistant", "content": ""}, **metadata)
        parser = Qwen3EngineToolParser(self.tokenizer, tools=request.tools)
        parser.skip_reasoning_parsing = True
        decoder = DecodeStream(skip_special_tokens=True)
        generated, text = [], ""
        tool_call = False
        pending_ids, pending_text = [], ""
        try:
            async for event in self.events(job):
                is_token = event["type"] == "token"
                if is_token:
                    token = event["token"]
                    piece = decoder.step(self.tokenizer.backend_tokenizer, token) or ""
                    # The streaming parser accepts a delta of token IDs. Keep the same boundaries
                    # as the native worker, even when a UTF-8 character or tool header is pending.
                    generated.append(token)
                    current = text + piece
                    delta = parser.extract_tool_calls_streaming(
                        text,
                        current,
                        piece,
                        generated[:-1],
                        generated,
                        [token],
                        request,
                    )
                    text = current
                    if delta:
                        tool_call |= bool(delta.tool_calls)
                    data = delta.model_dump(exclude_none=True) if delta else {}
                    # Keep parser input token-by-token. Only coalesce queued plain text
                    # and its IDs, never combine tool calls or cross a tool boundary.
                    merge = self.coalesce and data.keys() <= {"content"}
                    if merge:
                        pending_ids.append(token)
                        pending_text += data.get("content", "")
                        if not job.events.empty():
                            continue
                if pending_ids:
                    if pending_text or request.return_token_ids:
                        yield chunk({"content": pending_text} if pending_text else {}, pending_ids)
                    pending_ids, pending_text = [], ""
                if is_token:
                    if not merge and (delta or request.return_token_ids):
                        yield chunk(data, [token])
                else:
                    last = parser.finish_streaming()
                    if last:
                        tool_call |= bool(last.tool_calls)
                        yield chunk(last.model_dump(exclude_none=True))
                    reason = self.reason(event)
                    yield chunk(
                        {}, reason="tool_calls" if tool_call and reason == "stop" else reason
                    )
                    if request.stream_options and request.stream_options.include_usage:
                        yield sse(
                            {
                                **base,
                                "choices": [],
                                "usage": self.usage(len(prompt), len(generated), job.cached_tokens),
                            }
                        )
        except ServiceError as exc:
            yield sse(exc.payload())
        yield "data: [DONE]\n\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True)
    cli.add_argument("--binary", required=True)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--max-pending", type=int, default=32)
    cli.add_argument("--dispatch-batch", type=int, default=1)
    cli.add_argument("--sse-coalesce", action="store_true")
    cli.add_argument("worker", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    worker_args = args.worker[1:] if args.worker[:1] == ["--"] else args.worker
    app = create_app(
        "qwen35",
        [args.binary, "--serve", "--model", args.model, *worker_args],
        lambda: load_tokenizer(args.model),
        max_pending=args.max_pending,
        stream_buffer=256,
        dispatch_batch=args.dispatch_batch,
        sse_coalesce=args.sse_coalesce,
    )

    @app.post("/pi/v1/chat/completions")
    async def complete(body: dict):
        if body.get("model") != "qwen35":
            return error_response(ServiceError("unknown model", "model_not_found", 404))
        return ToolCompletion(
            body, app.state.worker, app.state.tokenizer, coalesce=app.state.sse_coalesce
        )

    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
