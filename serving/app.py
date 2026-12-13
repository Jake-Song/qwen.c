"""OpenAI-style text chat completions using one persistent qwen35 worker."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Literal

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from jinja2 import TemplateError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from tokenizers.decoders import DecodeStream

from .metrics import Metrics
from .worker import ServiceError, Worker


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: str


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    include_usage: bool = False


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=0)
    max_completion_tokens: int | None = Field(default=None, ge=0)
    temperature: float = Field(default=0, ge=0, allow_inf_nan=False)
    seed: int | None = Field(default=None, ge=0, lt=2**64)
    stream: bool = False
    stream_options: StreamOptions | None = None


def error_response(error):
    return JSONResponse(error.payload(), status_code=error.status)


def sse(data):
    return "data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n\n"


class Completion(Response):
    """Watch disconnects throughout tokenization, admission, prefill and response writes."""

    def __init__(self, body, worker, tokenizer, *, coalesce=False):
        super().__init__()
        self.chat = body
        self.coalesce = coalesce
        self.worker = worker
        self.tokenizer = tokenizer

    async def __call__(self, scope, receive, send):
        job = None
        try:
            async with anyio.create_task_group() as group:

                async def watch_disconnect():
                    while True:
                        if (await receive())["type"] == "http.disconnect":
                            group.cancel_scope.cancel()
                            return

                group.start_soon(watch_disconnect)
                try:
                    job = self.worker.reserve()
                    response = await self.prepare(job)
                except ServiceError as error:
                    response = error_response(error)
                try:
                    if isinstance(response, StreamingResponse):
                        # Our receiver already watches for disconnects, including during prefill.
                        await response.stream_response(send)
                    else:
                        await response(scope, receive, send)
                except OSError:
                    # An ASGI server can report a disconnected peer directly on write.
                    pass
                finally:
                    group.cancel_scope.cancel()
        finally:
            if job is not None:
                self.worker.release(job)

    async def prepare(self, job):
        body = self.chat
        try:
            ids = await asyncio.to_thread(
                self.tokenizer.apply_chat_template,
                [message.model_dump() for message in body.messages],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        except (ValueError, TemplateError) as exc:
            raise ServiceError(str(exc), "invalid_request", 400) from exc
        return await self.prepare_ids(job, ids)

    async def prepare_ids(self, job, ids):
        body = self.chat
        available = self.worker.max_context - len(ids)
        limit = (
            body.max_completion_tokens
            if body.max_completion_tokens is not None
            else body.max_tokens
        )
        if limit is None:
            limit = min(256, available)
        if not ids or available < 0 or limit > available:
            raise ServiceError(
                "prompt and output exceed the worker context limit", "invalid_request", 400
            )
        parameters = {"input_ids": ids, "max_new_tokens": limit, "temperature": body.temperature}
        if body.seed is not None:
            parameters["seed"] = body.seed
        await self.worker.submit(job, parameters)
        base = {"id": job.id, "created": int(time.time()), "model": body.model}
        if body.stream:
            return StreamingResponse(
                self.stream(job, base, len(ids)),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        output_ids = []
        async for event in self.events(job):
            if event["type"] == "token":
                output_ids.append(event["token"])
            else:
                message = {"role": "assistant", "content": self.decode(output_ids)}
                return JSONResponse(
                    {
                        **base,
                        "object": "chat.completion",
                        "choices": [
                            {"index": 0, "message": message, "finish_reason": self.reason(event)}
                        ],
                        "usage": self.usage(len(ids), len(output_ids), job.cached_tokens),
                    }
                )

    def decode(self, ids):
        return self.tokenizer.backend_tokenizer.decode(ids, skip_special_tokens=True)

    @staticmethod
    async def events(job):
        while True:
            event = await job.events.get()
            if isinstance(event, ServiceError):
                raise event
            yield event
            if event["type"] == "finish":
                return

    @staticmethod
    def reason(event):
        reason = event["reason"]
        if reason == "cancelled":
            raise ServiceError("generation cancelled", "cancelled")
        return {"eos": "stop", "length": "length"}[reason]

    @staticmethod
    def usage(prompt, output, cached=0):
        return {
            "prompt_tokens": prompt,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": output,
            "total_tokens": prompt + output,
        }

    async def stream(self, job, base, prompt_length):
        decoder = DecodeStream(skip_special_tokens=True)
        include_usage = self.chat.stream_options and self.chat.stream_options.include_usage
        header = {**base, "object": "chat.completion.chunk"}
        if include_usage:
            header["usage"] = None

        def chunk(delta, finish=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            return sse({**header, "choices": [choice]})

        output_ids = []
        emitted_chars = 0
        pending = ""
        yield chunk({"role": "assistant", "content": ""})
        try:
            async for event in self.events(job):
                if event["type"] == "token":
                    output_ids.append(event["token"])
                    piece = decoder.step(self.tokenizer.backend_tokenizer, event["token"])
                    if self.coalesce:
                        # Only merge already queued pieces. The final decode below also
                        # flushes pending text if the next event is a finish.
                        pending += piece or ""
                        if not job.events.empty():
                            continue
                        piece, pending = pending, ""
                    if piece:
                        emitted_chars += len(piece)
                        yield chunk({"content": piece})
                else:
                    reason = self.reason(event)
                    # The last token can end partway through a UTF-8 character.
                    tail = self.decode(output_ids)[emitted_chars:]
                    if tail:
                        yield chunk({"content": tail})
                    yield chunk({}, reason)
                    if include_usage:
                        yield sse(
                            {
                                **header,
                                "choices": [],
                                "usage": self.usage(
                                    prompt_length, len(output_ids), job.cached_tokens
                                ),
                            }
                        )
        except ServiceError as error:
            yield sse(error.payload())
        yield "data: [DONE]\n\n"


async def watch_loop_lag(histogram, interval=0.05):
    """Token dispatch, detokenization and SSE writes share this loop; lag shows saturation."""
    loop = asyncio.get_running_loop()
    while True:
        expected = loop.time() + interval
        await asyncio.sleep(interval)
        histogram.observe(max(0.0, loop.time() - expected))


def create_app(
    model_name,
    worker_command,
    tokenizer_factory,
    *,
    max_pending=256,
    stream_buffer=64,
    dispatch_batch=1,
    sse_coalesce=False,
):
    metrics = Metrics()
    worker = Worker(
        worker_command, max_pending, stream_buffer, metrics, dispatch_batch=dispatch_batch
    )

    @asynccontextmanager
    async def lifespan(app):
        app.state.tokenizer = tokenizer_factory()
        if getattr(app.state.tokenizer, "backend_tokenizer", None) is None:
            raise RuntimeError("a fast tokenizer is required for incremental text decoding")
        lag = asyncio.create_task(watch_loop_lag(metrics.loop_lag))
        try:
            await worker.start()
            yield
        finally:
            lag.cancel()
            await worker.close()

    app = FastAPI(lifespan=lifespan)
    app.state.worker = worker
    app.state.sse_coalesce = sse_coalesce

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        issue = exc.errors()[0]
        field = ".".join(str(part) for part in issue["loc"][1:])
        return error_response(ServiceError(f"{field}: {issue['msg']}", "invalid_request", 400))

    @app.get("/health")
    @app.get("/ready")
    async def ready():
        return JSONResponse({"ready": worker.ready}, status_code=200 if worker.ready else 503)

    @app.get("/metrics")
    async def prometheus():
        metrics.ready.set(worker.ready)
        if worker.ready:
            try:
                stats = await worker.stats()
            except ServiceError as error:
                return error_response(error)
            metrics.worker.stats = stats
        else:
            stats = dict.fromkeys(metrics.gauges, 0)
            # Keep the last counters of a failed worker; a restart would reset them.
        for key, gauge in metrics.gauges.items():
            gauge.set(stats[key])
        return Response(
            generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
        )

    created = int(time.time())

    @app.get("/v1/models")
    async def models():
        model = {"id": model_name, "object": "model", "created": created, "owned_by": "qwen.c"}
        return {"object": "list", "data": [model]}

    @app.post("/v1/chat/completions")
    async def complete(body: ChatRequest):
        if body.model != model_name:
            return error_response(
                ServiceError(f"unknown model: {body.model}", "model_not_found", 404)
            )
        if body.max_tokens is not None and body.max_completion_tokens is not None:
            return error_response(
                ServiceError("specify one output token limit", "invalid_request", 400)
            )
        if body.stream_options is not None and not body.stream:
            return error_response(
                ServiceError("stream_options requires stream=true", "invalid_request", 400)
            )
        return Completion(body, worker, app.state.tokenizer, coalesce=app.state.sse_coalesce)

    return app
