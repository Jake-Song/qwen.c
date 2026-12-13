"""Asynchronous client for the qwen35 --serve JSONL protocol."""

import asyncio
import json
import logging
import time
import uuid

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    def __init__(self, message, code="worker_unavailable", status=503):
        super().__init__(message)
        self.code = code
        self.status = status

    def payload(self):
        kind = "invalid_request_error" if self.status < 500 else "server_error"
        return {"error": {"message": str(self), "type": kind, "code": self.code}}


class Generation:
    def __init__(self, buffer):
        self.id = "chatcmpl-" + uuid.uuid4().hex
        self.accepted = asyncio.get_running_loop().create_future()
        # Leave one extra space for finish/error even when all token slots are occupied.
        self.events = asyncio.Queue(maxsize=buffer + 1)
        self.started = time.monotonic()
        self.last_token = None
        self.cached_tokens = 0
        self.submitted = False
        self.finished = False

    def fail(self, error):
        if self.finished:
            return
        self.finished = True
        if not self.accepted.done():
            self.accepted.set_result(error)
        while not self.events.empty():
            self.events.get_nowait()
        self.events.put_nowait(error)


class Worker:
    def __init__(self, command, max_pending, stream_buffer, metrics, *, dispatch_batch=1):
        if not 1 <= dispatch_batch <= stream_buffer:
            raise ValueError("dispatch batch must be between one and the stream buffer size")
        self.dispatch_batch = dispatch_batch
        if max_pending < 1 or stream_buffer < 1:
            raise ValueError("request and stream limits must be positive")
        self.command = command
        self.max_pending = max_pending
        self.stream_buffer = stream_buffer
        self.metrics = metrics
        self.requests = {}
        self.stats_id = None
        self.stats_reply = None
        self.process = None
        self.reader = None
        self.ready = False
        self.max_context = 0

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        line = await self.process.stdout.readline()
        if not line:
            raise RuntimeError("qwen35 exited before reporting readiness (see worker stderr)")
        event = json.loads(line)
        if event.get("type") != "ready":
            raise RuntimeError(f"unexpected worker startup event: {event!r}")
        self.max_context = event["max_context"]
        self.ready = True
        self.reader = asyncio.create_task(self._read())

    async def close(self):
        self.ready = False
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            await asyncio.wait_for(self.process.wait(), timeout=5)
        except TimeoutError:
            if self.process.returncode is None:
                self.process.kill()
            await self.process.wait()
        if self.reader is not None:
            await self.reader

    def _send(self, command):
        if not self.ready:
            raise ServiceError("model worker is unavailable")
        try:
            self.process.stdin.write(json.dumps(command, separators=(",", ":")).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ServiceError("model worker disconnected") from exc

    def reserve(self):
        if not self.ready:
            raise ServiceError("model worker is unavailable")
        if len(self.requests) >= self.max_pending:
            self.metrics.rejections.labels("overloaded").inc()
            raise ServiceError("server request limit reached", "overloaded", 429)
        request = Generation(self.stream_buffer)
        self.requests[request.id] = request
        return request

    async def submit(self, request, parameters):
        try:
            await self.process.stdin.drain()
            self._send({"op": "submit", "id": request.id, **parameters, "report_queue_time": True})
            request.submitted = True
            await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ServiceError("model worker disconnected") from exc
        error = await request.accepted
        if error is not None:
            raise error

    def _cancel(self, request):
        if self.ready and request.submitted:
            try:
                self._send({"op": "cancel", "id": request.id})
            except ServiceError:
                pass

    def release(self, request):
        self.requests.pop(request.id, None)
        if not request.finished:
            self._cancel(request)

    async def stats(self):
        # Concurrent scrapers can share one snapshot from the next scheduler boundary.
        if self.stats_reply is None or self.stats_reply.done():
            self.stats_id = "stats-" + uuid.uuid4().hex
            self._send({"op": "stats", "id": self.stats_id})
            self.stats_reply = asyncio.get_running_loop().create_future()
        reply = self.stats_reply
        try:
            result = await asyncio.wait_for(asyncio.shield(reply), 5)
        except TimeoutError:
            if not reply.done():
                reply.set_result(ServiceError("timed out waiting for worker statistics"))
            result = reply.result()
        if isinstance(result, ServiceError):
            raise result
        return result

    def _dispatch(self, event):
        kind, key = event["type"], event["id"]
        if kind == "stats":
            if key == self.stats_id and not self.stats_reply.done():
                self.stats_reply.set_result(event)
            return
        if kind == "admitted":
            self.metrics.queue_time.observe(event["queue_seconds"])
            if key in self.requests:
                self.requests[key].cached_tokens = event.get("cached_tokens", 0)
            return

        request = self.requests.get(key)
        if request is None or request.finished:
            return  # A cancelled HTTP request may already have released its receiver.
        if kind == "accepted":
            if not request.accepted.done():
                request.accepted.set_result(None)
        elif kind == "error":
            code = event.get("code", "worker_error")
            status = {"invalid_request": 400, "queue_full": 429, "overloaded": 429}.get(code, 500)
            if status == 429:
                self.metrics.rejections.labels(code).inc()
            request.fail(ServiceError(event["message"], code, status))
        elif kind == "token":
            now = time.monotonic()
            self.metrics.output_tokens.inc()
            if request.last_token is None:
                self.metrics.ttft.observe(now - request.started)
            else:
                self.metrics.itl.observe(now - request.last_token)
            request.last_token = now
            if request.events.qsize() >= self.stream_buffer:
                self._cancel(request)
                request.fail(ServiceError("client output buffer full", "slow_client", 503))
            else:
                request.events.put_nowait(event)
        elif kind == "finish":
            request.finished = True
            request.events.put_nowait(event)
        else:
            raise ValueError(f"unexpected worker event: {kind}")

    async def _read(self):
        try:
            dispatched = 0
            while line := await self.process.stdout.readline():
                self._dispatch(json.loads(line))
                # readline may repeatedly complete inline on a burst from a fast worker.
                dispatched += 1
                if dispatched >= self.dispatch_batch:
                    dispatched = 0
                    await asyncio.sleep(0)
        except Exception:
            logger.exception("model worker protocol failed")
            if self.process.returncode is None:
                self.process.terminate()
        finally:
            self.ready = False
            error = ServiceError("model worker disconnected")
            for request in self.requests.values():
                request.fail(error)
            if self.stats_reply is not None and not self.stats_reply.done():
                self.stats_reply.set_result(error)
