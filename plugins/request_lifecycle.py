"""Bound a gateway HTTP request and its stream, without patching LiteLLM.

The ASGI envelope covers routing, backoff and stream consumption together.
The iterator adapter is used by the official CustomLogger streaming hook.
No response chunks, tool calls, provider identities or accounting keys change.
"""
from __future__ import annotations

from contextvars import ContextVar
import inspect
import json
import logging
import math
import os

import anyio

log = logging.getLogger("gateway.request_lifecycle")
_request_deadline = ContextVar("gateway_request_deadline", default=None)
_LLM_PATHS = frozenset({
    "/chat/completions", "/v1/chat/completions", "/completions", "/v1/completions",
    "/responses", "/v1/responses", "/messages", "/v1/messages",
})


def seconds(name, default):
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or not 0 < value <= 3600:
        raise ValueError(name + " must be finite and between 0 (exclusive) and 3600")
    return value


def remaining_seconds():
    deadline = _request_deadline.get()
    return None if deadline is None else max(0.0, deadline - anyio.current_time())


async def close_stream(response):
    close = getattr(response, "aclose", None) or getattr(response, "close", None)
    if close is None:
        return
    # Shield cleanup from a disconnected client, but never let cleanup itself
    # leave the HTTP request or a concurrency slot waiting indefinitely.
    with anyio.move_on_after(2, shield=True):
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            log.warning("stream_cleanup_failed type=%s", type(exc).__name__)


async def guarded_stream(response):
    """Keep chunks unchanged; bound each upstream wait in the SAME async task.

    asyncio.wait_for would create another task. Staying in-task preserves the
    gateway's credential-affine transport and revision ContextVars.
    """
    idle = seconds("GATEWAY_STREAM_IDLE_SECONDS", 60)
    iterator = response.__aiter__()
    try:
        while True:
            try:
                # The ASGI envelope supplies the end-to-end deadline. This is
                # a separate idle timer and does not reset that deadline.
                with anyio.fail_after(idle):
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            except TimeoutError as cause:
                import litellm
                error = litellm.Timeout(
                    message="Gateway upstream idle timeout [gateway_stream_idle_timeout]",
                    model="gateway-stream", llm_provider="gateway_lifecycle",
                )
                error._applypilot_error_code = "gateway_stream_idle_timeout"
                raise error from cause
            # Never hold a CancelScope open across a yield.
            yield chunk
    finally:
        await close_stream(iterator)
        if iterator is not response:
            await close_stream(response)


class RequestLifecycleMiddleware:
    """Single receive owner, disconnect cancellation, and an absolute deadline."""

    def __init__(self, app):
        self.app = app
        # Validate operator values at startup, rather than on a live request.
        self.deadline_seconds = seconds("GATEWAY_REQUEST_DEADLINE_SECONDS", 180)
        seconds("GATEWAY_STREAM_IDLE_SECONDS", 60)

    async def __call__(self, scope, receive, send):
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or scope.get("path", "").rstrip("/") not in _LLM_PATHS):
            return await self.app(scope, receive, send)

        from plugins.request_tokens import begin_request_cache, end_request_cache
        from warp_egress.context import current_egress, request_egress
        cache_token = begin_request_cache()
        token = _request_deadline.set(anyio.current_time() + self.deadline_seconds)
        lease_token = request_egress.set({})
        egress_token = current_egress.set(None)
        started = False
        finished = False
        disconnected = False
        is_sse = False

        async def tracked_send(message):
            nonlocal started, finished, is_sse
            await send(message)
            if message["type"] == "http.response.start":
                started = True
                headers = {key.lower(): value for key, value in message.get("headers", [])}
                is_sse = b"text/event-stream" in headers.get(b"content-type", b"")
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True

        try:
            # One queued ASGI frame bounds memory and avoids competing reads
            # between a disconnect watcher and the request-body parser.
            sender, receiver = anyio.create_memory_object_stream(1)
            async with sender, receiver:
                with anyio.move_on_after(self.deadline_seconds) as budget:
                    async with anyio.create_task_group() as group:
                        async def pump():
                            nonlocal disconnected
                            while True:
                                message = await receive()
                                if message["type"] == "http.disconnect":
                                    disconnected = True
                                    budget.cancel()
                                    return
                                await sender.send(message)

                        group.start_soon(pump)
                        try:
                            await self.app(scope, receiver.receive, tracked_send)
                        finally:
                            group.cancel_scope.cancel()
                if budget.cancel_called and not disconnected and not finished:
                    log.warning("gateway_request_deadline_exceeded path=%s seconds=%s",
                                scope.get("path"), self.deadline_seconds)
                    await self._send_timeout(scope, send, started=started, is_sse=is_sse)
        finally:
            bindings = request_egress.get()
            if bindings is not None:
                bindings.clear()
            request_egress.reset(lease_token)
            current_egress.reset(egress_token)
            _request_deadline.reset(token)
            end_request_cache(cache_token)

    @staticmethod
    async def _send_timeout(scope, send, *, started, is_sse):
        message = ("Gateway request deadline exceeded. The gateway cancelled this request; "
                   "reduce the context or inspect provider availability before retrying.")
        code = "gateway_request_deadline_exceeded"
        path = scope.get("path", "").rstrip("/")
        payload = {"error": {"message": message, "type": "timeout_error", "code": code, "param": None}}
        event = b""
        if path.endswith("/messages"):
            payload = {"type": "error", "error": {"type": "timeout_error", "message": message}}
            event = b"event: error\n"
        elif path.endswith("/responses") and started:
            payload = {"type": "error", "code": code, "message": message, "param": None}
            event = b"event: error\n"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        # This happens after cancelling/closing the upstream. It is an ERROR,
        # never a fabricated assistant finish_reason or a successful completion.
        with anyio.move_on_after(2, shield=True):
            if not started:
                await send({"type": "http.response.start", "status": 504, "headers": [
                    (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                    (b"x-should-retry", b"false"), (b"x-gateway-error", code.encode()),
                ]})
                await send({"type": "http.response.body", "body": body, "more_body": False})
            elif is_sse:
                await send({"type": "http.response.body", "body": event + b"data: " + body + b"\n\n",
                            "more_body": False})
            else:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
