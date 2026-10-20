"""Gateway ASGI and iterator regression cases; no network/provider calls.

Uses asyncio.run so pytest-asyncio is not required. This file was added but not
executed in the authoring environment.
"""
import asyncio
from contextvars import ContextVar
import json
import sys
from types import SimpleNamespace

import pytest

from plugins.request_lifecycle import RequestLifecycleMiddleware, guarded_stream


def scope(path="/v1/chat/completions", method="POST"):
    return {"type": "http", "method": method, "path": path, "headers": []}


async def harness(app, request_scope=None, disconnect=False):
    incoming = asyncio.Queue()
    await incoming.put({"type": "http.request", "body": b"{}", "more_body": False})
    sent = []
    async def send(message):
        sent.append(message)
    if disconnect:
        await incoming.put({"type": "http.disconnect"})
    await RequestLifecycleMiddleware(app)(request_scope or scope(), incoming.get, send)
    return sent


def test_timeout_before_headers_is_one_terminal_504(monkeypatch):
    monkeypatch.setenv("GATEWAY_REQUEST_DEADLINE_SECONDS", "0.03")
    closed = []
    async def app(scope, receive, send):
        await receive()
        try:
            await asyncio.Event().wait()
        finally:
            closed.append(True)
    sent = asyncio.run(harness(app))
    assert closed == [True]
    assert [item["status"] for item in sent if item["type"] == "http.response.start"] == [504]
    payload = json.loads(sent[-1]["body"])
    assert payload["error"]["code"] == "gateway_request_deadline_exceeded"
    assert sent[-1]["more_body"] is False


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
def test_timeout_after_headers_terminates_sse_without_fake_success(monkeypatch, path):
    monkeypatch.setenv("GATEWAY_REQUEST_DEADLINE_SECONDS", "0.03")
    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        await send({"type": "http.response.body", "body": b"data: {}\n\n", "more_body": True})
        await asyncio.Event().wait()
    sent = asyncio.run(harness(app, scope(path)))
    assert sum(item["type"] == "http.response.start" for item in sent) == 1
    assert b"error" in sent[-1]["body"]
    assert b"finish_reason" not in sent[-1]["body"]
    assert b"[DONE]" not in sent[-1]["body"]
    assert sent[-1]["more_body"] is False


def test_disconnect_cancels_before_headers_without_writing_error(monkeypatch):
    monkeypatch.setenv("GATEWAY_REQUEST_DEADLINE_SECONDS", "1")
    cancelled = []
    async def app(scope, receive, send):
        try:
            await receive()
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)
    sent = asyncio.run(harness(app, disconnect=True))
    assert cancelled == [True]
    assert sent == []


def test_health_response_is_unmodified(monkeypatch):
    monkeypatch.setenv("GATEWAY_REQUEST_DEADLINE_SECONDS", "0.001")
    async def app(scope, receive, send):
        await asyncio.sleep(0.01)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ready"})
    sent = asyncio.run(harness(app, scope("/health/readiness", "GET")))
    assert sent[-1]["body"] == b"ready"


def test_normal_stream_keeps_chunk_identity_context_and_closes(monkeypatch):
    monkeypatch.setenv("GATEWAY_STREAM_IDLE_SECONDS", "1")
    marker = ContextVar("transport_identity", default=None)
    chunks = [{"choices": [{"delta": {"tool_calls": [{"id": "exact-id"}]}}]}, {"usage": {"total_tokens": 12}}]
    closed = []
    async def source():
        try:
            for chunk in chunks:
                assert marker.get() == "credential:one"
                yield chunk
        finally:
            closed.append(marker.get())
    async def run():
        token = marker.set("credential:one")
        try:
            return [chunk async for chunk in guarded_stream(source())]
        finally:
            marker.reset(token)
    result = asyncio.run(run())
    assert all(first is second for first, second in zip(chunks, result))
    assert closed == ["credential:one"]


def test_idle_stream_raises_error_and_closes(monkeypatch):
    monkeypatch.setenv("GATEWAY_STREAM_IDLE_SECONDS", "0.02")
    class FakeTimeout(Exception):
        def __init__(self, **kwargs):
            super().__init__(kwargs["message"])
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(Timeout=FakeTimeout))
    closed = []
    async def source():
        try:
            yield {"choices": []}
            await asyncio.Event().wait()
        finally:
            closed.append(True)
    async def run():
        with pytest.raises(FakeTimeout) as raised:
            async for _ in guarded_stream(source()):
                pass
        assert raised.value._applypilot_error_code == "gateway_stream_idle_timeout"
    asyncio.run(run())
    assert closed == [True]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "3601"])
def test_invalid_operator_deadline_rejected_at_startup(monkeypatch, value):
    monkeypatch.setenv("GATEWAY_REQUEST_DEADLINE_SECONDS", value)
    with pytest.raises(ValueError):
        RequestLifecycleMiddleware(None)
