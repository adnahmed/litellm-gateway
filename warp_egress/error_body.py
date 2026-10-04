"""Make error bodies readable before LiteLLM's streaming exception handlers.

HTTPX 0.28.x response hooks run before the body has been read. Only HTTP error
responses are materialized here: successful streams must remain streaming.
Status and Retry-After survive a missing, oversized or broken error body.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx

MAX_ERROR_BODY = 65536
ERROR_BODY_TIMEOUT = 5.0


def _needs_read(response: httpx.Response) -> bool:
    if response.status_code < 400:
        return False
    try:
        response.content
        return False
    except httpx.ResponseNotRead:
        return True


def _install_body(response: httpx.Response, body: bytes, failure: str | None) -> None:
    if failure:
        # Do not pass incomplete JSON or a proxy HTML page off as a provider body.
        # This is a local diagnostic message; the original HTTP status is retained.
        body = json.dumps({"error": {"message":
            f"Upstream HTTP {response.status_code}; error body unavailable ({failure})."}}).encode()
        response.headers["content-type"] = "application/json"
    # HTTPX's read()/aread() themselves cache decoded bytes in _content. Hooks
    # cannot replace the response object; bounded reads need the same cache slot.
    # Kept isolated and tested against 0.28.1. Do not double-decode gzip content.
    response._content = body
    response.__dict__.pop("_text", None)
    response.headers.pop("content-encoding", None)
    response.headers["content-length"] = str(len(body))
    response.extensions["applypilot_egress_error_body"] = {
        "buffered": True, "bytes": len(body), "read_error": failure,
    }


async def prepare_async_error_body(response: httpx.Response) -> None:
    if not _needs_read(response):
        return
    body = bytearray()
    failure = None
    try:
        async with asyncio.timeout(ERROR_BODY_TIMEOUT):
            async for chunk in response.aiter_bytes(chunk_size=4096):
                if len(body) + len(chunk) > MAX_ERROR_BODY:
                    failure = "body_too_large"
                    break
                body.extend(chunk)
    except Exception as exc:
        # No URLs, keys or body snippets in diagnostic fields.
        failure = type(exc).__name__
    finally:
        try:
            async with asyncio.timeout(1):
                await response.aclose()
        except Exception:
            pass
    _install_body(response, bytes(body), failure)


def prepare_sync_error_body(response: httpx.Response) -> None:
    if not _needs_read(response):
        return
    body = bytearray()
    failure = None
    deadline = time.monotonic() + ERROR_BODY_TIMEOUT
    try:
        # Sync blocking reads remain subject to the client's per-read timeout.
        # The deadline is checked between chunks; it is not a thread watchdog.
        for chunk in response.iter_bytes(chunk_size=4096):
            if time.monotonic() > deadline:
                failure = "read_deadline"
                break
            if len(body) + len(chunk) > MAX_ERROR_BODY:
                failure = "body_too_large"
                break
            body.extend(chunk)
    except Exception as exc:
        failure = type(exc).__name__
    finally:
        try:
            response.close()
        except Exception:
            pass
    _install_body(response, bytes(body), failure)
