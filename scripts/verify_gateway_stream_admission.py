"""Read-only live streaming checks using the gateway's existing container credentials."""

from __future__ import annotations

import argparse
import collections
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from uuid import uuid4


def check(model):
    observation = uuid4().hex
    key = os.environ.get("LITELLM_MASTER_KEY")
    if not key:
        raise RuntimeError("The gateway container must supply its existing master key")
    body = {
        "model": model,
        "max_tokens": 2048,
        "stream": True,
        "messages": [
            {"role": "user", "content": "Call gateway_check with ready=true. Do not perform any external action."}
        ],
        "tools": [
            {
                "name": "gateway_check",
                "description": "Return this observation's readiness result; no external actions.",
                "input_schema": {
                    "type": "object",
                    "properties": {"ready": {"type": "boolean"}},
                    "required": ["ready"],
                    "additionalProperties": False,
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "gateway_check"},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:4000/v1/messages?beta=true",
        data=json.dumps(body).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "X-ApplyPilot-Application-ID": observation,
        },
    )
    print(json.dumps({"started": observation, "model": model, "at": time.time()}), flush=True)
    started = time.monotonic()
    counts = collections.Counter()
    blocks = {}
    errors = []
    stop_reason = None
    status = None
    revision = None
    headers_seconds = None
    first_event_seconds = None
    try:
        with urllib.request.urlopen(request, timeout=210) as response:
            status = response.status
            revision = response.headers.get("x-applypilot-gateway-revision")
            headers_seconds = round(time.monotonic() - started, 3)
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                if first_event_seconds is None:
                    first_event_seconds = round(time.monotonic() - started, 3)
                kind = event.get("type", "unknown")
                counts[kind] += 1
                index = event.get("index")
                if kind == "content_block_start":
                    block = event.get("content_block") or {}
                    blocks[index] = {
                        "type": block.get("type"),
                        "name": block.get("name"),
                        "input": block.get("input"),
                        "json": "",
                    }
                elif kind == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "input_json_delta" and index in blocks:
                        blocks[index]["json"] += delta.get("partial_json", "")
                elif kind == "message_delta":
                    stop_reason = (event.get("delta") or {}).get("stop_reason", stop_reason)
                elif kind == "error":
                    error = event.get("error") or {}
                    errors.append({"type": error.get("type"), "code": error.get("code")})
    except urllib.error.HTTPError as error:
        status = error.code
        try:
            details = json.loads(error.read()).get("error") or {}
            errors.append({"type": details.get("type"), "code": details.get("code")})
        except (ValueError, AttributeError):
            errors.append({"type": "http_error", "code": status})
    except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException) as error:
        errors.append({"type": type(error).__name__})
    tools = []
    for block in blocks.values():
        if block["type"] == "tool_use":
            try:
                value = json.loads(block["json"]) if block["json"] else block["input"]
            except ValueError:
                value = None
            tools.append({"name": block["name"], "ready": value.get("ready") if isinstance(value, dict) else None})
    passed = (
        status == 200
        and not errors
        and counts["message_stop"] == 1
        and stop_reason == "tool_use"
        and tools == [{"name": "gateway_check", "ready": True}]
    )
    report = {
        "observation": observation,
        "model": model,
        "passed": passed,
        "status": status,
        "revision": revision,
        "headers_seconds": headers_seconds,
        "first_event_seconds": first_event_seconds,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "events": dict(counts),
        "stop_reason": stop_reason,
        "tools": tools,
        "errors": errors,
    }
    print(json.dumps(report), flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True)
    arguments = parser.parse_args()
    outcomes = [check(model) for model in arguments.model]
    raise SystemExit(0 if all(outcomes) else 1)
