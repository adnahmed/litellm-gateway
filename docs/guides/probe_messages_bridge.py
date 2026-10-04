#!/usr/bin/env python3
"""End-to-end Claude Messages (/v1/messages) probes for the custom_openai bridge.

Drives the EXACT code path Claude Code uses against LiteLLM's /v1/messages:

    anthropic_messages                    (litellm/.../experimental_pass_through/messages/handler.py:189,
                                           the async entry the proxy /v1/messages route calls)
      -> anthropic_messages_handler       (handler.py:375)
      -> LiteLLMMessagesToCompletionTransformationHandler
             (only provider == "openai" routes to /responses; custom_openai goes here)
      -> POST {api_base}/chat/completions  (OpenAILikeChatConfig, inherits OpenAIGPTConfig)

NOTE: this used to be the `openai_like/` bridge. openai_like is NOT dispatchable
by litellm.completion() in the generated fabric's LiteLLM version (no dispatch
branch -> LiteLLMUnknownProvider), so the generator/validator now emit the
`custom_openai/` prefix + custom_llm_provider=custom_openai, which resolves to a
first-class chat dispatch with our api_base. This probe selects custom_openai lanes.

For every `custom_openai` provider family in the generated fabric this runs, against
one real credential slot (preferring the browser lane, else the best degrade-tier lane):

    A basic        single text turn round trip
    B tool_use     the model must emit an Anthropic `tool_use` content block
    C tool_result  assistant tool_use -> user tool_result -> multi-turn continuation,
                   the echoed tool value must survive the whole transformation
    D streaming    /v1/messages stream=true; Anthropic SSE blocks come back
    E thinking     best-effort reasoning block replay (provider-specific, reported not failed)

Upstream modes:
    default            live. A local capture/forward proxy logs the wire path (asserting
                       it is /chat/completions and never /responses) and forwards to the
                       real provider with the real key. Families with no key in the
                       environment are reported SKIPPED.
    --mock-upstream    no secrets. A local OpenAI-compatible mock returns canned chat
                       completions (tool_calls + SSE + echoed tool values); /responses
                       returns 404 so a routing regression fails loudly. Exercises the
                       full /v1/messages -> /chat/completions transformation round trip.
    -n, --dry          no network. Resolve lanes, print wiring, call nothing.

Usage:
    probe_messages_bridge.py --config docs/guides/litellm.yaml [--mock-upstream]
        [-p kilo,zai,...] [--skip-stream] [--skip-thinking] [--timeout 60] [--checkout]
"""

import argparse
import asyncio
import json
import os
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERBOSE = False


def log(msg: str = "") -> None:
    print(msg, flush=True)


def vlog(msg: str) -> None:
    if VERBOSE:
        log("    " + msg)


def load_lanes(config: Path) -> list[dict]:
    import yaml

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    return cfg.get("model_list") or []


def resolve_env(alias: str | None) -> str | None:
    """Resolve litellm's 'os.environ/K' or 'os.environ/K:' aliases to the env value."""
    if not alias:
        return None
    if alias.startswith("os.environ/"):
        return os.environ.get(alias[len("os.environ/"):], "") or None
    return alias


def env_name_of(alias: str | None) -> str | None:
    if not alias:
        return None
    if alias.startswith("os.environ/"):
        return alias[len("os.environ/"):]
    return None


def pick_lanes(lanes: list[dict]) -> dict[str, dict]:
    """One lane per custom_openai provider family: browser lane preferred, else best degrade-tier lane."""
    families: dict[str, list[dict]] = {}
    for m in lanes:
        lp = m.get("litellm_params") or {}
        info = m.get("model_info") or {}
        if (lp.get("custom_llm_provider") or "") != "custom_openai":
            continue
        tier = info.get("public_tier") or ""
        if tier not in ("browser", "agent-reasoning", "agent-general", "agent-fast"):
            continue
        families.setdefault(info.get("provider"), []).append(m)

    out: dict[str, dict] = {}
    tier_rank = {"browser": 0, "agent-reasoning": 1, "agent-general": 2, "agent-fast": 3}
    for provider, ms in sorted(families.items()):
        def key(m: dict):
            tier = m.get("model_info", {}).get("public_tier")
            prio = (m.get("litellm_params", {}).get("metadata") or {}).get("fabric_priority") or 1e9
            return (tier_rank.get(tier, 9), prio)

        ms.sort(key=key)
        m = ms[0]
        lp = m["litellm_params"]
        out[provider] = {
            "model_name": m.get("model_name"),
            "model": lp["model"],
            "api_base": resolve_env(lp.get("api_base")),
            "api_key": resolve_env(lp.get("api_key")),
            "key_env": env_name_of(lp.get("api_key")),
            "tier": m.get("model_info", {}).get("public_tier"),
            "lane": (lp.get("metadata") or {}).get("quota_lane"),
        }
    return out


# ---------------------------------------------------------------------------
# Upstream servers
# ---------------------------------------------------------------------------

class _Capture(threading.local):
    def __init__(self):
        self.paths: list[str] = []
        self.bodies: list[dict] = []
        self.auth_present: list[bool] = []


CAPTURE = _Capture()

# Live capture-forward routing. Each family probes against the LOCAL listener
# but the handler must forward each request to THAT family's real upstream.
# Keys are distinct per family/lane, so map the Authorization key -> upstream.
_UPSTREAM_BY_KEY: dict[str, str] = {}
_DEFAULT_UPSTREAM: str | None = None


class CaptureForwardHandler(BaseHTTPRequestHandler):
    """Live mode: log the wire path, then forward the request to the real upstream."""

    def _upstream(self) -> str | None:
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
            if key in _UPSTREAM_BY_KEY:
                return _UPSTREAM_BY_KEY[key]
        return _DEFAULT_UPSTREAM

    def _do(self):
        upstream = self._upstream()
        CAPTURE.paths.append(self.path)
        self._record_auth()
        if self.path == "/responses":
            self.send_response(404)
            self.end_headers()
            return
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/chat/completions":
            CAPTURE.bodies.append(self._safe_parse(body))
        if not upstream:
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"no upstream mapped for this credential")
            return
        url = upstream.rstrip("/") + self.path
        import urllib.request

        headers = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "x-api-key", "anthropic-version", "anthropic-beta")}
        req = urllib.request.Request(url, data=body, headers=headers, method=self.command)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
                self.send_response(resp.status)
                for k, v in resp.headers.items():
                    if k.lower() in ("content-type",):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)
        except Exception as exc:
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(f"upstream error: {exc}".encode())

    def _safe_parse(self, body: bytes) -> dict:
        try:
            parsed = json.loads(body)
            parsed["prompt_tokens_mock"] = len(str(parsed.get("messages", "")).split())
            return parsed
        except Exception:
            return {"raw": body[:200].decode(errors="replace")}

    def _record_auth(self):
        auth = any(k.lower() == "authorization" for k in self.headers)
        CAPTURE.auth_present.append(bool(auth))

    do_GET = _do

    def do_POST(self):
        self._do()

    def do_PUT(self):
        self._do()

    def log_message(self, *a):
        return None


class MockMessagesHandler(BaseHTTPRequestHandler):
    """OpenAI-compatible chat-completions mock. /responses is a 404 trap."""

    def _respond_404(self):
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"error":{"message":"not found"}}')

    def do_POST(self):
        CAPTURE.paths.append(self.path)
        self._record_auth()
        if self.path == "/responses":
            self._respond_404()
            return
        if self.path not in ("/chat/completions",):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            req = json.loads(raw)
        except Exception:
            req = {}
        CAPTURE.bodies.append(req)
        self._handle(req)

    def _record_auth(self):
        auth = any(k.lower() == "authorization" for k in self.headers)
        CAPTURE.auth_present.append(bool(auth))

    def _handle(self, req: dict):
        stream = bool(req.get("stream"))
        if stream:
            self._send_sse(req)
            return
        tool_calls = None
        has_tool_msg = any((m or {}).get("role") == "tool" for m in req.get("messages", []))
        has_tools = bool(req.get("tools"))
        if has_tool_msg:
            content = "Mock upstream read tool result: 72F and sunny"
            finish = "stop"
        elif has_tools:
            content = None
            finish = "tool_calls"
            tool_calls = [{"id": "call_mock_1", "type": "function",
                           "function": {"name": "get_weather", "arguments": '{"city": "Seattle"}'}}]
        else:
            content = "OK"
            finish = "stop"
            tool_calls = None
        message: dict = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        payload = {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 0, "model": (req.get("model") or "mock"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, req: dict):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        chunks = [
            {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]},
            {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        for c in chunks:
            self.wfile.write(("data: " + json.dumps(c) + "\n\n").encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *a):
        return None

    do_GET = do_POST

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}

BASIC_SYSTEM = "You are a terse assistant. Keep any reply to a single short sentence."


def _text_blocks(content):
    return [b for b in (content or []) if isinstance(b, dict) and b.get("type") == "text"]


def _assert_text_contains(resp, needle: str, stage: str) -> None:
    raw = getattr(resp, "model_dump", lambda: resp)()
    content = None
    if isinstance(raw, dict):
        content = raw.get("content")
    elif hasattr(resp, "content"):
        content = resp.content
    texts = _text_blocks(content)
    joined = " ".join(b.get("text", "") for b in texts)
    if needle.lower() not in joined.lower():
        raise AssertionError(f"[{stage}] assistant text does not contain {needle!r}: {joined[:200]!r}")


def _anno(family: dict) -> str:
    return f"{family['tier']:14s} {family['model']}"


async def probe_family(family: dict, *, mock: bool, skip_stream: bool, skip_thinking: bool, timeout: int):
    from litellm.llms.anthropic.experimental_pass_through.messages.handler import anthropic_messages

    results: list[str] = []
    detail: list[str] = []
    log()
    log(f"== {family['model_name']}  ({_anno(family)})")
    vlog(f"lane={family['lane']} key_env={family['key_env']} api_base={family['api_base']}")

    def base_kwargs(**more):
        return dict(
            max_tokens=256,
            system=BASIC_SYSTEM,
            model=family["model"],
            custom_llm_provider="custom_openai",
            api_base=family["api_base"],
            api_key=family["api_key"],
            temperature=0.2,
            **more,
        )

    # A. basic text turn -----------------------------------------------------
    try:
        resp = await asyncio.wait_for(anthropic_messages(**base_kwargs(messages=[{"role": "user", "content": "Reply with exactly: OK"}])), timeout)
        _assert_text_contains(resp, "OK", "basic")
        results.append("basic:PASS")
    except Exception as exc:
        results.append("basic:FAIL")
        detail.append(f"basic -> {type(exc).__name__}: {str(exc)[:200]}")
        log("  basic          FAIL  " + str(exc)[:160])
        return results, detail, CAPTURE
    log("  basic          PASS")

    # B. tool_use ------------------------------------------------------------
    tool_messages = [{"role": "user", "content": "What's the weather in Seattle? Use the get_weather tool with city=Seattle."}]
    try:
        resp = await asyncio.wait_for(anthropic_messages(**base_kwargs(messages=tool_messages, tools=[WEATHER_TOOL], tool_choice={"type": "auto"})), timeout)
        raw = getattr(resp, "model_dump", lambda: resp)()
        content = raw.get("content") if isinstance(raw, dict) else resp.content
        tu = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "get_weather"]
        if not tu:
            raise AssertionError("no get_weather tool_use block in assistant message")
        tool_use_id = tu[0]["id"]
        tool_input = tu[0].get("input", {})
        if tool_input.get("city") != "Seattle":
            raise AssertionError(f"tool_use input unexpected: {tool_input}")
        results.append("tool_use:PASS")
        log("  tool_use       PASS")
    except Exception as exc:
        results.append("tool_use:FAIL")
        detail.append(f"tool_use -> {type(exc).__name__}: {str(exc)[:200]}")
        log("  tool_use       FAIL  " + str(exc)[:160])
        return results, detail, CAPTURE

    # C. tool_result + multi-turn continuation -------------------------------
    assistant_turn = {"role": "assistant", "content": [
        {"type": "text", "text": ""},
        {"type": "tool_use", "id": tool_use_id, "name": "get_weather", "input": {"city": "Seattle"}},
    ]}
    user_result = {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tool_use_id, "content": "72F and sunny in Seattle"},
    ]}
    history = tool_messages + [assistant_turn, user_result,
                               {"role": "user", "content": "Now summarize in one line what get_weather returned."}]
    try:
        resp = await asyncio.wait_for(anthropic_messages(**base_kwargs(messages=history, tools=[WEATHER_TOOL])), timeout)
        _assert_text_contains(resp, "72F", "tool_result")
        results.append("tool_result:PASS")
        log("  tool_result    PASS")
    except Exception as exc:
        results.append("tool_result:FAIL")
        detail.append(f"tool_result -> {type(exc).__name__}: {str(exc)[:200]}")
        log("  tool_result    FAIL  " + str(exc)[:160])
        return results, detail, CAPTURE

    # D. streaming -----------------------------------------------------------
    if not skip_stream:
        try:
            ret = anthropic_messages(**base_kwargs(messages=[{"role": "user", "content": "Reply with exactly: OK"}], stream=True))
            ret = await asyncio.wait_for(ret, timeout)
            buf: list[str] = []
            async for chunk in ret:
                buf.append(chunk if isinstance(chunk, str) else str(chunk))
            joined = "\n".join(buf)
            if not buf or ("content_block_delta" not in joined and "message_start" not in joined and "OK" not in joined):
                raise AssertionError(f"no Anthropic SSE evidence in stream (chunks={len(buf)})")
            results.append("stream:PASS")
            log("  stream         PASS")
        except Exception as exc:
            results.append("stream:FAIL")
            detail.append(f"stream -> {type(exc).__name__}: {str(exc)[:200]}")
            log("  stream         FAIL  " + str(exc)[:160])
            return results, detail, CAPTURE

    # E. thinking / reasoning history replay (best effort) ---------------------
    if not skip_thinking:
        try:
            replay = history[:-1] + [
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me recall the tool value.", "signature": "mock_sig"}]},
                history[-1],
            ]
            resp = await asyncio.wait_for(anthropic_messages(**base_kwargs(
                messages=replay, tools=[WEATHER_TOOL],
                thinking={"type": "enabled", "budget_tokens": 256})), timeout)
            _assert_text_contains(resp, "72F", "thinking")
            results.append("thinking:PASS")
            log("  thinking       PASS  (reasoning replay tolerated)")
        except Exception as exc:
            results.append("thinking:REPORT")
            log("  thinking       REPORT " + str(exc)[:160].replace("\n", " "))
            detail.append(f"thinking -> {type(exc).__name__}: {str(exc)[:200]}")
    else:
        log("  thinking       [skipped]")

    # Wire transparency ------------------------------------------------------
    paths = list(CAPTURE.paths)
    bodies = list(CAPTURE.bodies)
    all_chat = paths and all(p == "/chat/completions" for p in paths)
    if all_chat:
        log(f"  wire           {Counter(paths).most_common()} (no /responses)")
    elif paths:
        log(f"  wire           WARNING unexpected paths: {Counter(paths).most_common()}")
        results.append("wire:FAIL")
    key_usage = {}
    last_kw = ["messages", "model", "max_tokens", "stream", "tools", "tool_choice", "temperature", "thinking"]
    for b in bodies:
        for k in last_kw:
            if k in b:
                key_usage[k] = key_usage.get(k, 0) + 1
    observed = {k for k, v in key_usage.items()}
    vlog("outgoing body keys across calls: " + ", ".join(sorted(observed)))
    if "thinking" not in observed:
        vlog("note: no `thinking` key passed to /chat/completions even when requested")
    return results, detail, CAPTURE


# ---------------------------------------------------------------------------
# Server wiring
# ---------------------------------------------------------------------------

def _start_capture_forward(default_upstream: str, by_key: dict[str, str]) -> tuple[str, ThreadingHTTPServer, str]:
    global _DEFAULT_UPSTREAM
    _DEFAULT_UPSTREAM = default_upstream
    _UPSTREAM_BY_KEY.clear()
    _UPSTREAM_BY_KEY.update(by_key)
    server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureForwardHandler)
    host, port = server.server_address[:2]
    return f"http://{host}:{port}", server, "capture-forward"


def _start_mock() -> tuple[str, ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockMessagesHandler)
    host, port = server.server_address[:2]
    return f"http://{host}:{port}", server, "mock-upstream"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main_async(args):
    from litellm.llms.anthropic.experimental_pass_through.messages.handler import anthropic_messages  # noqa: F401  (probe entry)

    lanes = load_lanes(args.config)
    families = pick_lanes(lanes)
    if args.providers:
        want = set(args.providers.split(","))
        families = {k: v for k, v in families.items() if k in want}
    log(f"probe plan: {len(families)} custom_openai families, mode={'mock-upstream' if args.mock_upstream else 'live capture-forward'}")
    for name, f in families.items():
        log(f"  {name:12s} {f['tier']:14s} lane={f['lane']} key={f['key_env']} base={f['api_base']}")

    if args.dry:
        log("\ndry mode: wiring only, no network calls made.")
        return 0

    live_ids: list[tuple[str, dict]] = []
    for name, f in families.items():
        if not args.mock_upstream and (not f["api_key"] or not f["api_base"]):
            log(f"\n** {name}: SKIPPED (no credential {f['key_env']} or base in environment)")
            continue
        live_ids.append((name, f))
    if not live_ids:
        log("\nno families to probe. In live mode set the fabric key env vars "
            "(e.g. KILO_KEY_1, ZAI_KEY_1, ...). Use --mock-upstream for a secret-free "
            "transformation round trip.")
        return 2

    server: ThreadingHTTPServer | None = None
    try:
        if args.mock_upstream:
            base, server, _ = _start_mock()
        else:
            base, server, _ = _start_capture_forward(
                live_ids[0][1]["api_base"],
                {f["api_key"]: f["api_base"] for _, f in live_ids if f.get("api_key")},
            )
        threading.Thread(target=server.serve_forever, daemon=True).start()

        summary: dict[str, str] = {}
        for name, f in live_ids:
            family = dict(f)
            family["api_base"] = base  # point every lane at the local server (forwarding or mock)
            if args.mock_upstream and not family["api_key"]:
                family["api_key"] = "sk-probe-mock"  # mock accepts anything; custom_openai needs a non-empty key
            results, detail, cap = await probe_family(
                family, mock=args.mock_upstream, skip_stream=args.skip_stream,
                skip_thinking=args.skip_thinking, timeout=args.timeout,
            )
            fails = [r for r in results if r.endswith(":FAIL")]
            summary[name] = "FAIL" if fails else ("OK" if any(r.endswith(":PASS") for r in results) else "REPORT")
        log("\n=== summary ===")
        for name, status in summary.items():
            log(f"  {name:12s} {status}")
        bad = sum(1 for s in summary.values() if s == "FAIL")
        if bad:
            log(f"\n{bad} family/families FAILED the /v1/messages round trip.")
            return 1
        log("\nall probed families passed the /v1/messages -> /chat/completions round trip "
            "(wire path verified: no /responses).")
        return 0
    finally:
        if server:
            server.shutdown()


def main() -> int:
    global VERBOSE
    ap = argparse.ArgumentParser(description="Claude Messages /v1/messages e2e probes for the custom_openai bridge")
    ap.add_argument("--config", required=True, type=Path, help="generated litellm.yaml")
    ap.add_argument("--mock-upstream", action="store_true", help="use local OpenAI-compatible mock (no secrets)")
    ap.add_argument("-p", "--providers", help="comma-separated provider families (e.g. kilo,zai)")
    ap.add_argument("--skip-stream", action="store_true")
    ap.add_argument("--skip-thinking", action="store_true")
    ap.add_argument("-n", "--dry", action="store_true", help="resolve wiring only, no network")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--timeout", type=int, default=120, help="per-call timeout seconds (default 120)")
    args = ap.parse_args()
    VERBOSE = args.verbose
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
