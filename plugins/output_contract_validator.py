"""Validate hard completion contracts before a physical response is accepted.

The contracts handled here are:

* structured JSON requests (``response_format`` is set) must contain a
  complete, parseable, schema-valid payload;
* locally validated JSON uses its metadata schema without requiring native
  structured-output support, and rejects explicitly truncated completions;
* explicit visible-text requests require complete visible text, including
  recursive interpreter turns that cannot request a final-answer JSON schema;
* required/named tool requests must contain native tool calls whose names and
  arguments satisfy the exact advertised tool schemas.

This validator deliberately does not parse prose, XML, or Markdown into tool
calls.  A physical route that ignores a native tool contract is rejected so
the existing provider dispatcher can try another compatible route.

``finish_reason``, provider status codes, reasoning fields, and token usage
are supporting diagnostics — they explain *why* a contract failure happened,
but they do not define it.

Rejection criterion
-------------------
Reject when: missing schema-valid payload (content=None/empty, or content
is not valid JSON matching the expected shape).

Do NOT reject on:
  * ``finish_reason=length`` for native JSON — the JSON may still be complete
  * HTTP status codes — adapter translation can mask real failures
  * Reasoning content present — reasoning is a channel, not a contract failure

Diagnostics logged per attempt:
  * finish_reason, content_kind, content_chars
  * has_tool_calls, has_refusal
  * has_reasoning, reasoning_chars
  * completion_tokens (if available)

Plain chat and ``tool_choice=auto`` requests without an explicit visible-text
contract are left alone.

Pair with LiteLLM's built-in ``enable_json_schema_validation: true`` which
catches *malformed* JSON.  This hook catches the *absent* JSON that schema
validation never sees (content=None skips the native validator entirely).
"""
# Keep annotations concrete: LiteLLM's file-based callback loader may execute
# this module without registering it in sys.modules. Postponed annotations
# make dataclasses look up that missing module during class creation.

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import fastjsonschema
import litellm
from litellm.integrations.custom_logger import CustomLogger

log = logging.getLogger("output_contract_validator")


class Verdict(Enum):
    """Classification of a structured completion attempt."""

    ACCEPT = "accept"
    TERMINAL_REFUSAL = "terminal_refusal"
    RETRYABLE_INVALID_COMPLETION = "retryable_invalid_completion"
    CONTRACT_MISMATCH = "contract_mismatch"
    SCHEMA_MISMATCH = "schema_mismatch"


class FailureClass(Enum):
    """Content-free classification for route performance statistics."""

    no_choices = "no_choices"
    no_visible_payload = "no_visible_payload"
    invalid_json = "invalid_json"
    schema_mismatch = "schema_mismatch"
    tool_mismatch = "tool_mismatch"
    provider_terminal_state = "provider_terminal_state"
    explicit_refusal = "explicit_refusal"


@dataclass(frozen=True)
class Validation:
    """Result of contract validation."""

    verdict: Verdict
    reason: str
    failure_class: FailureClass | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _extract_visible_text(message: Any, *, content_parts: bool = False) -> str:
    """Return stripped visible text from a choice message, or ''."""
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, str):
        return content.strip()
    if content_parts and isinstance(content, list):
        return "".join(part["text"] for part in content
                       if isinstance(part, dict) and part.get("type") not in {"reasoning", "thinking"}
                       and isinstance(part.get("text"), str)).strip()
    return ""


def _extract_reasoning_text(message: Any) -> str:
    """Return reasoning content if present, or ''."""
    if message is None:
        return ""
    rc = getattr(message, "reasoning_content", None)
    if isinstance(rc, str):
        return rc.strip()
    thinking = getattr(message, "thinking_blocks", None)
    if isinstance(thinking, list):
        parts = []
        for block in thinking:
            if isinstance(block, dict):
                parts.append(block.get("thinking", ""))
            elif hasattr(block, "thinking"):
                parts.append(block.thinking or "")
        return " ".join(parts).strip()
    return ""


def _has_tool_calls(message: Any) -> bool:
    """True when the message carries one or more tool/function calls."""
    tool_calls = getattr(message, "tool_calls", None)
    if not tool_calls:
        return False
    return len(tool_calls) > 0


def _required_tool_name(request_data: dict[str, Any]) -> str | None:
    """Return a required tool name, ``*`` for any tool, or None for no hard tool contract."""
    choice = request_data.get("tool_choice")
    if choice is None:
        return None
    if isinstance(choice, str):
        if choice in {"auto", "none"}:
            return None
        if choice == "required":
            return "*"
        return choice
    if not isinstance(choice, dict):
        return None
    kind = choice.get("type")
    if kind in {"auto", "none"}:
        return None
    if kind == "any":
        return "*"
    function = choice.get("function")
    if isinstance(function, dict) and isinstance(function.get("name"), str):
        return function["name"]
    if kind == "tool" and isinstance(choice.get("name"), str):
        return choice["name"]
    return None


def _tool_schemas(request_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize OpenAI/Anthropic function definitions to name -> JSON Schema."""
    result: dict[str, dict[str, Any]] = {}
    tools = request_data.get("tools") or request_data.get("functions") or []
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            schema = function.get("parameters")
        else:
            name = tool.get("name")
            schema = tool.get("input_schema")
        if isinstance(name, str) and isinstance(schema, dict):
            result[name] = schema
    return result


def _response_tool_calls(response: Any) -> list[tuple[str, Any]]:
    """Return normalized (name, arguments) pairs without interpreting visible text."""
    calls: list[tuple[str, Any]] = []
    choices = getattr(response, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        for call in (getattr(message, "tool_calls", None) or []):
            function = getattr(call, "function", None)
            name = getattr(function, "name", None)
            arguments = getattr(function, "arguments", None)
            if isinstance(name, str):
                calls.append((name, arguments))
        if calls:
            return calls

    raw = response if isinstance(response, dict) else (
        response.model_dump(exclude_none=True) if hasattr(response, "model_dump") else None
    )
    if not isinstance(raw, dict):
        return calls

    raw_choices = raw.get("choices") or []
    if raw_choices and isinstance(raw_choices[0], dict):
        message = raw_choices[0].get("message") or {}
        if isinstance(message, dict):
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function") or {}
                if isinstance(function, dict) and isinstance(function.get("name"), str):
                    calls.append((function["name"], function.get("arguments")))
    if calls:
        return calls

    for block in raw.get("content") or []:
        if (isinstance(block, dict) and block.get("type") == "tool_use"
                and isinstance(block.get("name"), str)):
            calls.append((block["name"], block.get("input")))
    if calls:
        return calls

    # Responses API bridges may surface native function calls as output items
    # before Chat-Completions normalization.
    for item in raw.get("output") or []:
        if (isinstance(item, dict) and item.get("type") in {"function_call", "tool_call"}
                and isinstance(item.get("name"), str)):
            calls.append((item["name"], item.get("arguments")))
    return calls


def validate_required_tool_completion(
    request_data: dict[str, Any],
    response: Any,
) -> Validation | None:
    """Validate a required/named native tool response, or return None when optional."""
    required = _required_tool_name(request_data)
    if required is None:
        return None
    schemas = _tool_schemas(request_data)
    calls = _response_tool_calls(response)
    diagnostics = {
        "required_tool": required,
        "tool_call_count": len(calls),
        "tool_names": [name for name, _ in calls],
    }
    if not calls:
        return Validation(
            verdict=Verdict.RETRYABLE_INVALID_COMPLETION,
            reason="required native tool call was not returned",
            failure_class=FailureClass.tool_mismatch,
            diagnostics=diagnostics,
        )
    for name, arguments in calls:
        if required != "*" and name != required:
            return Validation(
                verdict=Verdict.CONTRACT_MISMATCH,
                reason=f"required tool {required!r} was replaced by {name!r}",
                failure_class=FailureClass.tool_mismatch,
                diagnostics=diagnostics,
            )
        schema = schemas.get(name)
        if schema is None:
            return Validation(
                verdict=Verdict.CONTRACT_MISMATCH,
                reason=f"response called unadvertised tool {name!r}",
                failure_class=FailureClass.tool_mismatch,
                diagnostics=diagnostics,
            )
        try:
            payload = json.loads(arguments) if isinstance(arguments, str) else arguments
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return Validation(
                verdict=Verdict.CONTRACT_MISMATCH,
                reason=f"tool {name!r} arguments are not valid JSON: {exc}",
                failure_class=FailureClass.tool_mismatch,
                diagnostics=diagnostics,
            )
        try:
            fastjsonschema.compile(schema)(payload)
        except (fastjsonschema.JsonSchemaException, TypeError, ValueError):
            return Validation(
                verdict=Verdict.SCHEMA_MISMATCH,
                reason=f"tool {name!r} arguments do not match its schema",
                failure_class=FailureClass.schema_mismatch,
                diagnostics=diagnostics,
            )
    return Validation(verdict=Verdict.ACCEPT, reason="required tool contract satisfied", diagnostics=diagnostics)


def _has_refusal(message: Any, response: Any) -> bool:
    """True when the response is an explicit provider refusal.

    OpenAI-style refusals live in ``message.refusal``.  Some providers
    signal refusal via ``finish_reason=content_filter`` with a synthetic
    refusal message.  Both cases count as terminal — retrying a different
    model for a policy refusal is generally not productive.
    """
    if message is not None:
        refusal = getattr(message, "refusal", None)
        if refusal:
            return True
    finish_reason = getattr(
        getattr(response, "choices", [None])[0] if getattr(response, "choices", None) else None,
        "finish_reason",
        None,
    )
    return finish_reason == "content_filter"


def _extract_requested_schema(request_data: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the JSON Schema from the request's response_format.

    Handles both common OpenAI-style nesting variants:
    - ``{"type": "json_schema", "json_schema": {"schema": {...}}}``
    - ``{"type": "json_schema", "json_schema": {"json_schema": {...}}}``

    Returns None when no schema was requested.
    """
    from plugins.request_contract import schema_requested
    return schema_requested(request_data)


def _output_policy(request_data: dict[str, Any], enforcement: str) -> dict[str, Any] | None:
    for name in ("litellm_metadata", "metadata"):
        metadata = request_data.get(name)
        if isinstance(metadata, dict) and metadata.get("output_enforcement") == enforcement:
            return metadata
    return None


def _validate_schema(obj: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate obj against the requested JSON Schema.

    Returns (True, None) on success, (False, path_hint) on failure.
    Uses fastjsonschema for compile-then-validate performance.
    """
    try:
        validator = fastjsonschema.compile(schema)
        validator(obj)
        return True, None
    except fastjsonschema.JsonSchemaException as exc:
        path = exc.name or str(exc.path) if exc.path else ""
        return False, path or str(exc)[:200]


def _schema_matches(obj: Any, request_data: dict[str, Any]) -> tuple[bool, str | None]:
    """Check whether *obj* matches the requested JSON schema.

    Returns (True, None) when:
    - the response is a valid dict/list AND no strict schema was requested
    - the response validates against the exact requested schema

    Returns (False, reason) when the response fails schema validation.

    Native JSON Schema and advertised metadata schemas must match exactly.
    A json_object request without either schema accepts a dict/list.
    """
    schema = _extract_requested_schema(request_data)
    if schema is None:
        for name in ("litellm_metadata", "metadata"):
            metadata = request_data.get(name)
            if isinstance(metadata, dict) and "local_json_schema" in metadata:
                schema = metadata["local_json_schema"]
                if not isinstance(schema, (dict, bool)):
                    return False, "metadata JSON schema is invalid"
                break
    if schema is None:
        # No strict schema was requested — any dict/list is fine
        if isinstance(obj, (dict, list)):
            return True, None
        return False, "expected dict/list but got non-container"
    # Strict schema mode — validate against the exact schema
    ok, path = _validate_schema(obj, schema)
    if ok:
        return True, None
    return False, f"schema validation failed at {path}"


def _build_diagnostics(
    message: Any,
    response: Any,
    visible_text: str,
    reasoning_text: str,
) -> dict[str, Any]:
    """Build rich diagnostics dict for logging and reporting."""
    choices = getattr(response, "choices", []) or []
    choice = choices[0] if choices else None
    finish_reason = getattr(choice, "finish_reason", None) if choice else None

    usage = getattr(response, "usage", None)
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None

    return {
        "finish_reason": finish_reason,
        "content_kind": type(
            getattr(message, "content", None) if message is not None else None
        ).__name__,
        "content_chars": len(visible_text),
        "has_tool_calls": _has_tool_calls(message),
        "has_refusal": _has_refusal(message, response),
        "has_reasoning": bool(reasoning_text),
        "reasoning_chars": len(reasoning_text),
        "completion_tokens": completion_tokens,
    }


def validate_structured_completion(
    request_data: dict[str, Any],
    response: Any,
) -> Validation:
    """Classify whether completed JSON or visible text satisfies its contract.

    Returns a ``Validation`` with verdict and diagnostics.  The caller maps
    verdicts to actions (accept, raise for fallback, etc.).
    """
    from plugins.request_contract import output_format, schema_requested
    contract = output_format(request_data)
    local_policy = _output_policy(request_data, "local_validate")
    text_policy = not contract and _output_policy(request_data, "visible_text") is not None
    output_kind = "visible-text" if text_policy else "structured"
    if local_policy is not None and not isinstance(local_policy.get("local_json_schema"), (dict, bool)):
        return Validation(verdict=Verdict.CONTRACT_MISMATCH, reason="local JSON request has no schema")
    if contract.get("type") == "json_schema" and schema_requested(request_data) is None:
        return Validation(verdict=Verdict.CONTRACT_MISMATCH, reason="json_schema request has no schema")
    choices = getattr(response, "choices", None) or []
    message = None

    if choices:
        choice = choices[0]
        message = getattr(choice, "message", None)

    visible_text = _extract_visible_text(message, content_parts=local_policy is not None or text_policy)
    reasoning_text = _extract_reasoning_text(message)
    diagnostics = _build_diagnostics(message, response, visible_text, reasoning_text)

    # --- 1. Empty choices — provider returned nothing ---
    if not choices:
        return Validation(
            verdict=Verdict.RETRYABLE_INVALID_COMPLETION,
            reason=("[local_json_output:empty] " if local_policy is not None else "")
                   + f"{output_kind} completion returned no choices",
            failure_class=FailureClass.no_choices,
            diagnostics=diagnostics,
        )

    # --- 2. Explicit refusal is terminal, not retryable ---
    if diagnostics["has_refusal"]:
        return Validation(
            verdict=Verdict.TERMINAL_REFUSAL,
            reason="provider returned explicit content policy refusal",
            failure_class=FailureClass.explicit_refusal,
            diagnostics=diagnostics,
        )

    if (local_policy is not None or text_policy) and diagnostics["finish_reason"] == "length":
        return Validation(
            verdict=Verdict.RETRYABLE_INVALID_COMPLETION,
            reason=("[local_json_output:truncated] " if local_policy is not None else "")
                   + f"{output_kind} output budget exhausted (finish_reason=length)",
            failure_class=FailureClass.provider_terminal_state,
            diagnostics=diagnostics,
        )

    # --- 3. Tool calls are not "empty" but are a contract mismatch for JSON ---
    if diagnostics["has_tool_calls"]:
        return Validation(
            verdict=Verdict.CONTRACT_MISMATCH,
            reason=f"{output_kind} request expected {'visible text' if text_policy else 'JSON payload'}, got tool calls",
            failure_class=FailureClass.tool_mismatch,
            diagnostics=diagnostics,
        )

    # --- 4. No text at all ---
    if not visible_text:
        return Validation(
            verdict=Verdict.RETRYABLE_INVALID_COMPLETION,
            reason=(
                ("[local_json_output:empty] " if local_policy is not None else "")
                + f"{output_kind} completion returned no visible content "
                f"(finish_reason={diagnostics['finish_reason']})"
            ),
            failure_class=FailureClass.no_visible_payload,
            diagnostics=diagnostics,
        )

    if text_policy:
        return Validation(verdict=Verdict.ACCEPT, reason="visible-text contract satisfied", diagnostics=diagnostics)

    # --- 5. Try to parse as JSON ---
    if local_policy is not None and visible_text.startswith("```") and visible_text.endswith("```"):
        first, separator, rest = visible_text.partition("\n")
        if separator and first.lower() in {"```", "```json"}:
            visible_text = rest[:-3].strip()
    try:
        obj = json.loads(visible_text)
        if local_policy is not None:
            json.dumps(obj, allow_nan=False)
    except (json.JSONDecodeError, ValueError) as exc:
        return Validation(
            verdict=Verdict.RETRYABLE_INVALID_COMPLETION,
            reason=f"structured completion is not valid JSON: {exc}",
            failure_class=FailureClass.invalid_json,
            diagnostics=diagnostics,
        )

    # --- 6. Validate against the requested schema shape ---
    schema_ok, schema_path = _schema_matches(obj, request_data)
    if not schema_ok:
        return Validation(
            verdict=Verdict.SCHEMA_MISMATCH,
            reason=f"structured completion does not match requested schema: {schema_path}",
            failure_class=FailureClass.schema_mismatch,
            diagnostics=diagnostics,
        )

    # --- 7. Contract satisfied ---
    return Validation(
        verdict=Verdict.ACCEPT,
        reason="contract satisfied",
        diagnostics=diagnostics,
    )


class OutputContractValidator(CustomLogger):
    """Validate structured completions before they cross the proxy boundary.

    Maps ``Validation`` verdicts to Router-visible signals:

    * ``ACCEPT`` → pass through
    * ``TERMINAL_REFUSAL`` → pass through (do not retry; provider policy blocked it)
    * ``RETRYABLE_INVALID_COMPLETION`` → raise ``InternalServerError`` to trigger fallback
    * ``CONTRACT_MISMATCH`` → raise ``InternalServerError`` to trigger fallback
    """

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        from plugins.request_contract import output_format
        constrained = (_required_tool_name(request_data) is not None or output_format(request_data)
                       or _output_policy(request_data, "local_validate") is not None
                       or _output_policy(request_data, "visible_text") is not None)
        from plugins.request_lifecycle import guarded_stream, close_stream
        response = guarded_stream(response)
        chunks = []
        try:
            if not constrained:
                async for chunk in response:
                    yield chunk
                return
            async for chunk in response:
                chunks.append(chunk)
            from litellm.proxy.guardrails.anthropic_sse import assemble_anthropic_sse_stream, is_raw_sse_stream
            if is_raw_sse_stream(chunks):
                completed = assemble_anthropic_sse_stream(chunks)
            elif chunks and hasattr(chunks[0], "choices"):
                completed = litellm.stream_chunk_builder(chunks, messages=request_data.get("messages"))
            else:
                completed = next((getattr(chunk, "response", None) for chunk in reversed(chunks)
                                  if getattr(chunk, "type", None) in {"response.completed", "response.incomplete"}), None)
            if completed is None:
                self._raise_retryable(request_data, Validation(
                    Verdict.RETRYABLE_INVALID_COMPLETION, "stream returned no complete response"), None)
            await self.async_post_call_success_deployment_hook(request_data, completed, None)
            for chunk in chunks:
                yield chunk
        finally:
            await close_stream(response)

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, Any],
        response: Any,
        call_type: str,
    ) -> Any:
        # None means "unchanged, continue observers". Returning response here
        # short-circuits the SDK dispatcher and leaks later quota/egress leases.
        # A required/named tool is a hard output contract just like JSON schema.
        tool_result = validate_required_tool_completion(request_data, response)
        if tool_result is not None:
            if tool_result.verdict == Verdict.ACCEPT:
                return None
            self._raise_retryable(request_data, tool_result, response)

        # Plain chat is unconstrained unless the caller requires visible text.
        from plugins.request_contract import output_format
        contract = output_format(request_data)
        if (not contract and _output_policy(request_data, "local_validate") is None
                and _output_policy(request_data, "visible_text") is None):
            return None
        if contract:
            request_data = {**request_data, "response_format": contract}

        # Native Anthropic completed responses carry text blocks, not choices.
        # Never consume a stream here; only completed responses are validated.
        received_response = response
        if not isinstance(response, litellm.ModelResponse):
            raw = response if isinstance(response, dict) else (response.model_dump() if hasattr(response, "model_dump") else None)
            if not isinstance(raw, dict):
                return None
            from types import SimpleNamespace
            if isinstance(raw.get("output"), list):
                blocks = [block for item in raw["output"] if isinstance(item, dict)
                          for block in item.get("content", []) if isinstance(block, dict)]
                incomplete = raw.get("status") != "completed"
                refused = any(block.get("type") == "refusal" for block in blocks)
            elif isinstance(raw.get("content"), list):
                blocks = raw["content"]
                incomplete = raw.get("stop_reason") == "max_tokens"
                refused = raw.get("stop_reason") == "refusal"
            else:
                return None
            text = "".join(b.get("text", "") for b in blocks if b.get("type") in {"text", "output_text"})
            message = SimpleNamespace(content=text, refusal=("provider refusal" if refused else None),
                                      tool_calls=[b for b in blocks if b.get("type") == "tool_use"])
            response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=("length" if incomplete else "stop"))], usage=raw.get("usage"))

        result = validate_structured_completion(request_data, response)

        if result.verdict == Verdict.ACCEPT:
            return None

        if result.verdict == Verdict.TERMINAL_REFUSAL:
            # Pass through — do not trigger retry/fallback for policy refusals.
            log.warning(
                "output_contract_validator: TERMINAL_REFUSAL %s — %s",
                self._model_name(request_data),
                result.reason,
            )
            return None

        # RETRYABLE_INVALID_COMPLETION, CONTRACT_MISMATCH, or SCHEMA_MISMATCH
        # → trigger fallback.  All three represent a usable-but-broken response
        # that the next attempt on a different lane might fix.
        self._raise_retryable(request_data, result, received_response)

    @staticmethod
    def _model_name(request_data: dict[str, Any]) -> str:
        metadata = (
            request_data.get("litellm_metadata")
            or request_data.get("metadata")
            or {}
        )
        return str(
            metadata.get("pre_routing_selected_model")
            or metadata.get("model_group")
            or request_data.get("model")
            or "unknown"
        )

    @staticmethod
    def _raise_retryable(
        request_data: dict[str, Any],
        result: Validation,
        response: Any,
    ) -> None:
        """Raise InternalServerError to trigger Router retry/fallback.

        LiteLLM's Router uses InternalServerError as the signal for fallback
        dispatch (see ``async_function_with_fallbacks_common_utils``).  Any
        other exception type may be swallowed or retried differently.
        """
        metadata = (
            request_data.get("litellm_metadata")
            or request_data.get("metadata")
            or {}
        )

        model = str(
            metadata.get("pre_routing_selected_model")
            or metadata.get("model_group")
            or request_data.get("model")
            or "unknown"
        )

        diag_str = " ".join(f"{k}={v}" for k, v in result.diagnostics.items())
        failure_str = f" failure_class={result.failure_class.value}" if result.failure_class else ""

        log.warning(
            "output_contract_validator: REJECT %s — %s [%s%s] "
            "(completion rejected)",
            model, result.reason, diag_str, failure_str,
        )

        error = litellm.InternalServerError(
            message=f"OutputContractError: {result.reason}",
            llm_provider="output_contract_validator",
            model=model,
        )
        error._applypilot_received_response = response
        raise error


output_contract_validator = OutputContractValidator()
