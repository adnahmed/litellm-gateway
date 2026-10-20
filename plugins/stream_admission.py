"""Surface lazy provider admission inside LiteLLM's native retry boundary."""

from __future__ import annotations

import json
import logging

from plugins.request_lifecycle import close_stream, guarded_stream
from plugins.stream_support import delegate_stream


def _prelude(chunk):
    """Only known, empty protocol envelopes can precede provider admission."""
    if isinstance(chunk, (str, bytes)):
        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        records = []
        for line in text.splitlines():
            if line.startswith("data:"):
                try:
                    records.append(json.loads(line[5:].strip()))
                except (ValueError, TypeError):
                    return False
            elif line.strip() and not line.startswith(("event:", ":")):
                return False
        return bool(records) and all(_prelude(record) for record in records)
    if not isinstance(chunk, dict):
        dump = getattr(chunk, "model_dump", None)
        if dump is None:
            return False
        chunk = dump(exclude_none=True)
    if not isinstance(chunk, dict):
        return False
    kind = chunk.get("type")
    if kind == "ping":
        return True
    if kind == "message_start":
        return not (chunk.get("message") or {}).get("content")
    if kind == "content_block_start":
        block = chunk.get("content_block") or {}
        return block.get("type") in {"text", "thinking"} and not any(
            value for key, value in block.items() if key != "type"
        )
    if kind in {"response.created", "response.in_progress"}:
        return not (chunk.get("response") or {}).get("output")
    if "choices" not in chunk or chunk.get("usage"):
        return False
    for choice in chunk["choices"]:
        if choice.get("finish_reason") is not None:
            return False
        delta = choice.get("delta")
        if not isinstance(delta, dict) or any(value for key, value in delta.items() if key != "role"):
            return False
    return True


def _terminal(chunk):
    if isinstance(chunk, (str, bytes)):
        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        for line in text.splitlines():
            if line.startswith("data:"):
                try:
                    if _terminal(json.loads(line[5:].strip())):
                        return True
                except (ValueError, TypeError):
                    continue
        return False
    if not isinstance(chunk, dict):
        dump = getattr(chunk, "model_dump", None)
        if dump is None:
            return False
        chunk = dump(exclude_none=True)
    return chunk.get("type") in {"message_stop", "response.completed"} or any(
        choice.get("finish_reason") is not None for choice in chunk.get("choices", [])
    )


async def admission_failure(error, request_data):
    from warp_egress.callback import warp_egress_callback

    from plugins.runtime_policy import failure_class
    from plugins.runtime_resilience import runtime_resilience_callback

    for name, callback in (("runtime", runtime_resilience_callback), ("egress", warp_egress_callback)):
        try:
            await callback.async_post_call_failure_deployment_hook(
                request_data, error, request_data.get("call_type", "acompletion")
            )
        except Exception as observation_error:
            logging.getLogger("gateway.stream_admission").warning(
                "admission_failure_observation_failed observer=%s type=%s", name, type(observation_error).__name__
            )
    category = failure_class(error)
    if category not in {"provider_network", "egress_transport_error"}:
        return error
    import litellm

    recovery = litellm.APIConnectionError(
        message="Verified proxy path rejected or disconnected [egress_network_unavailable]",
        model=str(request_data.get("model", "gateway-stream")),
        llm_provider="egress_transport",
    )
    recovery.original_exception = error
    recovery._applypilot_error_code = (
        "egress_provider_network_unavailable" if category == "provider_network" else "egress_transport_unavailable"
    )
    return recovery


async def admit_stream(response, request_data):
    if (
        not request_data.get("stream")
        or not hasattr(response, "__aiter__")
        or getattr(response, "_applypilot_admission_primed", False)
    ):
        return response
    from warp_egress.callback import _enabled
    from warp_egress.context import current_egress
    from warp_egress.stream import stream_lease
    from warp_egress.transport_patch import MissingEgressContext

    from plugins.request_contract import output_format

    metadata = request_data.get("metadata") or request_data.get("litellm_metadata") or {}
    atomic_turn = bool(
        request_data.get("tools")
        or request_data.get("functions")
        or output_format(request_data)
        or metadata.get("output_enforcement") in {"local_validate", "visible_text"}
    )
    terminal = False
    source = guarded_stream(response)
    buffered = []
    token = None
    try:
        lease = stream_lease(request_data)
        if _enabled() and lease is None:
            raise MissingEgressContext("Stream admission requires its verified deployment lease")
        token = current_egress.set(lease)
        while True:
            try:
                chunk = await source.__anext__()
            except StopAsyncIteration:
                break
            buffered.append(chunk)
            terminal = terminal or _terminal(chunk)
            if not atomic_turn and not _prelude(chunk):
                break
        if atomic_turn and not terminal:
            import litellm

            raise litellm.InternalServerError(
                message="Upstream turn ended without a terminal event [tool_stream_missing_terminal]",
                model=str(request_data.get("model", "gateway-stream")),
                llm_provider="gateway_stream",
            )
    except BaseException as error:
        await close_stream(source)
        await close_stream(response)
        if isinstance(error, Exception):
            recovery = await admission_failure(error, request_data)
            if recovery is not error:
                raise recovery from error
        raise
    finally:
        if token is not None:
            current_egress.reset(token)

    async def admitted():
        try:
            for chunk in buffered:
                yield chunk
            buffered.clear()
            async for chunk in source:
                yield chunk
        finally:
            buffered.clear()
            await close_stream(source)

    iterator = admitted()

    async def close():
        await close_stream(iterator)
        await close_stream(source)
        await close_stream(response)

    wrapped = delegate_stream(response, iterator, close)
    wrapped._applypilot_admission_primed = True
    return wrapped
