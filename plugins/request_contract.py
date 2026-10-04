"""Protocol-neutral input compatibility and hard output contracts."""
from copy import deepcopy

def output_format(data):
    """OpenAI chat, Anthropic current/legacy, and Responses JSON contracts."""
    if not isinstance(data, dict):
        return {}
    candidates = [data.get("response_format")]
    output = data.get("output_config")
    if isinstance(output, dict):
        candidates.append(output.get("format"))
    candidates.append(data.get("output_format"))
    text = data.get("text")
    if isinstance(text, dict):
        candidates.append(text.get("format"))
    # Adapters can move the payload; preserved metadata may only ADD a contract.
    for name in ("metadata", "litellm_metadata"):
        metadata = data.get(name)
        if isinstance(metadata, dict):
            candidates.append(metadata.get("_applypilot_output_contract"))
    formats = [item for item in candidates if isinstance(item, dict) and
               item.get("type") in {"json_schema", "json_object"}]
    strict = [item for item in formats if item["type"] == "json_schema"]
    # Do not let an innocuous response_format=json_object weaken an inherited
    # schema. Conflicting *schemas* are refused, not silently reconciled.
    if strict:
        normalized = []
        for item in strict:
            block = item.get("json_schema")
            block = block if isinstance(block, dict) else item
            schema = block.get("schema", block.get("json_schema"))
            normalized.append({"type": "json_schema", "json_schema": {
                "name": block.get("name", "applypilot_output"),
                "strict": block.get("strict", True), "schema": deepcopy(schema)}})
        if any(item["json_schema"]["schema"] != normalized[0]["json_schema"]["schema"] for item in normalized[1:]):
            raise ValueError("Conflicting structured output schemas")
        return normalized[0]
    return deepcopy(formats[0]) if formats else {}


def schema_requested(data):
    rf = output_format(data)
    if rf.get("type") != "json_schema":
        return None
    schema = rf["json_schema"].get("schema")
    return schema if isinstance(schema, (dict, bool)) else None


def tool_schema_uses_union_types(data):
    """Detect JSON Schema ``type`` arrays without rewriting the tool contract.

    OpenAI nests schemas under ``function.parameters`` (or uses the legacy
    top-level ``functions`` list); Anthropic uses ``input_schema``. Responses
    tools may also put ``parameters`` directly on the tool object. Only those
    schema roots are inspected, so ordinary tool metadata arrays do not become
    false capability requirements.
    """
    if not isinstance(data, dict):
        return False
    root = data.get("request_data") if isinstance(data.get("request_data"), dict) else data
    tools = root.get("tools")
    if not isinstance(tools, list):
        tools = []
    functions = root.get("functions")
    if isinstance(functions, list):
        tools = [*tools, *functions]

    def schemas(tool):
        if not isinstance(tool, dict):
            return
        function = tool.get("function")
        if isinstance(function, dict) and isinstance(function.get("parameters"), (dict, bool)):
            yield function["parameters"]
        for key in ("input_schema", "parameters"):
            if isinstance(tool.get(key), (dict, bool)):
                yield tool[key]

    def has_type_array(schema):
        pending = [schema]
        while pending:
            value = pending.pop()
            if not isinstance(value, dict):
                continue
            if isinstance(value.get("type"), list):
                return True
            for key in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
                children = value.get(key)
                if isinstance(children, dict):
                    pending.extend(children.values())
            for key in (
                "items", "additionalItems", "contains", "additionalProperties",
                "unevaluatedItems", "unevaluatedProperties", "propertyNames",
                "contentSchema", "if", "then", "else", "not",
            ):
                child = value.get(key)
                if isinstance(child, dict):
                    pending.append(child)
                elif isinstance(child, list):
                    pending.extend(item for item in child if isinstance(item, dict))
            for key in ("prefixItems", "allOf", "anyOf", "oneOf"):
                children = value.get(key)
                if isinstance(children, list):
                    pending.extend(item for item in children if isinstance(item, dict))
        return False

    return any(has_type_array(schema) for tool in tools for schema in schemas(tool))


class InputContractError(ValueError):
    """Deterministic request incompatibility; retrying identical input cannot help."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self._applypilot_error_code = code
        self._applypilot_pre_transmission = True


def validate_tool_history(data):
    """Reject malformed call history before routing; never invent calls or names."""
    import json
    root = data.get("request_data") if isinstance(data.get("request_data"), dict) else data
    pending_calls = set()
    result_ids = set()
    messages = root.get("messages") or root.get("input") or []
    if not isinstance(messages, list):
        return
    for message in messages:
        if not isinstance(message, dict):
            continue
        assistant = message.get("role") == "assistant"
        if assistant and pending_calls:
            raise InputContractError("tool_history_unanswered_calls", "A new assistant turn starts before all tool calls have results")
        blocks = [message]
        if isinstance(message.get("content"), list):
            blocks.extend(block for block in message["content"] if isinstance(block, dict))
        if assistant:
            blocks.extend(call for call in message.get("tool_calls") or [] if isinstance(call, dict))
        for block in blocks:
            kind = block.get("type")
            function = block.get("function")
            is_call = (assistant and (kind == "tool_use" or isinstance(function, dict))) or (block is message and kind == "function_call")
            if is_call:
                name = function.get("name") if isinstance(function, dict) else block.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise InputContractError("tool_history_empty_name", "Tool history contains a call without a tool name; restore or regenerate the affected turn")
                arguments = function.get("arguments", "{}") if isinstance(function, dict) else block.get("arguments", block.get("input", {}))
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (ValueError, TypeError):
                        raise InputContractError("tool_history_invalid_arguments", "Tool history contains invalid JSON arguments; restore or regenerate the affected turn") from None
                if not isinstance(arguments, dict):
                    raise InputContractError("tool_history_invalid_arguments", "Tool arguments must be a JSON object")
                call_id = block.get("call_id") or block.get("id")
                if not isinstance(call_id, str) or not call_id:
                    raise InputContractError("tool_history_missing_id", "Tool history contains a call without its original ID")
                if call_id in pending_calls or call_id in result_ids:
                    raise InputContractError("tool_history_duplicate_id", "Tool history reuses a call ID")
                pending_calls.add(call_id)
            is_result = (message.get("role") == "user" and kind == "tool_result") or (block is message and (kind == "function_call_output" or message.get("role") == "tool"))
            if is_result:
                call_id = block.get("tool_use_id") or block.get("tool_call_id") or block.get("call_id")
                if call_id in result_ids:
                    raise InputContractError("tool_history_duplicate_result", "Tool history contains more than one result for a call")
                if not root.get("previous_response_id") and call_id not in pending_calls:
                    raise InputContractError("tool_history_unmatched_result", "Tool result has no preceding call with the same ID; restore the original conversation turn")
                pending_calls.discard(call_id)
                result_ids.add(call_id)
    if pending_calls:
        raise InputContractError("tool_history_unanswered_calls", "Tool history ends before all calls have results")


def _input_blocks(data):
    """Visit message/input blocks, including nested tool results; skip tool arguments."""
    root = data.get("request_data") if isinstance(data.get("request_data"), dict) else data
    pending = [root.get("messages"), root.get("input"), root.get("system")]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, dict):
            yield value
            for key in ("content", "parts", "reasoning_details", "thinking_blocks", "tool_calls",
                        "provider_specific_fields", "extra_content", "google", "function"):
                child = value.get(key)
                if isinstance(child, (dict, list)):
                    pending.append(child)


def block_mime(block):
    """MIME takes precedence over a lossy adapter's image_url label."""
    candidates = [block]
    for key in ("source", "image_url", "file", "input_file", "inline_data", "inlineData"):
        if isinstance(block.get(key), dict):
            candidates.append(block[key])
    # A data URI is the wire payload's MIME; stale image annotations cannot
    # override application/pdf retained by the protocol adapter.
    for value in candidates:
        for key in ("url", "file_data", "data", "image_url"):
            url = value.get(key)
            if isinstance(url, str) and url.lower().startswith("data:"):
                return url[5:].split(";", 1)[0].split(",", 1)[0].strip().lower()
    for value in candidates:
        for key in ("media_type", "mime_type", "mimeType", "mime"):
            mime = value.get(key)
            if isinstance(mime, str) and "/" in mime:
                return mime.split(";", 1)[0].strip().lower()
    return None


def media_requirements(data):
    vision, files, mimes = False, False, set()
    for block in _input_blocks(data):
        kind, mime = block.get("type"), block_mime(block)
        image = kind in {"image", "image_url", "input_image"} or "image_url" in block
        file = kind in {"file", "document", "input_file", "file_path", "notebook"} or "file" in block or "input_file" in block
        if image and mime and not mime.startswith("image/"):
            file, image = True, False
        vision = vision or image
        files = files or file
        if file and mime:
            mimes.add(mime)
    return vision, files, tuple(sorted(mimes))


def normalize_input_contract(data):
    """Restore non-image data URLs to file blocks without altering their bytes.

    Anthropic document blocks stay native until an adapter converts them.
    Reapplying this at the physical boundary repairs the pinned adapter's
    document -> image_url conversion before a provider-specific transform.
    """
    validate_tool_history(data)
    for block in _input_blocks(data):
        if block.get("type") not in {"image", "image_url", "input_image"} and "image_url" not in block:
            continue
        mime = block_mime(block)
        if not mime or mime.startswith("image/"):
            continue
        if block.get("type") == "image" and isinstance(block.get("source"), dict):
            block["type"] = "document"
            continue
        source = block.get("image_url")
        url = source.get("url") if isinstance(source, dict) else source
        if url is None:
            url = block.get("image_url") or block.get("url")
        if not isinstance(url, str) or not url.startswith("data:"):
            raise InputContractError("input_file_encoding_unsupported", "Non-image input requires an explicit document/file representation")
        filename = "attachment.pdf" if mime == "application/pdf" else "attachment"
        # The full original data URI retains MIME and payload byte-for-byte.
        cache_control = block.get("cache_control")
        block.clear()
        block.update(type="file", file={"file_data": url, "filename": filename})
        if cache_control is not None:
            block["cache_control"] = cache_control
    recover_invalid_signatures(data)
    return data


_REASONING_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning", "reasoning.text",
                              "reasoning.encrypted", "reasoning.signature", "signature_delta"})


def _signature_fields(data):
    for block in _input_blocks(data):
        kind = block.get("type")
        fmt = str(block.get("format") or "").lower()
        declared = any(name in fmt for name in ("gemini", "google", "anthropic", "claude", "openai"))
        keys = ["thought_signature", "thoughtSignature"]
        # A user's ordinary 'signature' field is application data. Only known
        # reasoning envelopes or declared provider formats make it metadata.
        if kind in _REASONING_TYPES or declared:
            keys.append("signature")
        if kind == "reasoning.encrypted":
            keys.append("data")
        for key in keys:
            if key not in block or block[key] in (None, ""):
                continue
            origin = ("gemini" if key in {"thought_signature", "thoughtSignature"} or "gemini" in fmt or "google" in fmt
                      else "anthropic" if "anthropic" in fmt or "claude" in fmt else None)
            yield block, key, block[key], origin


def _signature_valid(value):
    import base64
    import binascii
    if not isinstance(value, str):
        return False
    try:
        raw = value.encode("ascii")
        if not raw or len(raw) % 4:
            return False
        base64.b64decode(raw, altchars=b"-_", validate=True)
        return True
    except (UnicodeError, ValueError, binascii.Error):
        return False


def _embedded_signature_origins(data):
    origins = set()
    for block in _input_blocks(data):
        # Never rewrite a call ID without a verified call/result mapping.
        if block.get("type") not in {"tool_use", "tool_result", "function", "function_call", "function_call_output"} and not block.get("tool_call_id"):
            continue
        for key in ("id", "call_id", "tool_call_id", "tool_use_id"):
            value = block.get(key)
            if not isinstance(value, str) or "__thought__" not in value:
                continue
            signature = value.split("__thought__", 1)[1]
            if not _signature_valid(signature):
                raise InputContractError("reasoning_signature_embedded_id_invalid",
                    "Malformed signature is embedded in a tool ID; restore the matching original tool-call/result IDs before retrying")
            origins.add("gemini")
    return origins


def recover_invalid_signatures(data):
    """Remove malformed reasoning only; retain calls/results and valid signatures.

    The resulting unsigned transcript cannot go back to a Google signed-history
    route. No tool is re-executed, and no signature or tool ID is synthesized.
    """
    embedded = _embedded_signature_origins(data)
    fields = list(_signature_fields(data))
    invalid = [field for field in fields if not _signature_valid(field[2])]
    if not invalid:
        return
    valid_google = "gemini" in embedded or any(origin == "gemini" and _signature_valid(value)
                                             for _, _, value, origin in fields)
    if valid_google:
        raise InputContractError("reasoning_signature_recovery_conflict",
            "Malformed reasoning cannot be removed while preserving Google-signed history on a compatible route; restore the original affected turn")
    remove_blocks = {id(block) for block, _, _, _ in invalid if block.get("type") in _REASONING_TYPES}
    # Never discard a valid signature co-located with an invalid field.
    if any(id(block) in remove_blocks and _signature_valid(value) for block, _, value, _ in fields):
        raise InputContractError("reasoning_signature_recovery_conflict", "One reasoning block mixes valid and invalid signatures; restore that original block")
    root = data.get("request_data") if isinstance(data.get("request_data"), dict) else data
    for message in root.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, list) and content and all(id(block) in remove_blocks for block in content) and not message.get("tool_calls") and not message.get("function_call"):
            raise InputContractError("reasoning_signature_recovery_empty_turn", "Malformed thinking is the entire assistant turn; regenerate that turn before retrying")
    for block, key, _, _ in invalid:
        if id(block) not in remove_blocks:
            block.pop(key, None)
    # Responses can put reasoning items directly in input beside function calls.
    if isinstance(root.get("input"), list):
        root["input"] = [item for item in root["input"] if id(item) not in remove_blocks]
    # Remove only the invalid reasoning objects from known block lists.
    for container in _input_blocks(root):
        for key in ("content", "parts", "reasoning_details", "thinking_blocks"):
            child = container.get(key)
            if isinstance(child, list):
                remaining = [item for item in child if id(item) not in remove_blocks]
                container[key] = None if key == "content" and not remaining and container.get("tool_calls") else remaining
    if any(not _signature_valid(value) for _, _, value, _ in _signature_fields(root)):
        raise InputContractError("reasoning_signature_recovery_shape_unsupported", "Malformed reasoning has an unsupported envelope; restore the original affected block")
    for name in ("metadata", "litellm_metadata"):
        metadata = root.get(name)
        if not isinstance(metadata, dict):
            metadata = root[name] = {}
        profile = metadata.get("request_profile")
        if not isinstance(profile, dict):
            profile = metadata["request_profile"] = {}
        profile["requires_unsigned_reasoning"] = True
        metadata["_applypilot_signature_recovery"] = {"reason_code": "reasoning_signature_removed",
            "removed_fields": len(invalid), "excluded_provider_family": "gemini"}


def signature_origins(data):
    """Validate known reasoning fields without touching ordinary content payloads."""
    origins = _embedded_signature_origins(data)
    for _, _, value, origin in _signature_fields(data):
        if not _signature_valid(value):
            raise InputContractError("reasoning_signature_invalid", "Malformed reasoning signature; recover the unsigned transcript or restore the original turn")
        if origin:
            origins.add(origin)
    if len(origins) > 1:
        raise InputContractError("reasoning_signature_provider_conflict", "Signed reasoning from incompatible providers cannot share a request")
    return tuple(sorted(origins))


def signature_compatible(profile, origins):
    if not origins:
        return True
    model = str(profile.get("inventory_model_id") or "").lower()
    provider = str(profile.get("provider") or "").lower()
    if origins == ("gemini",) or list(origins) == ["gemini"]:
        return provider in {"gemini", "vertex_ai", "vertex_ai_beta"} or "gemini" in model
    if origins == ("anthropic",) or list(origins) == ["anthropic"]:
        return provider == "anthropic" or "claude" in model
    return False
