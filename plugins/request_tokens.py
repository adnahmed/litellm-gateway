"""Local request-size estimates without tokenizing encoded media or fetching URLs."""
from __future__ import annotations

import base64
from contextvars import ContextVar
import hashlib
from io import BytesIO
import json
import math
import struct

from plugins.request_contract import block_mime


def _payload(block):
    containers = [block]
    containers.extend(block[key] for key in ("source", "image_url", "file", "input_file", "inline_data", "inlineData")
                      if isinstance(block.get(key), dict))
    for value in containers:
        for key in ("url", "file_data", "data", "image_url"):
            encoded = value.get(key)
            if not isinstance(encoded, str):
                continue
            if encoded.startswith("data:"):
                header, separator, encoded = encoded.partition(",")
                if not separator or ";base64" not in header.lower():
                    continue
            elif key not in {"data", "file_data"} or value.get("type") not in {None, "base64"}:
                continue
            if len(encoded) > 64 * 1024 * 1024:
                return None
            try:
                return base64.b64decode(encoded, validate=True)
            except (ValueError, UnicodeError):
                continue
    return None


def _image_size(data):
    if not data:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:6] in {b"GIF87a", b"GIF89a"} and len(data) >= 10:
        return struct.unpack("<HH", data[6:10])
    if data.startswith(b"\xff\xd8"):
        offset = 2
        while offset + 4 <= len(data):
            if data[offset] != 255:
                break
            while offset < len(data) and data[offset] == 255:
                offset += 1
            if offset >= len(data):
                break
            marker = data[offset]
            offset += 1
            if marker in {0xD8, 0xD9, 0xDA}:
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD7:
                continue
            if offset + 2 > len(data):
                break
            length = int.from_bytes(data[offset:offset + 2], "big")
            if length < 2 or offset + length > len(data):
                break
            if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF} and length >= 7:
                height, width = struct.unpack(">HH", data[offset + 3:offset + 7])
                return width, height
            offset += length
    if data[:4] == b"RIFF" and data[8:16] == b"WEBPVP8X" and len(data) >= 30:
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    return None


def _media(block):
    source = block.get("source")
    if isinstance(source, dict) and source.get("type") == "text" and isinstance(source.get("data"), str):
        return {"document_text": source["data"]}, 0
    mime = block_mime(block)
    kind = block.get("type")
    image = (mime or "").startswith("image/") or (
        mime is None and (kind in {"image", "image_url", "input_image"} or "image_url" in block))
    data = _payload(block)
    if image:
        dimensions = _image_size(data)
        if dimensions and min(dimensions) > 0:
            width, height = dimensions
            # A conservative pixel/patch allowance; provider usage settles the reservation.
            return {}, max(1024, math.ceil(width / 32) * math.ceil(height / 32) * 2)
        return {}, 4096
    if mime == "application/pdf" and data:
        try:
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(data), strict=False)
            pages = list(reader.pages)
            text = "\n".join(page.extract_text() or "" for page in pages)
            return {"document_text": text}, max(1, len(pages)) * 4096
        except Exception:
            # Opaque documents keep a conservative byte allowance, never a base64 token count.
            return {}, max(8192, len(data))
    if mime and mime.startswith("text/") and data:
        return {"document_text": data.decode("utf-8", errors="replace")}, 0
    return {}, max(8192, len(data) if data else 0)


def _project_content(value):
    if isinstance(value, list):
        result, media_tokens = [], 0
        for item in value:
            projected, count = _project_content(item)
            result.append(projected)
            media_tokens += count
        return result, media_tokens
    if not isinstance(value, dict):
        return value, 0
    if value.get("type") in {"image", "image_url", "input_image", "document", "file", "input_file"} or any(
            key in value for key in ("image_url", "inline_data", "inlineData")):
        return _media(value)
    result, media_tokens = dict(value), 0
    for key in ("content", "parts", "output"):
        if isinstance(value.get(key), (dict, list)):
            result[key], count = _project_content(value[key])
            media_tokens += count
    return result, media_tokens


_estimate_cache = ContextVar("gateway_input_estimate_cache", default=None)


def begin_request_cache():
    return _estimate_cache.set({})


def end_request_cache(token):
    _estimate_cache.reset(token)


class TokenizerUnavailableError(RuntimeError):
    """Infrastructure failure; never pretend byte length is a token count."""


def clamp_fallback_depth(value, configured=1):
    """Native one-hop depth; caller/config zero still disables fallback."""
    if value is None:
        value = configured
    if type(value) is not int or value < 0:
        raise ValueError("max_fallbacks must be a non-negative integer")
    return min(value, configured, 1)


def input_tokens(request):
    projected, media_tokens = {}, 0
    for key in ("messages", "input", "system", "instructions", "prompt"):
        projected[key], count = _project_content(request.get(key))
        media_tokens += count
    for key in ("tools", "functions", "response_format", "output_config", "text"):
        if key in request:
            projected[key] = request[key]
    text = json.dumps(projected, ensure_ascii=False, default=str)
    encoded = text.encode("utf-8")
    cache = _estimate_cache.get()
    fingerprint = (hashlib.sha256(encoded).digest(), media_tokens)
    if cache is not None and fingerprint in cache:
        return cache[fingerprint]
    try:
        import litellm
        encoding = getattr(litellm, "encoding", None)
        if encoding is None:
            raise RuntimeError("LiteLLM did not expose its tokenizer")
        prompt = math.ceil(len(encoding.encode(text, disallowed_special=())) * 1.1)
    except Exception as exc:
        raise TokenizerUnavailableError(
            "Local tokenizer is unavailable. Rebuild/redeploy the cached-tokenizer images; "
            "the gateway will not misclassify UTF-8 byte length as a context-window overflow."
        ) from exc
    result = prompt + media_tokens + 64
    if cache is not None:
        if len(cache) >= 4:
            cache.clear()
        cache[fingerprint] = result
    return result
