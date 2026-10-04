from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any


def credential_slot_from_request(data: dict[str, Any], lane_credentials: dict[str, str] | None = None) -> str | None:
    """Resolve the exact credential slot selected by LiteLLM, from request metadata.

    The primary identity comes from ``quota_credential`` / ``credential_slot`` /
    ``quota_lane`` carried in the request metadata/model info. If those are absent,
    ``lane_credentials`` (an optional ``{lane -> slot}`` map) can resolve a model/lane
    name to a slot. With no metadata and no map, returns ``None``.
    """
    lane_credentials = lane_credentials or {}
    def lookup(container: Any) -> str | None:
        if not isinstance(container, dict):
            return None
        for key in ("quota_credential", "credential_slot"):
            value = container.get(key)
            if isinstance(value, str) and value:
                return value
        return None

    llp = data.get("litellm_params") or {}
    candidates = [
        lookup(data.get("model_info")),
        lookup((llp.get("model_info") if isinstance(llp, dict) else None)),
        lookup((llp.get("metadata") if isinstance(llp, dict) else None)),
        lookup(data.get("metadata")),
    ]
    for value in candidates:
        if value:
            return value

    lane_candidates: list[str] = []
    for container in (data, llp if isinstance(llp, dict) else {}, data.get("metadata") or {}, data.get("model_info") or {}):
        if not isinstance(container, dict):
            continue
        for key in ("quota_lane", "model"):
            value = container.get(key)
            if isinstance(value, str) and value and value not in lane_candidates:
                lane_candidates.append(value)
        metadata = container.get("metadata")
        if isinstance(metadata, dict):
            value = metadata.get("quota_lane")
            if isinstance(value, str) and value and value not in lane_candidates:
                lane_candidates.append(value)

    for lane in lane_candidates:
        slot = lane_credentials.get(lane)
        if slot:
            return slot
    return None


def credential_id(credential_slot: str, secret: str | None = None) -> str:
    """Return a stable opaque ID for a generated credential slot.

    The slot name itself is not the provider secret, but HMAC keeps even environment-slot
    names out of Redis/admin APIs and makes the identifier deployment-local.
    """
    key = (secret or os.getenv("WARP_EGRESS_FINGERPRINT_SECRET") or "").encode()
    if not key:
        raise RuntimeError("WARP_EGRESS_FINGERPRINT_SECRET is required when WARP egress is enabled")
    digest = hmac.new(key, credential_slot.encode(), hashlib.sha256).hexdigest()
    return f"cred_{digest}"


def short_credential_id(value: str) -> str:
    return value[:17] if len(value) > 17 else value
