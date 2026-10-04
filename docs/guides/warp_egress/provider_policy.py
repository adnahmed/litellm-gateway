"""Provider-specific egress capabilities, owned by the egress control plane.

Country evidence is tied to the observed public exit and its verification TTL.
A permitted country is necessary where configured, never proof of provider or
account access. Explicit account enforcement is not an exit-rotation signal.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any


def provider_for_request(data: dict[str, Any], slot: str | None = None) -> str:
    llp = data.get("litellm_params") or {}
    for parent in (data, llp):
        if not isinstance(parent, dict):
            continue
        for info in (parent.get("model_info"), parent.get("metadata"), parent):
            if isinstance(info, dict):
                value = info.get("quota_provider") or info.get("provider")
                if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                    return _provider_name(value)
    if slot and re.fullmatch(r"[A-Za-z0-9_]+", slot):
        return _provider_name(slot.split("_", 1)[0])
    for parent in (llp, data):
        if isinstance(parent, dict):
            model = str(parent.get("model") or "")
            prefix = parent.get("custom_llm_provider") or (model.split("/", 1)[0] if "/" in model else "")
            if prefix and re.fullmatch(r"[a-zA-Z0-9_-]+", str(prefix)):
                return _provider_name(str(prefix))
    return "unknown"


def _provider_name(value: str) -> str:
    name = value.lower().replace("-", "_")
    return "vercel" if name == "vercel_ai_gateway" else value.lower()


@lru_cache(maxsize=1)
def policies() -> dict:
    path = Path(os.getenv("EGRESS_PROVIDER_POLICY_FILE") or Path(__file__).with_name("provider_regions.json"))
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("version") != 1 or not isinstance(value.get("providers"), dict):
        raise ValueError("invalid egress provider capability policy")
    result = {}
    for provider, policy in value["providers"].items():
        if not re.fullmatch(r"[a-z0-9_-]+", provider) or not isinstance(policy, dict):
            raise ValueError("invalid provider capability entry")
        countries = policy.get("countries")
        if policy.get("countries_file"):
            # Policy files are local administrator configuration, not provider data.
            country_path = Path(os.getenv("GEMINI_REGION_POLICY_FILE")) if provider == "gemini" and os.getenv("GEMINI_REGION_POLICY_FILE") else path.parent / policy["countries_file"]
            rows = json.loads(country_path.read_text(encoding="utf-8"))["countries"]
            countries = [row["code"] if isinstance(row, dict) else row for row in rows]
        if countries is not None:
            if not isinstance(countries, list) or not countries or any(
                not isinstance(c, str) or re.fullmatch(r"[A-Z]{2}", c) is None for c in countries
            ):
                raise ValueError(f"invalid positive country policy for {provider}")
            countries = frozenset(countries)
        provider = _provider_name(provider)
        if provider in result:
            raise ValueError(f"duplicate provider capability policy for {provider}")
        result[provider] = countries
    return result


def required_countries(provider: str) -> frozenset[str] | None:
    return policies().get(_provider_name(provider))


def denied_exit_key(prefix: str, exit_ip: str, provider: str = "gemini") -> str:
    provider = _provider_name(provider)
    digest = hashlib.sha256(exit_ip.encode()).hexdigest()
    # Preserve existing Gemini rejections across an additive upgrade.
    if provider == "gemini":
        return prefix + ":gemini_region_denied:" + digest
    return prefix + ":provider_exit_denied:" + hashlib.sha256(provider.encode()).hexdigest()[:16] + ":" + digest


def credential_hold_key(prefix: str, credential: str) -> str:
    return prefix + ":credential_health:" + hashlib.sha256(credential.encode()).hexdigest()
