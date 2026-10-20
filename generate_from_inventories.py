#!/usr/bin/env python3
"""Generate the LiteLLM agent fabric from the provider inventories.

principles
-------------
* Provider JSON is the source of truth for model availability, capabilities, routes,
  context/output limits, access class, quota/reset semantics and pricing.
* gemini/gemini_lane_config.json remains a human/operator routing policy input.
* Repeated credentials are independent accounts/orgs/projects AND independent network/IP
  scope per the user's explicit topology rule. No generated quota/cooldown pool crosses keys.
* LiteLLM stable v1.98.x features are targeted: Auto Router v2 + Routing Plugins +
  per-deployment callbacks + exact Redis cache. No adaptive+plugins combination.
* Derived capacity is used only as a *routing scarcity hint*, never promoted to a hard quota.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "providers"))
from common.custom import resolve as resolve_custom

INVENTORY_FILES = {
    "agnes": "agnes_free_models.json",
    "cloudflare": "cloudflare_workers_ai_free_models.json",
    "gemini": "gemini_free_tier_limits.json",
    "groq": "groq_free_models.json",
    "kilo": "kilo_gateway_free_models.json",
    "mistral": "mistral_free_mode_models.json",
    "nvidia": "nvidia_build_free_models.json",
    "opencode": "opencode_zen_free_models.json",
    "openrouter": "openrouter_free_models.json",
    "openxlab": "openxlab_intern_models.json",
    "orcarouter": "orcarouter_free_models.json",
    "poolside": "poolside_free_models.json",
    "requesty": "requesty_free_models.json",
    "sensenova": "sensenova_token_plan_models.json",
    "siliconflow": "siliconflow_free_models.json",
    "zai": "zai_free_models.json",
}

SINGLE_KEY_ENV = {
    "zai": "ZAI_API_KEY",
    "agnes": "AGNES_API_KEY",
    "groq": "GROQ_API_KEY",
    "sensenova": "SENSENOVA_API_KEY",
    "orcarouter": "ORCAROUTER_API_KEY",
    "requesty": "REQUESTY_API_KEY",
    "poolside": "POOLSIDE_API_KEY",
    "kilo": "KILO_API_KEY",
    "cloudflare": "CLOUDFLARE_API_TOKEN",
    "mistral": "MISTRAL_API_KEY",
    "openxlab": "OPENXLAB_INTERN_API_KEY",
    "nvidia": "NVIDIA_NIM_API_KEY",
    "siliconflow": "SILICONFLOW_API_KEY",
}

# Capability tiers are also degradation bands. Lower base = preferred before degrading.
GROUP_BASE_PRIORITY = {
    "agent-long-context": 0,
    "agent-vision": 50,
    "agent-reasoning": 100,
    "agent-code": 200,
    "agent-general": 300,
    "agent-fast": 400,
    "agent-local-json-fast": 400,
    "agent-local-json": 300,
    # Structured-output alias for the fast pool: a higher priority than agent-fast
    # so it keeps the best fast lanes, but gated to structured-capable models only.
    "agent-structured-fast": 390,
    # Structured-output middle tier: gated to structured-capable models and sits
    # between the fast and reasoning structured aliases. It is the default
    # destination for a general/unspecialized structured request (measurements,
    # general schema-constrained calls) — enough headroom for non-trivial
    # structured output without spending reasoning capacity.
    "agent-structured": 350,
    # Structured-output alias for the reasoning pool: gated to models that are
    # BOTH reasoning-capable AND structured-capable, so schema-constrained calls
    # that still need deep reasoning never lose response_format.
    "agent-structured-reasoning": 90,
    # Browser is a dedicated tool-stability surface and must beat its own
    # reasoning/general/fast degradation lanes when the browser alias is called.
    "browser": 25,
    "agent-opportunistic": 900,
}

PUBLIC_GROUPS = [
    "agent-fast",
    "agent-general",
    "agent-code",
    "agent-reasoning",
    "agent-long-context",
    "agent-vision",
    "browser",
    "agent-opportunistic",
    "agent-structured-fast",
    "agent-structured",
    "agent-structured-reasoning",
    "agent-local-json-fast",
    "agent-local-json",
]

# Structured-output capability aliases. These are optional surfaces (the build
# skips them when no structured-capable lanes resolve) that gate their lanes to
# models which genuinely honor response_format, and must NEVER degrade sideways
# into a non-structured lane. All three are served with drop_params=False so an
# unserveable schema throws and falls through rather than being silently dropped.
_STRUCTURED_ALIASES = {
    "agent-structured-fast",
    "agent-structured",
    "agent-structured-reasoning",
}

ACCESS_PENALTY = {
    "zero_cost": 0,
    "account_confirmed_free": 0,
    "temporary_preview": 3,
    "included_credit": 6,
    "trial": 0,  # trial is isolated in agent-opportunistic; no need to punish within it
}


@dataclass
class ModelProfile:
    provider: str
    model_id: str
    route: str | None
    api_base: str | None
    api_key_env_hint: str | None
    access_class: str
    chat: bool
    tools: bool | None
    tool_choice: bool | None
    structured: bool | None
    reasoning: bool | None
    vision: bool | None
    file_input: bool | None
    video_input: bool | None
    streaming: bool | None
    coding: bool
    context_tokens: int | None
    max_output_tokens: int | None
    active: bool
    available: bool
    expiration_date: str | None = None
    source_verified_on: str | None = None
    source_last_refresh_utc: str | None = None
    operator_priority: int | None = None
    operator_timeout: int | None = None
    operator_max_parallel_requests: int | None = None
    notes: str = ""
    # Explicit per-model protocol capabilities (see select_route). These are NEVER
    # inferred from the route prefix: responses_available especially must come from
    # the provider inventory, because LiteLLM treats a bare `openai/...` route as
    # Responses-capable and would otherwise send /v1/messages to a bogus /responses.
    chat_completions_available: bool = False
    chat_completions_api_base: str | None = None
    responses_available: bool = False
    responses_api_base: str | None = None
    anthropic_messages_available: bool = False
    anthropic_messages_api_base: str | None = None
    anthropic_messages_auth_header: str | None = None
    # True when `route` names a first-class LiteLLM integration (gemini/, groq/,
    # mistral/, openrouter/, vercel_ai_gateway/, ...) rather than a generic
    # `openai/...` compatible endpoint. LiteLLM translates /v1/messages to those
    # natively without going through the Responses adapter.
    litellm_native_route: bool = False
    # Route-level output contract (schema v1.0).  When present, the generator
    # uses this for eligibility/scoring instead of the legacy boolean fields.
    # Legacy fields remain populated for backward compatibility during the
    # migration cycle.
    route_contract: dict[str, Any] | None = None
    general_text_eligible: bool = True
    text_exclusion_reason: str | None = None
    max_input_tokens: int | None = None
    native_deployment: dict[str, Any] | None = None


def text_task_exclusion(model_id: str, raw: dict[str, Any]) -> str | None:
    """Separate chat transport from a model's ability to write ordinary answers.

    Guard/classifier systems can expose chat-completions without being factual
    text generators. Prefer declared task/output modalities; use model names
    only for unambiguous dedicated model families.
    """
    tasks = []
    for key in ("task", "tasks", "model_type", "task_type", "pipeline_tag"):
        value = raw.get(key)
        if isinstance(value, dict):
            value = value.get("name") or value.get("id")
        tasks.extend(value if isinstance(value, list) else [value] if value else [])
    specialized = {
        "moderation",
        "text-classification",
        "classification",
        "embedding",
        "embeddings",
        "text-embedding",
        "feature-extraction",
        "reranking",
        "rerank",
        "text-to-speech",
        "speech-recognition",
        "automatic-speech-recognition",
        "text-to-image",
        "image-generation",
        "image-to-image",
        "audio-classification",
        "object-detection",
        "compound-agent",
        "compound-system",
    }
    if any(str(task).lower().replace("_", "-").replace(" ", "-") in specialized for task in tasks):
        return "specialized inventory task"
    modalities = raw.get("modalities") or {}
    architecture = raw.get("architecture") or {}
    outputs = raw.get("output_modalities") or (modalities.get("output") if isinstance(modalities, dict) else None)
    outputs = outputs or (architecture.get("output_modalities") if isinstance(architecture, dict) else None)
    if isinstance(outputs, str):
        outputs = [outputs]
    if isinstance(outputs, list) and outputs and not any(str(item).lower() in {"text", "json"} for item in outputs):
        return "inventory declares no text output modality"
    dedicated = r"(?:^|[/_.-])(?:llama[-_]guard|prompt[-_]guard|safeguard|content[-_]safety|moderation|embeddings?|rerank(?:er)?|whisper)(?:$|[/_.:\-])"
    if re.fullmatch(r"groq/compound(?:-mini)?", model_id, re.IGNORECASE):
        return "provider-managed compound agent, not plain text generation"
    if re.search(dedicated, model_id, re.IGNORECASE):
        return "dedicated guard/classifier/embedding/audio model family"
    return None


# --- Route-level contract predicates -------------------------------------------
# These functions read ``route_contract`` when available and fall back to legacy
# booleans for providers that have not yet emitted a contract.

GOOD_SCHEMA_SUPPORT = frozenset({"verified", "documented"})


def _json_schema_contract(p: ModelProfile) -> dict[str, Any]:
    """Return the json_schema capability dict from a route contract, or {}."""
    if not p.route_contract:
        return {}
    return p.route_contract.get("structured_output", {}).get("json_schema", {})


def supports_json_schema(p: ModelProfile) -> bool:
    """True when the route genuinely enforces json_schema output.

    Requires positive documented/verified route-level capability evidence.
    Legacy boolean flags alone do not prove native schema enforcement.
    """
    if (p.provider, p.model_id) in {
        ("openrouter", "inclusionai/ling-3.0-flash-fin:free"),
        ("poolside", "poolside/laguna-xs-2.1"),
        ("orcarouter", "deepseek/deepseek-v4-flash-free"),
    }:
        return False  # Observed schema/empty-output failures, 2026-09-07; re-probe before readmission.
    c = _json_schema_contract(p)
    if c:
        return c.get("support") in GOOD_SCHEMA_SUPPORT and c.get("enforcement") in {
            "strict",
            "constrained",
            "native_constrained",
            "provider_validated",
        }
    # An inventory-level structured=True without a route contract does not
    # establish native json_schema enforcement; fail closed for this surface.
    return False


def reasoning_fast_safe(p: ModelProfile) -> bool:
    """True when the route is verified non-reasoning or has a safe disable.

    Uses ``route_contract`` when present; falls back to legacy booleans.
    """
    r = (p.route_contract or {}).get("reasoning") or {}
    if r:
        default = r.get("default")
        minimum = r.get("minimum")
        if default in {"none", "minimal"}:
            return True
        if r.get("can_disable") is True:
            return True
        if minimum in {"none", "minimal"}:
            return True
        return False
    # Legacy fallback
    return p.reasoning is False


_FAST_TRANSFORM_GROUPS = frozenset({"agent-fast"})


def render_reasoning_disable(wire: str | None) -> dict[str, Any] | None:
    """Render the reasoning-disable wire into exact deployment params (5.3).

    Only known wires are ever emitted, and only from a route_contract that
    declares can_disable. Any other combination fails closed (None) -- a guessed
    transform must never ship. The emitted variant still has to pass a probe
    (Commit 6) before it can become a strict-surface admission.
    """
    if wire == "reasoning_effort=none":
        return {"reasoning_effort": "none"}
    if wire == "thinkingConfig.enabled=false":
        return {"generation_config": {"thinkingConfig": {"enabled": False}}}
    return None


def reasoning_transform_fingerprint(wire: str, params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({"wire": wire, "params": params}, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _structured_fast_evidence() -> dict[str, dict[str, Any]]:
    """Load probe evidence that gates the reasoning-off variant onto structured-fast (5.3).

    path: the probe's --evidence output
    """
    configured = os.getenv("STRUCTURED_FAST_REASONING_OFF_EVIDENCE")
    if not configured:
        return {}
    try:
        data = json.loads(Path(configured).read_text(encoding="utf-8"))
        return data.get("verified_fingerprints") if isinstance(data, dict) else {}
    except Exception:
        return {}


_STRUCTURED_FAST_EVIDENCE = _structured_fast_evidence()


def _structured_fast_verified(family: str, fingerprint: str) -> bool:
    entry = _STRUCTURED_FAST_EVIDENCE.get(family)
    return bool(entry) and entry.get("fingerprint") == fingerprint and entry.get("verdict") == "verified"


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _ll_route(ll: Any) -> tuple[str | None, str | None, str | None]:
    if not isinstance(ll, dict):
        return None, None, None
    return ll.get("model"), ll.get("api_base"), ll.get("api_key_env")


# Route prefixes that name a first-class LiteLLM integration. LiteLLM translates
# /v1/messages to these natively (via their real provider adapter) instead of
# treating them as a generic `openai` route that gets pushed to the Responses API.
LITELLM_NATIVE_ROUTE_PREFIXES = (
    "gemini/",
    "groq/",
    "mistral/",
    "openrouter/",
    "vercel_ai_gateway/",
    "nvidia_nim/",
    "bedrock/",
    "vertex_ai/",
    "azure/",
    "anthropic/",
    "sagemaker/",
)


def _route_prefix(route: str | None) -> str:
    if not route or "/" not in route:
        return ""
    return route.split("/", 1)[0] + "/"


def is_litellm_native_route(route: str | None) -> bool:
    return _route_prefix(route) in LITELLM_NATIVE_ROUTE_PREFIXES


def is_custom_openai_route(route: str | None) -> bool:
    # A `openai/...` route that is NOT a first-class LiteLLM integration. LiteLLM
    # sees provider=openai and may select its Responses path during /v1/messages.
    return (route or "").startswith("openai/") or _route_prefix(route) in {"openai/"}


def declare_protocols(
    route: str | None,
    api_base: str | None,
    *,
    protocol: str | None = None,
    anthropic_endpoint: str | None = None,
    anthropic_available: bool = False,
) -> dict[str, Any]:
    """Derive explicit protocol capabilities from inventory declarations.

    The cardinal rule: responses_available is NEVER inferred from an `openai/...`
    route prefix. It is only set true when the inventory explicitly says the model
    speaks the Responses protocol. chat_completions_available defaults true for any
    OpenAI-compatible `openai/...` route (that is what the route + api_base is), and
    litellm_native_route is set for first-class LiteLLM prefixes.
    """
    native = is_litellm_native_route(route)
    declared_protocol = (protocol or "").lower()
    responses = declared_protocol in {"openai_responses", "responses"}
    chat = declared_protocol != "openai_responses" and not native
    anth_ok = anthropic_available and bool(anthropic_endpoint)
    return {
        "chat_completions_available": bool(route) and chat,
        "chat_completions_api_base": api_base,
        "responses_available": responses,
        "responses_api_base": api_base if responses else None,
        "anthropic_messages_available": anth_ok,
        "anthropic_messages_api_base": (_strip_messages(anthropic_endpoint) if anth_ok else None),
        "litellm_native_route": native,
    }


def _strip_messages(endpoint: str) -> str:
    # The inventory's anthropic endpoint may be the full /v1/messages URL.
    # LiteLLM's anthropic provider appends /v1/messages to the base itself.
    # So for the OpenXLab-style endpoint "https://…/v1/messages", we must
    # strip the *entire* "/v1/messages" suffix (yielding "https://…")
    # rather than just "/messages" (which would yield "https://…/v1" and
    # produce a double /v1/v1/messages).
    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("/v1/messages"):
        return endpoint.removesuffix("/v1/messages")
    return endpoint.removesuffix("/messages")


def load_data(root: Path) -> dict[str, dict[str, Any]]:
    data = {p: json.loads((root / p / f).read_text(encoding="utf-8")) for p, f in INVENTORY_FILES.items()}
    custom, _ = resolve_custom(root)
    data.update(custom)
    return data


def _source_meta(d: dict[str, Any]) -> tuple[str | None, str | None]:
    return d.get("verified_on"), d.get("last_refresh_utc") or d.get("generated_at")


def normalize_profiles(root: Path, data: dict[str, dict[str, Any]]) -> list[ModelProfile]:
    out: list[ModelProfile] = []

    # Agnes
    d = data["agnes"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        out.append(
            ModelProfile(
                "agnes",
                mid,
                route,
                base,
                key,
                "zero_cost",
                bool(caps.get("chat")),
                _bool(caps.get("tool_calling")),
                None,
                None,
                _bool(caps.get("reasoning")),
                _bool(caps.get("vision_input")),
                None,
                None,
                _bool(caps.get("streaming")),
                "code" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                m.get("available_to_current_key") is not False and m.get("free_router_eligible") is not False,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Cloudflare. Inventory explicitly recommends the official OpenAI-compatible endpoint.
    d = data["cloudflare"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        mid = m["id"]
        task = str(m.get("task") or "").lower()
        params = set(m.get("supported_parameters") or [])
        recommended = (m.get("litellm") or {}).get("recommended") or {}
        route = recommended.get("model") or f"openai/{mid}"
        out.append(
            ModelProfile(
                "cloudflare",
                mid,
                route,
                "os.environ/CLOUDFLARE_WORKERS_AI_OPENAI_BASE",
                "CLOUDFLARE_API_TOKEN",
                "zero_cost",
                task == "text generation",
                True if "tools" in params else None,
                True if "tool_choice" in params else None,
                True if ("response_format" in params or "structured_outputs" in params) else None,
                True if ("reasoning" in params or "include_reasoning" in params) else None,
                None,
                None,
                None,
                None,
                ("code" in mid.lower() or "coder" in mid.lower()),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_completion_tokens")),
                True,
                bool(m.get("free_plan_access")),
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                notes=str(m.get("free_plan_access_reason") or ""),
                route_contract=m.get("route_contract"),
                **declare_protocols(route, "os.environ/CLOUDFLARE_WORKERS_AI_OPENAI_BASE"),
            )
        )

    # Gemini: operator lane config is a deliberate human policy layer over refreshed limits.
    d = data["gemini"]
    verified, refreshed = _source_meta(d)
    lane_cfg = json.loads((root / "gemini" / "gemini_lane_config.json").read_text(encoding="utf-8"))
    for lane in lane_cfg.get("lanes", []):
        mid = lane["model_id"]
        md = d.get("available_models", {}).get(mid) or {}
        lim = d.get("limits", {}).get(mid) or {}
        out.append(
            ModelProfile(
                "gemini",
                mid,
                f"gemini/{mid}",
                None,
                None,
                "zero_cost",
                True,
                True,
                True,
                True,
                None,
                True,
                True,
                None,
                True,
                "code" in mid.lower(),
                _int(md.get("input_token_limit")),
                _int(md.get("output_token_limit")),
                True,
                bool(lim and any(lim.get(x) for x in ("rpm", "rpd", "tpm"))),
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                operator_priority=_int(lane.get("priority")),
                operator_timeout=_int(lane.get("timeout")),
                operator_max_parallel_requests=_int(lane.get("max_parallel_requests")),
                notes=str(lane.get("notes") or lane.get("note") or "operator lane config"),
                route_contract=lane.get("route_contract"),
                **declare_protocols(f"gemini/{mid}", None),
            )
        )

    # Groq
    d = data["groq"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        out.append(
            ModelProfile(
                "groq",
                mid,
                route,
                base,
                key,
                "zero_cost",
                bool(caps.get("chat")),
                _bool(caps.get("tool_use")),
                _bool(caps.get("parallel_tool_use")),
                _bool(caps.get("json_mode")),
                _bool(caps.get("reasoning")),
                False,
                None,
                None,
                _bool(caps.get("streaming")),
                "code" in mid.lower() or "coder" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_completion_tokens")),
                m.get("active", True),
                m.get("available_to_current_key") is not False,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Kilo: concrete models only; never route kilo-auto/free as a deterministic deployment.
    d = data["kilo"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        raw = m.get("raw_models_api") or {}
        raw_top = raw.get("top_provider") or {}
        virtual = bool(m.get("virtual_model")) or mid == "kilo-auto/free"
        out.append(
            ModelProfile(
                "kilo",
                mid,
                route,
                base,
                key,
                "zero_cost",
                not virtual,
                _bool(caps.get("function_calling")),
                _bool(caps.get("tool_choice")),
                _bool(caps.get("structured_outputs")),
                _bool(caps.get("reasoning")),
                _bool(caps.get("vision")),
                None,
                None,
                True,
                "code" in mid.lower() or "coder" in mid.lower(),
                _int(m.get("context_window_tokens") or raw.get("context_length")),
                _int(m.get("max_completion_tokens") or raw_top.get("max_completion_tokens")),
                m.get("active", True),
                m.get("free") is True and not virtual,
                expiration_date=m.get("expiration_date") or raw.get("expiration_date"),
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Mistral Free plan = included monthly API credit, not permanent zero-price inference.
    d = data["mistral"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        pricing = (m.get("budget_capacity_estimates") or {}).get("pricing") or {}
        price_known = pricing.get("input_per_m") is not None and pricing.get("output_per_m") is not None
        out.append(
            ModelProfile(
                "mistral",
                mid,
                route,
                base,
                key,
                "included_credit",
                bool(caps.get("completion_chat")),
                _bool(caps.get("function_calling")),
                None,
                None,
                _bool(caps.get("reasoning")),
                _bool(caps.get("vision")),
                None,
                None,
                True,
                ("code" in mid.lower() or "codestral" in mid.lower() or bool(caps.get("completion_fim"))),
                _int(m.get("max_context_length")),
                None,
                not bool(m.get("archived")),
                m.get("available_to_key") is not False and price_known,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                notes="included-credit route selected only when token pricing is known",
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # NVIDIA Build is trial/dev/research capacity. It is isolated from strict smart-agent.
    d = data["nvidia"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        if m.get("category") != "chat_completion":
            continue
        caps = set(m.get("capabilities") or [])
        route, base, key = _ll_route(m.get("litellm"))
        mid = m.get("api_model_id") or m.get("catalog_slug")
        out.append(
            ModelProfile(
                "nvidia",
                str(mid),
                route,
                base,
                key,
                "trial",
                ("chat" in caps or bool(m.get("supports_reasoning")) or bool(m.get("supports_tool_calling"))),
                _bool(m.get("supports_tool_calling")),
                None,
                None,
                _bool(m.get("supports_reasoning")),
                "vision" in caps,
                None,
                "video_understanding" in caps,
                _bool(m.get("supports_streaming")),
                "coding" in caps or "agentic_coding" in caps,
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens_hard") or m.get("api_example_max_tokens")),
                m.get("status") == "active",
                m.get("free_endpoint") is True and (m.get("live_api") or {}).get("present") is not False,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                notes="Build free endpoint is trial/dev/research/prototyping capacity; not asserted permanent $0",
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # OpenCode Zen. Protocol-specific/manual routes remain out of automatic ChatCompletions routing.
    d = data["opencode"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        md = m.get("models_dev") or {}
        caps = md.get("capabilities") or {}
        mods = md.get("modalities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["model_id"]
        desc = str(md.get("description") or "").lower()
        ins = set(mods.get("input") or [])
        proto = m.get("protocol") or md.get("protocol")
        out.append(
            ModelProfile(
                "opencode",
                mid,
                route,
                base,
                key,
                "zero_cost",
                route is not None,
                _bool(caps.get("tool_calling")),
                None,
                _bool(caps.get("structured_output")),
                _bool(caps.get("reasoning")),
                "image" in ins,
                "file" in ins or "pdf" in ins,
                "video" in ins,
                True,
                "coding" in desc or "code" in desc or "developer" in desc,
                _int(md.get("context_window_tokens")),
                _int(md.get("max_output_tokens")),
                True,
                m.get("free") is True and m.get("available_in_live_models") is not False and route is not None,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                max_input_tokens=_int(md.get("max_input_tokens")),
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base, protocol=proto),
            )
        )

    # OpenRouter
    d = data["openrouter"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        desc = str(m.get("description") or "").lower()
        out.append(
            ModelProfile(
                "openrouter",
                mid,
                route,
                base,
                key,
                "zero_cost",
                bool(caps.get("chat_text_output")),
                _bool(caps.get("tools")),
                _bool(caps.get("tool_choice")),
                _bool(caps.get("structured_outputs")),
                _bool(caps.get("reasoning")),
                _bool(caps.get("vision")),
                _bool(caps.get("file_input")),
                _bool(caps.get("video_input")),
                _bool(caps.get("streaming")),
                "coding" in desc or "code" in mid.lower() or "coder" in mid.lower(),
                _int(m.get("context_length_tokens")),
                _int((m.get("top_provider") or {}).get("max_completion_tokens")),
                True,
                True,
                expiration_date=m.get("expiration_date"),
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # OpenXLab: latest inventory explicitly resolves this account as free. Prefer pinned IDs; exclude moving aliases.
    d = data["openxlab"]
    verified, refreshed = _source_meta(d)
    account_free = (d.get("account_billing") or {}).get("mode") == "free"
    for m in d.get("models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        billing = m.get("billing") or {}
        mods = m.get("modalities") or {}
        ins = set(mods.get("input") or [])
        anth = m.get("alternative_anthropic_compatible") or {}
        anth_available = bool(anth.get("available")) and bool(anth.get("endpoint"))
        out.append(
            ModelProfile(
                "openxlab",
                mid,
                route,
                base,
                key,
                "account_confirmed_free",
                True,
                _bool(caps.get("tools")),
                _bool(caps.get("tool_choice")),
                None,
                _bool(caps.get("thinking_mode")),
                _bool(caps.get("multimodal")) or ("image" in ins),
                None,
                None,
                _bool(caps.get("streaming")),
                "code" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                not bool(m.get("legacy")),
                account_free
                and m.get("available_to_current_key") is not False
                and billing.get("free_router_eligibility") is True
                and not bool(m.get("moving_alias")),
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                notes="account-confirmed free entitlement; pinned model preferred over moving alias",
                route_contract=m.get("route_contract"),
                **declare_protocols(
                    route,
                    base,
                    anthropic_endpoint=anth.get("endpoint"),
                    anthropic_available=anth_available,
                ),
                anthropic_messages_auth_header=anth.get("auth_header"),
            )
        )

    # OrcaRouter
    d = data["orcarouter"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        out.append(
            ModelProfile(
                "orcarouter",
                mid,
                route,
                base,
                key,
                "zero_cost",
                not bool(m.get("virtual_router")),
                _bool(caps.get("tools")),
                None,
                _bool(caps.get("structured_outputs")),
                _bool(caps.get("reasoning")),
                False,
                None,
                None,
                _bool(caps.get("streaming")),
                "code" in mid.lower() or "coder" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                m.get("available_to_current_key") is not False,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Poolside temporary zero-cost preview
    d = data["poolside"]
    verified, refreshed = _source_meta(d)
    preview_active = bool((d.get("public_preview_snapshot") or {}).get("active"))
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        out.append(
            ModelProfile(
                "poolside",
                mid,
                route,
                base,
                key,
                "temporary_preview",
                True,
                _bool(caps.get("tools")),
                None,
                _bool(caps.get("structured_output")),
                _bool(caps.get("reasoning")),
                False,
                None,
                None,
                _bool(caps.get("streaming")),
                True,
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                preview_active and m.get("available_to_current_key") is not False and m.get("free") is True,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                notes="Poolside public preview is explicitly temporary",
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Requesty: use deterministic provider-pinned endpoints only.
    d = data["requesty"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        desc = str(m.get("description") or "").lower()
        out.append(
            ModelProfile(
                "requesty",
                mid,
                route,
                base,
                key,
                "zero_cost",
                True,
                _bool(caps.get("tools")),
                _bool(caps.get("tool_choice")),
                _bool(caps.get("structured_outputs")),
                _bool(caps.get("reasoning")),
                _bool(caps.get("vision")),
                _bool(caps.get("file_input")),
                _bool(caps.get("video_input")),
                True,
                "coding" in desc or "code" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                m.get("available_to_current_key") is not False
                and m.get("free") is True
                and m.get("route_style") == "provider_pinned_endpoint",
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # SenseNova
    d = data["sensenova"]
    verified, refreshed = _source_meta(d)
    for m in d.get("models", []):
        caps = m.get("capabilities") or {}
        ll = (m.get("litellm") or {}).get("chat") or {}
        route, base, key = _ll_route(ll)
        mid = m["id"]
        mods = m.get("modalities") or {}
        ins = set(mods.get("input") or [])
        out.append(
            ModelProfile(
                "sensenova",
                mid,
                route,
                base,
                key,
                "zero_cost",
                bool(caps.get("chat_completions")),
                _bool(caps.get("tools")),
                _bool(caps.get("tool_choice")),
                _bool(caps.get("structured_outputs")),
                _bool(caps.get("reasoning_field")),
                "image" in ins,
                None,
                None,
                _bool(caps.get("streaming")),
                "code" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                bool(route) and m.get("available_to_current_key") is not False and m.get("pricing_is_zero") is True,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                operator_priority=1 if (m.get("quota") or {}).get("calls_per_5_hours") else 3,
                notes="prefer models with an explicitly documented free-plan quota over otherwise similar special/unclassified models",
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # SiliconFlow naturally contributes no chat lane when the refreshed free inventory is speech-only.
    d = data["siliconflow"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        types = {str(x).lower() for x in [*(m.get("types") or []), *(m.get("sub_types") or [])]}
        out.append(
            ModelProfile(
                "siliconflow",
                mid,
                route,
                base,
                key,
                "zero_cost",
                bool({"chat", "text"} & types),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                False,
                None,
                None,
                True,
                m.get("free") is True,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    # Z.AI general API only; Coding Plan endpoint is intentionally out of scope in the inventory.
    d = data["zai"]
    verified, refreshed = _source_meta(d)
    for m in d.get("free_models", []):
        caps = m.get("capabilities") or {}
        route, base, key = _ll_route(m.get("litellm"))
        mid = m["id"]
        mods = m.get("modalities") or {}
        ins = set(mods.get("input") or [])
        out.append(
            ModelProfile(
                "zai",
                mid,
                route,
                base,
                key,
                "zero_cost",
                True,
                _bool(caps.get("function_calling")),
                None,
                _bool(caps.get("structured_output")),
                _bool(caps.get("thinking")),
                _bool(caps.get("vision")),
                "file" in ins,
                "video" in ins,
                _bool(caps.get("streaming")),
                "code" in mid.lower(),
                _int(m.get("context_window_tokens")),
                _int(m.get("max_output_tokens")),
                True,
                m.get("free") is True,
                source_verified_on=verified,
                source_last_refresh_utc=refreshed,
                route_contract=m.get("route_contract"),
                **declare_protocols(route, base),
            )
        )

    for provider, definition in data.items():
        if not definition.get("_custom"):
            continue
        for model in definition.get("models", []):
            params, info = model["litellm_params"], model.get("model_info", {})
            route, base = params["model"], params.get("api_base")
            out.append(
                ModelProfile(
                    provider=provider,
                    model_id=model["id"],
                    route=route,
                    api_base=base,
                    api_key_env_hint=model["credential_slot"],
                    access_class=info.get("access_class", "zero_cost"),
                    chat=info.get("mode", "chat") == "chat",
                    tools=_bool(info.get("supports_function_calling")),
                    tool_choice=_bool(info.get("supports_tool_choice")),
                    structured=_bool(info.get("supports_response_schema")),
                    reasoning=_bool(info.get("supports_reasoning")),
                    vision=_bool(info.get("supports_vision")),
                    file_input=_bool(info.get("supports_pdf_input")),
                    video_input=_bool(info.get("supports_video_input")),
                    streaming=_bool(info.get("supports_streaming")),
                    coding=info.get("coding", False),
                    context_tokens=_int(info.get("max_tokens")),
                    max_output_tokens=_int(info.get("max_output_tokens")),
                    active=True,
                    available=True,
                    route_contract=info.get("route_contract"),
                    native_deployment=model,
                    **declare_protocols(route, base, protocol=info.get("physical_protocol")),
                )
            )

    for p in out:
        p.text_exclusion_reason = text_task_exclusion(p.model_id, find_raw_model(p.provider, p.model_id, data))
        p.general_text_eligible = p.text_exclusion_reason is None
    return [p for p in out if p.route and p.chat and p.active and p.available]


def parse_base_envs(base_config: Path | None) -> set[str]:
    if not base_config or not base_config.exists():
        return set()
    text = base_config.read_text(encoding="utf-8")
    return set(re.findall(r"os\.environ/([A-Z0-9_]+)", text))


# Providers whose credential space is a numbered-slot pool (each slot = a distinct
# account/token that must egress independently). The generated LiteLLM config MUST
# reference every slot, otherwise the egress capacity calculation undercounts the
# distinct identities that exist. Matches the topology documented in `.env.example`.
SLOT_POOLS: dict[str, tuple[str, int]] = {
    "opencode": ("ZEN_KEY_", 7),
    "groq": ("GROQ_KEY_", 7),
    "kilo": ("KILO_KEY_", 7),
    "zai": ("ZAI_KEY_", 7),
    "mistral": ("MISTRAL_KEY_", 7),
    "agnes": ("AGNES_KEY_", 7),
    "sensenova": ("SENSENOVA_KEY_", 7),
    "orcarouter": ("ORCAROUTER_KEY_", 7),
    "requesty": ("REQUESTY_KEY_", 7),
    "poolside": ("POOLSIDE_KEY_", 7),
    "cloudflare": ("CLOUDFLARE_KEY_", 7),
    "siliconflow": ("SILICONFLOW_KEY_", 7),
    "openxlab": ("OPENXLAB_INTERN_KEY_", 14),
}


def credentials_for(provider: str, root: Path, data: dict[str, dict[str, Any]], base_envs: set[str]) -> list[str]:
    if data[provider].get("_custom"):
        return list(dict.fromkeys(model["credential_slot"] for model in data[provider].get("models", [])))
    # OpenRouter is the one inventory that contains observed per-key state. Derive usable slots from it.
    if provider == "openrouter":
        envs: list[str] = []
        for account in data["openrouter"].get("key_accounts", []):
            state = account.get("key_state") or {}
            env = account.get("key_env")
            if not env or state.get("is_free_tier") is not True:
                continue
            if state.get("limit") == 0 or state.get("limit_remaining") == 0:
                continue
            envs.append(env)
        return list(dict.fromkeys(envs))

    # Gemini's human lane config explicitly declares the number/pattern of independent projects.
    if provider == "gemini":
        cfg = json.loads((root / "gemini" / "gemini_lane_config.json").read_text(encoding="utf-8"))
        pattern = cfg.get("api_key_env_pattern") or "GEMINI_KEY_{n}"
        return [
            pattern.replace("{N}", str(i)).replace("{n}", str(i)) for i in range(1, int(cfg.get("num_keys", 1)) + 1)
        ]

    # Numbered-slot pools emit EVERY slot so the deployed config carries all distinct
    # credential refs. The base config is not consulted here: a slot referenced nowhere
    # in an old base config must still be deployed, or egress undercounts the identity.
    pool = SLOT_POOLS.get(provider)
    if pool:
        prefix, count = pool
        return [f"{prefix}{i}" for i in range(1, count + 1)]

    # Non-pool providers keep their historical single-key behavior.
    return [SINGLE_KEY_ENV[provider]] if provider in SINGLE_KEY_ENV else []


def name_bonus(mid: str, terms: list[str]) -> int:
    s = mid.lower()
    # Token-aware: "mini" must not match "minimax", and "20b" must not match "120b".
    return sum(1 for t in terms if re.search(rf"(?:^|[-_/.]){re.escape(t)}(?:$|[-_/.])", s))


def suitability_score(p: ModelProfile, group: str) -> float:
    ctx = p.context_tokens or 0
    out = p.max_output_tokens or 0
    access = ACCESS_PENALTY.get(p.access_class, 12)
    score = -float(access)
    if p.tools is True:
        score += 12
    elif p.tools is False:
        score -= 50
    else:
        score -= 5  # unknown is usable only as a later fallback
    if p.structured is True:
        score += 5
    if p.streaming is True:
        score += 2

    if group == "agent-fast":
        score += 10 * name_bonus(p.model_id, ["flash", "lightning", "lite", "mini", "nano", "xs", "20b"])
        score -= 7 * name_bonus(p.model_id, ["ultra", "550b", "pro"])
        score += min(ctx / 262144, 3)
    elif group == "agent-structured-fast":
        # Same latency-sensitive scoring as agent-fast, but structured output is
        # mandatory (enforced by eligible_for_group) and rewarded hard so the
        # best structured fast lanes rank first and candidates that merely
        # tolerate structured output lose out.
        #
        # Reasoning is heavily penalized: the whole point of the FAST structured
        # alias is schema-constrained but low-thinking output for tiny judges.
        # A reasoning-capable small model (e.g. Kilo dots-3-note-preview) must
        # only serve this lane as a last resort behind Gemini Flash/Lite and
        # other non-thinking structured lanes, so the tiny judge calls stop
        # spending reasoning tokens / producing empty/incomplete answers.
        score += 40 if p.structured is True else 0
        score += 10 * name_bonus(p.model_id, ["flash", "lightning", "lite", "mini", "nano", "xs", "20b"])
        score -= 7 * name_bonus(p.model_id, ["ultra", "550b", "pro"])
        score -= 60 if p.reasoning else 0
        score += min(ctx / 262144, 3)
    elif group == "agent-structured":
        # Middle structured tier: structured output is mandatory (enforced by
        # eligible_for_group) and rewarded hard. It prefers models with enough
        # output/context headroom for non-trivial schemas but does NOT demand
        # reasoning. Reasoning lanes are slightly disfavored — this tier exists
        # for general schema-constrained work, not deep thinking.
        score += 40 if p.structured is True else 0
        score += 9 if p.reasoning else 0
        score -= 12 if p.reasoning else 0
        score += min(ctx / 131072, 8)
        score += min(out / 65536, 4)
    elif group == "agent-structured-reasoning":
        # Same reasoning-preferring scoring as agent-reasoning, but structured
        # output is mandatory (enforced by eligible_for_group) and rewarded hard
        # so the best structured reasoning lanes rank first.
        score += 28 if p.reasoning else -35
        score += 40 if p.structured is True else 0
        score += min(ctx / 131072, 8)
        score += min(out / 65536, 4)
    elif group == "agent-general":
        score += 9 if p.reasoning else 0
        score += min(ctx / 131072, 8)
    elif group == "agent-code":
        score += 30 if p.coding else 0
        score += 9 if p.reasoning else 0
        score += min(ctx / 131072, 8)
    elif group == "agent-reasoning":
        score += 28 if p.reasoning else -35
        score += min(ctx / 131072, 8)
        score += min(out / 65536, 4)
    elif group == "agent-long-context":
        score += min(ctx / 131072, 16) * 5
        score += 7 if p.reasoning else 0
    elif group == "agent-vision":
        score += 40 if p.vision else -100
        score += 7 if p.reasoning else 0
        score += min(ctx / 131072, 8)
    elif group == "browser":
        score += 35 if p.tools is True else -100
        score += 12 if p.tool_choice is True else 0
        score += 10 if p.structured is True else 0
        score += 4 if p.vision is True else 0
        score += min(ctx / 262144, 4)
    elif group == "agent-opportunistic":
        score += 10 if p.reasoning else 0
        score += 10 if p.coding else 0
        score += min(ctx / 131072, 8)
    if p.operator_priority is not None:
        score += max(0, 12 - 3 * p.operator_priority)
    return score


def eligible_for_group(p: ModelProfile, group: str) -> bool:
    # Inventory-level hard gates come before capability scoring. A route that is inactive,
    # unavailable to the refreshed account, non-chat, missing a deterministic LiteLLM route,
    # or already expired must never enter the generated fabric.
    if not (p.chat and p.route and p.active and p.available and p.general_text_eligible):
        return False
    if p.expiration_date:
        try:
            if date.fromisoformat(str(p.expiration_date)[:10]) < date.today():
                return False
        except ValueError:
            # Keep malformed/unknown dates visible to runtime validation rather than inventing
            # an interpretation. The selection report preserves the source value.
            pass
    if p.access_class == "trial":
        return group == "agent-opportunistic"
    if group == "agent-opportunistic":
        return p.access_class == "trial"
    if p.access_class not in {"zero_cost", "account_confirmed_free", "temporary_preview", "included_credit"}:
        return False
    if group in {"agent-local-json-fast", "agent-local-json"}:
        # JSON correctness belongs to the application's validator on these text
        # surfaces. Do not advertise native JSON or require irrelevant tools.
        return True
    if group == "browser":
        return p.tools is True
    if group == "agent-vision":
        return p.vision is True and p.tools is not False
    if group == "agent-reasoning":
        return p.reasoning is True and p.tools is not False
    if group == "agent-code":
        return (p.coding or p.reasoning is True) and p.tools is not False
    if group == "agent-long-context":
        return (p.context_tokens or 0) >= 256000 and p.tools is not False
    if group == "agent-structured-fast":
        # Hard, non-negotiable gate: only routes that genuinely enforce
        # json_schema AND are verified non-reasoning (or minimal) may
        # serve this alias.  Uses contract predicates which fall back to
        # legacy booleans for unmigrated providers.
        return supports_json_schema(p) and reasoning_fast_safe(p)
    if group == "agent-structured":
        # Structured middle tier: any route with genuine json_schema
        # enforcement qualifies.  No reasoning requirement.
        return supports_json_schema(p)
    if group == "agent-structured-reasoning":
        # Structured alias for the reasoning pool: a lane must BOTH enforce
        # json_schema AND be reasoning-capable to serve it.
        r = (p.route_contract or {}).get("reasoning") or {}
        has_reasoning = r.get("supported") is True and r.get("default") not in {
            "none",
            "minimal",
            "unknown",
        }
        if not r:
            has_reasoning = p.reasoning is True
        return supports_json_schema(p) and has_reasoning
    return p.tools is not False


def select_profiles(profiles: list[ModelProfile], group: str) -> list[ModelProfile]:
    candidates = [p for p in profiles if eligible_for_group(p, group)]
    unique = {
        (p.provider, p.model_id, p.route, (p.native_deployment or {}).get("model_name"), p.api_key_env_hint): p
        for p in candidates
    }
    scoring_group = (
        "agent-fast" if group == "agent-local-json-fast" else "agent-general" if group == "agent-local-json" else group
    )
    return sorted(
        unique.values(), key=lambda p: (suitability_score(p, scoring_group), p.context_tokens or 0), reverse=True
    )


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower().replace("@cf/", "")).strip("-")


def credential_tag(env: str) -> str:
    if env == "OPENROUTER_API_KEY":
        return "key-1"
    m = re.search(r"_KEY_(\d+)$", env)
    return f"key-{m.group(1)}" if m else slug(env)


def hash_tuple(*parts: Any) -> str:
    """Short stable hash of identity parts (None-safe canonicalization)."""
    key = "|".join(str(p) if p is not None else "" for p in parts)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def family_name(group: str, p: ModelProfile) -> str:
    """One family model_name per (surface, provider, canonical model).

    Every credential for that provider/model becomes a deployment *inside* this
    family group (same model_name, different api_key). The Auto Router / plugins
    see the family once; LiteLLM load-balances across its keys. This removes the
    credential-count probability bias where 7 keys for one model multiplied that
    model's cross-model selection odds.
    """
    name = f"family-{slug(group.removeprefix('agent-'))}-{p.provider}-{slug(p.model_id)}"
    return name + "-" + slug(p.native_deployment["model_name"]) if p.native_deployment else name


def deployment_lane(family: str, key_env: str) -> str:
    """Per-credential quota identity inside a family group."""
    return f"{family}:{credential_tag(key_env)}"


def behavior_failure_domain_id(p: ModelProfile, group: str) -> str:
    """Failure domain shared by behavior-equivalent deployments.

    Seven keys of the same model on the same protocol collapse into a single
    behavior domain: a failure here indicates the *model* is broken, so every
    key of that family carries the same behavioral risk.
    """
    protocol = compute_physical_protocol(group, p)
    reasoning_default = None
    rc = getattr(p, "route_contract", None) or {}
    if isinstance(rc, dict):
        reasoning_default = (rc.get("reasoning") or {}).get("default")
    return hash_tuple(
        p.provider,
        slug(p.model_id),
        protocol,
        getattr(p, "quantization", None),
        getattr(p, "serving_profile", None),
        reasoning_default,
    )


def transport_failure_domain_id(p: ModelProfile, key_env: str) -> str:
    """Failure domain per physical transport + credential/egress scope.

    Distinct keys are distinct accounts/orgs/IP scopes by explicit topology
    rule, so each key is its own transport domain even when the behavior domain
    is shared.
    """
    return hash_tuple(
        getattr(p, "api_base", None) or "",
        getattr(p, "anthropic_messages_api_base", None) or "",
        getattr(p, "responses_api_base", None) or "",
        key_env,
    )


def find_raw_model(provider: str, model_id: str, data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    d = data[provider]
    if provider == "gemini":
        return {"id": model_id, "rate_limits": d.get("limits", {}).get(model_id, {})}
    pools = []
    if provider == "vercel":
        pools = [*d.get("zero_cost_models", []), *d.get("credit_covered_models", [])]
    else:
        pools = d.get("free_models") or d.get("models") or d.get("all_models") or []
    return next((m for m in pools if (m.get("id") or m.get("model_id") or m.get("name")) == model_id), {})


def native_rate_params(p: ModelProfile, raw: dict[str, Any]) -> dict[str, Any]:
    # Only emit limits whose scope exactly equals this one credential+model deployment.
    # Never convert RPD, credit/neuron budgets, or shared reset domains into
    # fictional RPM/TPM -- those stay in Redis quota accounting.
    out: dict[str, Any] = {}
    if p.provider == "gemini":
        rl = raw.get("rate_limits") or {}
        if rl.get("rpm") is not None:
            out["rpm"] = int(rl["rpm"])
        # Shared Redis input_tokens accounting matches Google's TPM definition;
        # a native total-token cap would incorrectly charge reasoning/output to it.
        return out
    if p.provider == "groq":
        # Scope is organization_base_plan: each generated key is one independent
        # org, so the limit is exactly one credential + one deployment. RPD/TPD
        # are calendar/daily domains and stay in Redis, not native params.
        rl = raw.get("free_plan_limits") or {}
        if str(rl.get("scope")) == "organization_base_plan":
            if rl.get("rpm") is not None:
                out["rpm"] = int(rl["rpm"])
            if rl.get("tpm") is not None:
                out["tpm"] = int(rl["tpm"])
        return out
    if p.provider == "cloudflare":
        # Per-model documented RPM on a per-account free plan (each key is its
        # own Workers account). The shared daily neuron budget is a separate
        # finite domain and must not be folded into RPM.
        rl = raw.get("rate_limits") or {}
        if rl.get("rpm") is not None:
            out["rpm"] = int(rl["rpm"])
        return out
    if p.provider == "mistral":
        # Per-account/model admin limits: rpm_equivalent is rps*60 with an
        # explicit conservative integer floor; prefer the floor so LiteLLM's
        # native gating never exceeds the documented bound. TPM is second-source.
        rl = raw.get("rate_limits") or {}
        rpm = rl.get("rpm_conservative_floor")
        if rpm is None:
            rpm = rl.get("rpm_equivalent")
        if rpm is not None:
            out["rpm"] = int(rpm)
        if rl.get("tpm") is not None:
            out["tpm"] = int(rl["tpm"])
        return out
    return {}


def _chat_completion_route(p: ModelProfile) -> tuple[str, str | None, bool]:
    """Effective chat-completions route for a custom OpenAI-compatible profile.

    Returns (model_field, api_base, is_custom_openai_bridge). Chat-completions-only
    custom providers have their bare ``openai/`` prefix stripped and are emitted as
    the raw downstream model ID -- LiteLLM learns the provider from the explicit
    ``custom_llm_provider: custom_openai`` label, never from a synthetic model
    prefix (a prefixed model like ``custom_openai/intern-s1-mini`` plus that label
    would register as ``custom_openai/custom_openai/intern-s1-mini`` at startup,
    which the proxy router then cannot match). The bare-model + provider-label
    shape is the normal LiteLLM configuration for ``custom_openai``.

    This preserves capacity (the provider still serves the fabric) while making
    LiteLLM's /v1/messages handler take the ChatCompletions transformation path:
    it routes to the Responses API only when custom_llm_provider == "openai"
    (see _RESPONSES_API_PROVIDERS in
    litellm/llms/anthropic/experimental_pass_through/messages/handler.py).
    ``custom_openai`` is a first-class dispatchable provider in
    litellm.completion() (it maps to the OpenAI chat handler with our api_base),
    unlike ``openai_like``, which get_llm_provider() resolves but the
    completion() dispatcher drops with LiteLLMUnknownProvider in this LiteLLM
    version -- the /v1/messages bridge therefore fails for ``openai_like`` at
    runtime. ``custom_openai`` also never routes to the Responses API, so the
    bridge is safe on every surface, including browser lanes reachable from
    /v1/messages via degradation.
    """
    base = p.chat_completions_api_base or p.api_base
    model = p.route or ""
    is_bridge = p.chat_completions_available and model.startswith("openai/") and not p.responses_available
    if is_bridge:
        model = model[len("openai/") :]
    return model, base, is_bridge


def select_route(group: str, p: ModelProfile) -> dict[str, Any] | None:
    """Pick the best physical protocol for a public surface.

    Returns the litellm_params overrides for the model field and its route, or
    None when no physical protocol this surface can speak is available for the
    profile (the caller must then leave the model out of that surface).

    The `browser` surface is consumed by Claude Code through LiteLLM's
    /v1/messages handler. Claude Code only natively speaks the Anthropic
    Messages protocol, so the cascade for `browser` is:

      1. native Anthropic Messages endpoint  (provider-declared)   -- preferred
      2. Responses endpoint                  (provider-declared)   -- LiteLLM can
                                                                     bridge Messages->Responses
      3. litellm-native route                (gemini/, groq/, ...) -- LiteLLM's own
                                                                     /v1/messages adapter
      4. OpenAI ChatCompletions bridge       (bare id + custom_llm_provider=custom_openai) -- fallback

    A bare `openai/...` route is never used for the browser surface: LiteLLM
    would translate /v1/messages to a bogus /responses call against an endpoint
    that does not implement it. Chat-completions-only custom providers therefore
    get the `openai/` prefix stripped and are emitted as the bare downstream model
    ID with `custom_llm_provider: custom_openai` (see _chat_completion_route), so
    the /v1/messages handler normalizes through the completion-transformation
    path instead -- the provider keeps serving Claude Code (capacity preserving).
    (`openai_like/` would NOT work here: it is not dispatachable by
    litellm.completion() and the bridge dies with LiteLLMUnknownProvider.)

    All other agent groups use the OpenAI-compatible chat-completions surface.
    Custom `openai/...` routes there also use the same bare-model + custom_openai
    bridge so that no lane reachable from the browser degradation graph can fall
    back into the Responses path.
    """
    if group == "browser":
        if p.anthropic_messages_available and p.anthropic_messages_api_base:
            extra: dict[str, Any] = {"model": p.model_id, "custom_llm_provider": "anthropic"}
            if p.anthropic_messages_api_base:
                extra["api_base"] = p.anthropic_messages_api_base
            return extra
        # No native Anthropic surface. LiteLLM can bridge /v1/messages to a
        # Responses endpoint only if the provider actually speaks Responses —
        # never assume from an `openai/...` prefix.
        if p.responses_available and p.responses_api_base:
            extra = {"model": p.route, "custom_llm_provider": "openai", "api_base": p.responses_api_base}
            return extra
        # A litellm-native route (gemini/, groq/, openrouter/, vercel_ai_gateway/,
        # ...) is served by LiteLLM's own /v1/messages adapter, so it is always
        # safe for the browser surface.
        if p.litellm_native_route:
            extra = {"model": p.route}
            if p.api_base:
                extra["api_base"] = p.api_base
            return extra
        if p.chat_completions_available and p.route:
            model, base, _ = _chat_completion_route(p)
            extra = {"model": model, "custom_llm_provider": "custom_openai"}
            if base:
                extra["api_base"] = base
            return extra
        return None
    # Every non-browser surface talks OpenAI-compatible chat completions. Custom
    # `openai/...` endpoints use the bare-model + custom_openai bridge (identical
    # chat behavior, no Responses-path risk) so the browser degradation graph
    # stays safe too.
    if not p.route:
        return None
    if p.chat_completions_available and not p.responses_available:
        model, base, is_bridge = _chat_completion_route(p)
        extra: dict[str, Any] = {"model": model}
        if is_bridge:
            extra["custom_llm_provider"] = "custom_openai"
    else:
        model, base = p.route, (p.api_base or None)
        extra = {"model": model}
    if base:
        extra["api_base"] = base
    return extra


def compute_physical_protocol(group: str, p: ModelProfile) -> str:
    """Authoritative physical protocol for a profile on a surface.

    Values: anthropic_messages | openai_responses | openai_chat_completions | litellm_native.
    This is NOT inferred from absence of custom_llm_provider; it reflects the
    profile's declared capabilities (see select_route).
    """
    if p.native_deployment:
        params, info = p.native_deployment["litellm_params"], p.native_deployment.get("model_info", {})
        declared = info.get("physical_protocol")
        if declared in {"anthropic_messages", "openai_responses", "openai_chat_completions", "litellm_native"}:
            return declared
        provider = params.get("custom_llm_provider")
        if provider == "anthropic":
            return "anthropic_messages"
        if provider == "custom_openai":
            return "openai_chat_completions"
    if group == "browser":
        if p.anthropic_messages_available and p.anthropic_messages_api_base:
            return "anthropic_messages"
        if p.responses_available and p.responses_api_base:
            return "openai_responses"
        if p.litellm_native_route:
            return "litellm_native"
        if p.chat_completions_available and p.route:
            # Chat-completions bridge (bare model + custom_llm_provider=custom_openai):
            # LiteLLM's /v1/messages handler normalizes through the
            # completion-transformation path for any custom_llm_provider != "openai".
            return "openai_chat_completions"
        return "none"
    if p.litellm_native_route:
        return "litellm_native"
    if p.chat_completions_available and p.route:
        return "openai_chat_completions"
    return "none"


def pool_rule(
    metric: str,
    limit: float,
    *,
    seconds: int | None = None,
    calendar: str | None = None,
    timezone: str | None = None,
    anchored_seconds: int | None = None,
    note: str = "",
) -> dict[str, Any]:
    rule: dict[str, Any] = {"metric": metric, "limit": float(limit)}
    if anchored_seconds is not None:
        rule.update({"window": "anchored", "window_seconds": int(anchored_seconds)})
    elif calendar is not None:
        rule.update({"window": "calendar", "calendar": calendar})
        if timezone:
            rule["timezone"] = timezone
    elif seconds is not None:
        rule.update({"window": "rolling", "window_seconds": int(seconds)})
    else:
        raise ValueError("quota rule needs a window")
    if note:
        rule["note"] = note
    return rule


def build_quota_config(
    data: dict[str, dict[str, Any]], selected: list[dict[str, Any]], lane_profiles: dict[str, Any]
) -> dict[str, Any]:
    pools: dict[str, Any] = {}
    model_pools: dict[str, list[str]] = {}
    model_pricing: dict[str, dict[str, Any]] = {}

    def attach(pid: str, lanes: list[str]) -> None:
        for lane in lanes:
            model_pools.setdefault(lane, []).append(pid)

    def by_cred(provider: str) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for x in selected:
            if x["provider"] == provider:
                out.setdefault(x["key_env"], []).append(x)
        return out

    # Kilo: the source says 200/hour/IP; user topology says every credential has independent IP/network scope.
    hourly = (data["kilo"].get("gateway_free_quota") or {}).get("requests_per_hour")
    if hourly:
        for key, items in by_cred("kilo").items():
            pid = f"kilo:{key}:free"
            pools[pid] = {
                "scope": "credential",
                "credential": key,
                "limits": [
                    pool_rule(
                        "requests",
                        hourly,
                        seconds=3600,
                        note="Inventory hourly quota; tracked independently per credential by user topology rule.",
                    )
                ],
                "share_429": True,
            }
            attach(pid, [x["lane"] for x in items])

    # Requesty: hard 200/day, clock unknown -> conservative rolling 24h.
    rpd = ((data["requesty"].get("limit_semantics") or {}).get("hard_usage_windows") or {}).get("rpd")
    if rpd:
        for key, items in by_cred("requesty").items():
            pid = f"requesty:{key}:free-plan"
            pools[pid] = {
                "scope": "credential_account",
                "credential": key,
                "limits": [
                    pool_rule(
                        "requests",
                        rpd,
                        seconds=86400,
                        note="Exact daily reset clock is undocumented; rolling 24h is conservative.",
                    )
                ],
                "share_429": True,
            }
            attach(pid, [x["lane"] for x in items])

    # OpenRouter: derive exact currently usable account-slot RPM/RPD from key_accounts. Never merge credentials.
    accounts: dict[str, dict[str, Any]] = {}
    for a in data["openrouter"].get("key_accounts", []):
        for env in [a.get("key_env"), *(a.get("key_env_aliases") or [])]:
            if env:
                accounts[env] = a
    for key, items in by_cred("openrouter").items():
        limits = accounts.get(key, {}).get("free_model_limits") or {}
        rules = []
        if limits.get("rpm"):
            rules.append(pool_rule("requests", limits["rpm"], seconds=60))
        if limits.get("rpd"):
            rules.append(
                pool_rule(
                    "requests",
                    limits["rpd"],
                    seconds=86400,
                    note="Inventory says daily but reset clock unknown; rolling 24h is conservative.",
                )
            )
        if rules:
            pid = f"openrouter:{key}:free-account"
            pools[pid] = {"scope": "credential_account", "credential": key, "limits": rules, "share_429": True}
            attach(pid, [x["lane"] for x in items])

    # SenseNova: exact generic quota only where the model record explicitly has calls_per_5_hours.
    for key, items in by_cred("sensenova").items():
        for x in items:
            m = find_raw_model("sensenova", x["model_id"], data)
            calls = (m.get("quota") or {}).get("calls_per_5_hours")
            if calls:
                pid = f"sensenova:{key}:{x['model_id']}:5h"
                pools[pid] = {
                    "scope": "credential_model",
                    "credential": key,
                    "limits": [pool_rule("requests", calls, seconds=5 * 3600)],
                    "share_429": True,
                }
                attach(pid, [x["lane"]])

    # Agnes free/default actual executable text RPM.
    rpm = (((data["agnes"].get("free_default") or {}).get("rate_limits") or {}).get("text") or {}).get(
        "actual_executable_rpm"
    )
    if rpm:
        for key, items in by_cred("agnes").items():
            pid = f"agnes:{key}:free-default"
            pools[pid] = {
                "scope": "credential_account",
                "credential": key,
                "limits": [pool_rule("requests", rpm, seconds=60)],
                "share_429": True,
            }
            attach(pid, [x["lane"] for x in items])

    # Groq: organization+model limits. User says each credential is its own org.
    for key, items in by_cred("groq").items():
        for mid in sorted({x["model_id"] for x in items}):
            m = find_raw_model("groq", mid, data)
            rl = m.get("free_plan_limits") or {}
            rules = []
            if rl.get("rpm"):
                rules.append(pool_rule("requests", rl["rpm"], seconds=60))
            if rl.get("rpd"):
                rules.append(
                    pool_rule(
                        "requests",
                        rl["rpd"],
                        seconds=86400,
                        note="Daily reset clock not published; rolling 24h is conservative.",
                    )
                )
            if rl.get("tpm"):
                rules.append(pool_rule("tokens", rl["tpm"], seconds=60))
            if rl.get("tpd"):
                rules.append(
                    pool_rule(
                        "tokens",
                        rl["tpd"],
                        seconds=86400,
                        note="Daily reset clock not published; rolling 24h is conservative.",
                    )
                )
            if rules:
                pid = f"groq:{key}:{mid}"
                pools[pid] = {
                    "scope": "credential_org_model",
                    "credential": key,
                    "limits": rules,
                    "share_429": True,
                    "runtime_reset_headers": [
                        {"remaining": "x-ratelimit-remaining-requests", "reset": "x-ratelimit-reset-requests"},
                        {"remaining": "x-ratelimit-remaining-tokens", "reset": "x-ratelimit-reset-tokens"},
                    ],
                }
                attach(pid, [x["lane"] for x in items if x["model_id"] == mid])

    # Gemini: one project per configured credential per this deployment's operator
    # topology. ALL public aliases share these model+project windows. Extra aliases
    # are not extra quota. Google TPM counts INPUT tokens, not completion tokens.
    for key, items in by_cred("gemini").items():
        for mid in sorted({x["model_id"] for x in items}):
            rl = data["gemini"].get("limits", {}).get(mid, {})
            rules = []
            if rl.get("rpm"):
                rules.append(pool_rule("requests", rl["rpm"], seconds=60))
            if rl.get("tpm"):
                rules.append(pool_rule("input_tokens", rl["tpm"], seconds=60))
            if rl.get("rpd"):
                rules.append(pool_rule("requests", rl["rpd"], calendar="day", timezone="America/Los_Angeles"))
            if rules:
                pid = f"gemini:{key}:{mid}"
                pools[pid] = {
                    "scope": "credential_project_model",
                    "credential": key,
                    "limits": rules,
                    "share_429": True,
                }
                attach(pid, [x["lane"] for x in items if x["model_id"] == mid])

    # Cloudflare: Neurons/day shared only within ONE credential + model RPM. Use published neuron pricing for accounting.
    for key, items in by_cred("cloudflare").items():
        neurons = (data["cloudflare"].get("free_allocation") or {}).get("neurons_per_day")
        if neurons:
            pid = f"cloudflare:{key}:neurons"
            pools[pid] = {
                "scope": "credential_account",
                "credential": key,
                "limits": [pool_rule("neurons", neurons, calendar="day", timezone="UTC")],
                "share_429": False,
            }
            attach(pid, [x["lane"] for x in items])
        for x in items:
            m = find_raw_model("cloudflare", x["model_id"], data)
            if not m.get("free_plan_access"):
                raise ValueError(f"Cloudflare selected non-Free route: {x['model_id']}")
            rpm = (m.get("rate_limits") or {}).get("rpm")
            if rpm:
                pid = f"cloudflare:{key}:{x['model_id']}:rpm"
                pools[pid] = {
                    "scope": "credential_model",
                    "credential": key,
                    "limits": [pool_rule("requests", rpm, seconds=60)],
                    "share_429": True,
                }
                attach(pid, [x["lane"]])
            np = (m.get("pricing") or {}).get("neuron_pricing") or {}
            model_pricing[x["lane"]] = {
                "input_neurons_per_m_tokens": np.get("input_neurons_per_m_tokens", 0),
                "cached_input_neurons_per_m_tokens": np.get("cached_input_neurons_per_m_tokens", 0),
                "output_neurons_per_m_tokens": np.get("output_neurons_per_m_tokens", 0),
            }

    # Mistral: org RPS/TPM + $10 billing-period credit. Only priced routes were made eligible.
    for key, items in by_cred("mistral").items():
        rps = []
        tpm = []
        for x in items:
            m = find_raw_model("mistral", x["model_id"], data)
            rl = m.get("rate_limits") or {}
            pr = (m.get("budget_capacity_estimates") or {}).get("pricing") or {}
            if rl.get("rps") is not None:
                rps.append(float(rl["rps"]))
            if rl.get("tpm") is not None:
                tpm.append(float(rl["tpm"]))
            model_pricing[x["lane"]] = {
                "input_usd_per_m_tokens": pr.get("input_per_m", 0),
                "output_usd_per_m_tokens": pr.get("output_per_m", 0),
            }
        rules = []
        if rps:
            rules.append(
                pool_rule("requests", min(rps), seconds=1, note="Organization RPS for this independent credential/org.")
            )
        if tpm:
            rules.append(pool_rule("tokens", min(tpm), seconds=60))
        if rules:
            pid = f"mistral:{key}:org-throughput"
            pools[pid] = {"scope": "credential_org", "credential": key, "limits": rules, "share_429": True}
            attach(pid, [x["lane"] for x in items])
        credit = ((data["mistral"].get("limit_semantics") or {}).get("credit_allowance") or {}).get("usd")
        if credit:
            pid = f"mistral:{key}:included-credit"
            pools[pid] = {
                "scope": "credential_org",
                "credential": key,
                "limits": [
                    pool_rule(
                        "usd",
                        credit,
                        seconds=30 * 86400,
                        note="Billing reset date is not encoded; rolling 30d is conservative.",
                    )
                ],
                "share_429": False,
            }
            attach(pid, [x["lane"] for x in items])

    # OpenXLab: documented public 30 RPM per user; current inventory entitlement is account-confirmed free.
    rpm = (data["openxlab"].get("public_quota") or {}).get("rpm")
    if rpm:
        for key, items in by_cred("openxlab").items():
            pid = f"openxlab:{key}:rpm"
            pools[pid] = {
                "scope": "credential_user",
                "credential": key,
                "limits": [pool_rule("requests", rpm, seconds=60)],
                "share_429": True,
            }
            attach(pid, [x["lane"] for x in items])

    for provider, definition in data.items():
        if not definition.get("_custom"):
            continue
        for key, items in by_cred(provider).items():
            configured = [model for model in definition.get("models", []) if model["credential_slot"] == key]
            limits_by_model: dict[str | None, dict[str, float]] = {}
            for model in configured:
                info = model.get("model_info", {})
                model_limits = {
                    metric: model["litellm_params"][metric]
                    for metric in ("rpm", "tpm")
                    if model["litellm_params"].get(metric) is not None
                }
                for metric, amount in info.get("rate_limits", {}).items():
                    model_limits[metric] = min(model_limits.get(metric, amount), amount)
                for model_id, limits in ((None, info.get("account_rate_limits", {})), (model["id"], model_limits)):
                    combined = limits_by_model.setdefault(model_id, {})
                    for metric, amount in limits.items():
                        combined[metric] = min(combined.get(metric, amount), amount)
            for model_id, limits in limits_by_model.items():
                rules = [
                    pool_rule(
                        "requests" if metric.startswith("rp") else "tokens",
                        amount,
                        seconds=60 if metric.endswith("m") else 86400,
                    )
                    for metric, amount in limits.items()
                ]
                if not rules:
                    continue
                pid = f"{provider}:{key}:" + ("model:" + model_id if model_id is not None else "account")
                pools[pid] = {
                    "scope": "credential_model" if model_id is not None else "credential_account",
                    "credential": key,
                    "limits": rules,
                    "share_429": True,
                }
                attach(pid, [x["lane"] for x in items if model_id is None or x["model_id"] == model_id])

    # Hard invariant: no pool can contain more than one credential.
    lane_cred = {x["lane"]: x["key_env"] for x in selected}
    for pid, pool in pools.items():
        attached = [lane for lane, ids in model_pools.items() if pid in ids]
        creds = {lane_cred[l] for l in attached}
        if len(creds) > 1:
            raise ValueError(f"quota pool {pid!r} crosses credentials {sorted(creds)}")
        if attached and pool.get("credential") not in creds:
            raise ValueError(f"quota pool {pid!r} credential metadata mismatch")

    # Family groups (one model_name) -> member deployment lanes (one per credential).
    families: dict[str, list[str]] = {}
    for x in selected:
        families.setdefault(x["family"], []).append(x["lane"])
    family_priorities: dict[str, int] = {}
    for fam, lanes in families.items():
        family_priorities[fam] = min(int(sel["fabric_priority"]) for sel in selected if sel["family"] == fam)

    return {
        "schema_version": 8,
        "redis_prefix": "litellm:provider_quota",
        "fail_open": True,
        "lane_credentials": lane_cred,
        "lane_priorities": {x["lane"]: int(x["fabric_priority"]) for x in selected},
        "lane_profiles": lane_profiles,
        "families": families,
        "family_priorities": family_priorities,
        "model_pools": model_pools,
        "pools": pools,
        "model_pricing": model_pricing,
        "notes": [
            "Every credential is an independent account/org/project and independent IP/network scope by explicit user topology rule.",
            "No quota/cooldown domain crosses credentials; generator and runtime plugin validate this invariant.",
            "Family model_names consolidate behavior-equivalent keys; LiteLLM load-balances deployments inside a family.",
            "Derived capacities are routing scarcity hints only; only source-marked hard quotas are enforced.",
            "Unknown quotas are not invented; observed provider 429 + Retry-After becomes per-credential cooldown evidence.",
            "OpenRouter usable credentials are derived from key_accounts key_state; unusable slots are not hard-coded.",
            "OpenXLab is included because this refreshed inventory resolves account_billing.mode=free and pinned routes are free_router_eligible.",
            "Cloudflare uses the inventory-recommended OpenAI-compatible endpoint; paid-billing-required models are excluded by free_plan_access.",
            "NVIDIA Build trial/dev capacity is isolated in agent-opportunistic and is not part of strict smart-agent.",
        ],
    }


def _compute_timeout(p: ModelProfile, group: str) -> int:
    """Dynamic per-model timeout based on tier and model capabilities.

    The public tier (fast/general/code/reasoning/long-context) selects the base
    latency budget; model capabilities then scale it proportionally so a slow
    reasoning model garners more headroom within its tier instead of flattening
    tiers together. Native timeouts are deployment defaults, not the outer
    deadline for retries and stream consumption. The gateway ASGI lifecycle
    enforces GATEWAY_REQUEST_DEADLINE_SECONDS across the entire request.
    """
    base = {
        "agent-fast": 60,
        "agent-local-json-fast": 60,
        "agent-local-json": 180,
        "agent-structured-fast": 60,
        "agent-structured": 180,
        "agent-general": 180,
        "agent-code": 240,
        "agent-long-context": 270,
        "agent-reasoning": 300,
        "agent-structured-reasoning": 300,
    }.get(group, 120)

    scale = 1.0
    if p.reasoning:
        scale += 0.30
    if p.max_output_tokens and p.max_output_tokens >= 16384:
        scale += 0.15
    if p.context_tokens and p.context_tokens >= 128_000:
        scale += 0.20
    if p.vision or p.video_input:
        scale += 0.10

    return int(round(base * scale))


def make_family_deployments(
    group: str,
    p: ModelProfile,
    envs: list[str],
    priority: int,
    data: dict[str, dict[str, Any]],
    *,
    family: str | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Emit every credential deployment of one behavioral family.

    One family ``model_name`` per (surface, provider, canonical model) is emitted
    with N deployment entries — one per independent credential/account — so the
    Auto Router and quota/policy plugins see the family once while LiteLLM load
    balances across its keys (simple-shuffle). Quota accounting stays per-key.
    """
    direct = family is not None
    family = family or family_name(group, p)
    raw = p.native_deployment or find_raw_model(p.provider, p.model_id, data)
    route_extra = dict(raw["litellm_params"]) if p.native_deployment else select_route(group, p)
    if route_extra is None:
        # No physical protocol this surface can speak (e.g. a custom `openai/...`
        # provider with no declared Responses or Anthropic surface asked to serve
        # the browser lane). The caller skips this family for this surface.
        return []
    rc_reasoning = (p.route_contract or {}).get("reasoning") or {}
    if (
        p.provider == "groq"
        and rc_reasoning.get("can_disable") is False
        and rc_reasoning.get("minimum") in {"low", "medium", "high"}
        and group not in {"agent-reasoning", "agent-structured-reasoning"}
    ):
        route_extra["reasoning_effort"] = rc_reasoning["minimum"]
    physical_protocol = compute_physical_protocol(group, p)
    behavior_domain = behavior_failure_domain_id(p, group)
    rate_params = native_rate_params(p, raw)
    reasoning: dict[str, Any] = {}
    reasoning_transform: dict[str, Any] | None = None
    propose_reasoning_off = (
        not p.native_deployment
        and rc_reasoning.get("can_disable") is True
        and rc_reasoning.get("default") not in {"none", "minimal", "disabled"}
    )
    if propose_reasoning_off:
        wire = rc_reasoning.get("disable_wire")
        rendered = render_reasoning_disable(wire)
        if rendered is not None:
            reasoning_params = {k: v for k, v in rendered.items() if not k.startswith("_")}
            fingerprint = reasoning_transform_fingerprint(wire, reasoning_params)
            applied = group in _FAST_TRANSFORM_GROUPS
            if group == "agent-structured-fast":
                # 5.3 probe-gated admission: the reasoning-off variant may only
                # ship on the strict surface once its fingerprint is verified by
                # the lane probe. Without --evidence the variant stays a recorded
                # proposal with applied=False.
                applied = _structured_fast_verified(family, fingerprint)
            reasoning_transform = {
                "wire": wire,
                "fingerprint": fingerprint,
                "applied": applied,
                "probe_gate": group == "agent-structured-fast",
                "params": reasoning_params,
            }
            if applied:
                reasoning = reasoning_params
    deployments: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key_env in envs:
        lane_family = family + ":" + p.provider + ":" + p.model_id if direct else family
        lane = deployment_lane(lane_family, key_env)
        params: dict[str, Any] = {
            "model": route_extra["model"],
            "api_key": "none" if key_env.startswith("public:") else f"os.environ/{key_env}",
            "timeout": p.operator_timeout or _compute_timeout(p, group),
            "max_parallel_requests": p.operator_max_parallel_requests or 2,
            "metadata": {
                "quota_lane": lane,
                "quota_provider": p.provider,
                "quota_credential": key_env,
                "fabric_priority": priority,
                "access_class": p.access_class,
            },
        }
        params["metadata"] = {**(route_extra.get("metadata") or {}), **params["metadata"]}
        params.update({k: v for k, v in route_extra.items() if k != "metadata"})
        if p.provider == "cloudflare" and key_env.startswith("CLOUDFLARE_KEY_"):
            # The numbered keys may belong to different Workers AI accounts.
            # A shared /accounts/<id>/ai/v1 URL can give a valid key HTTP 401.
            # The entrypoint resolves slot-specific IDs or the legacy shared URL.
            suffix = key_env.removeprefix("CLOUDFLARE_KEY_")
            params["api_base"] = f"os.environ/CLOUDFLARE_WORKERS_AI_OPENAI_BASE_{suffix}"
        if p.native_deployment and "api_key" not in route_extra:
            params.pop("api_key", None)
        params.update(rate_params)
        if reasoning:
            params.update(reasoning)
            if rendered and rendered.get("_needs_drop_params_false"):
                params["drop_params"] = False
        model_info = {
            "id": lane,
            "family_group": group,
            "family_model_name": family,
            "public_tier": group,
            "provider": p.provider,
            "credential_slot": key_env,
            "inventory_model_id": p.model_id,
            "quota_lane": lane,
            "credential_required": not key_env.startswith("public:"),
            "managed_by": "applypilot-refresh",
            "quota_credential": key_env,
            "fabric_priority": priority,
            "access_class": p.access_class,
            "physical_protocol": physical_protocol,
            "failure_domain_id": behavior_domain,
            "transport_domain_id": transport_failure_domain_id(p, key_env),
            "context_window_tokens": p.context_tokens,
            "max_output_tokens": p.max_output_tokens,
            "max_tokens": p.context_tokens,
            "max_input_tokens": p.max_input_tokens,
            "capabilities": {
                "tools": p.tools,
                "tool_choice": p.tool_choice,
                "structured": p.structured,
                "reasoning": p.reasoning,
                "vision": p.vision,
                "file_input": p.file_input,
                "video_input": p.video_input,
                "streaming": p.streaming,
                "coding": p.coding,
            },
            "route_contract": p.route_contract,
            "reasoning_transform": reasoning_transform,
            "expiration_date": p.expiration_date,
            "source_verified_on": p.source_verified_on,
            "source_last_refresh_utc": p.source_last_refresh_utc,
        }
        if p.native_deployment:
            model_info = {**raw.get("model_info", {}), **model_info}
            if raw.get("model_info", {}).get("max_input_tokens") is not None:
                model_info["max_input_tokens"] = raw["model_info"]["max_input_tokens"]
        for cost_field in ("cache_creation_input_token_cost", "cache_read_input_token_cost"):
            # Some inventories store LiteLLM-shaped prices directly or in model_info.
            value = (raw.get("model_info") or {}).get(cost_field, raw.get(cost_field))
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
                model_info[cost_field] = value
        deployment = (
            {k: v for k, v in raw.items() if k not in {"id", "credential_slot", "_discovery_route"}}
            if p.native_deployment
            else {}
        )
        deployment.update(model_name=family, litellm_params=params, model_info=model_info)
        deployments.append((deployment, model_info))
    return deployments


def auto_router_entry(
    name: str, tiers: dict[str, list[str]], default: str, *, smart: bool = True, drop_params: bool = True
) -> dict[str, Any]:
    c: dict[str, Any] = {
        "tiers": tiers,
        "classifier_type": "heuristic",
        "session_affinity": False,
        "plugins": ["plugins.request_profile_router.request_profile_router"],
    }
    if smart:
        c.update(
            {
                "custom_technical_keywords": [
                    "python",
                    "typescript",
                    "rust",
                    "docker",
                    "kubernetes",
                    "postgres",
                    "redis",
                    "concurrency",
                    "deadlock",
                    "race-condition",
                    "refactor",
                    "compiler",
                    "debugger",
                    "stack trace",
                    "unit test",
                ],
                "keyword_tier_rules": [
                    {
                        "keywords": [
                            "architecture",
                            "race condition",
                            "deadlock",
                            "security audit",
                            "root cause",
                            "multi-file refactor",
                            "formal proof",
                        ],
                        "tier": "REASONING",
                    }
                ],
            }
        )
    return {
        "model_name": name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "drop_params": drop_params,
            "complexity_router_config": c,
            "complexity_router_default_model": default,
        },
        "model_info": {
            "managed_by": "applypilot-refresh",
            "disable_background_health_check": True,
            "health_check_policy_reason": "synthetic router alias; physical deployments own provider health checks",
        },
    }


def configure_context_window_fallbacks(config: dict[str, Any]) -> bool:
    """Materialize native LiteLLM fallback configuration, not a request router.

    Recomputed from the current inventory and declared routing pools. Physical
    sources only escalate to a strictly larger known input ceiling; public
    routers can recover through their entire declared pool. Largest first avoids
    walking many small models for an already very large request. LiteLLM owns
    token counting, admission, retries, provider calls and fallback execution.
    """
    settings = config["router_settings"]
    capacities: dict[str, int] = {}
    groups: dict[str, str] = {}
    public_pools: dict[str, list[str]] = {}
    for row in config["model_list"]:
        name, params = row["model_name"], row["litellm_params"]
        if params.get("model") == "auto_router/complexity_router":
            tiers = params.get("complexity_router_config", {}).get("tiers", {})
            public_pools[name] = list(
                dict.fromkeys(
                    family
                    for values in tiers.values()
                    for family in (values if isinstance(values, list) else [values])
                    if isinstance(family, str)
                )
            )
            continue
        info = row.get("model_info", {})
        limits = [info.get(key) for key in ("max_input_tokens", "context_window_tokens")]
        limits = [value for value in limits if type(value) is int and value > 0]
        if limits:
            # One fitting credential suffices; actual deployment admission is native.
            capacities[name] = max(capacities.get(name, 0), min(limits))
        groups[name] = info.get("family_group", "")

    pools: dict[str, list[str]] = {}
    for mapping in settings.get("fallbacks", []):
        if isinstance(mapping, dict):
            for source, targets in mapping.items():
                if source in groups and isinstance(targets, list):
                    pools[source] = targets
    # Operator-defined native names can also have a generated public group.
    for name, group in groups.items():
        if name not in pools and group in public_pools:
            pools[name] = public_pools[group]
    pools.update(public_pools)

    fallbacks = []
    for source, universe in pools.items():
        floor = 0 if source in public_pools else capacities.get(source, 0)
        candidates = list(
            dict.fromkeys(
                target
                for target in universe
                if isinstance(target, str) and target != source and capacities.get(target, 0) > floor
            )
        )
        # Stable ties retain the existing provider/priority order within a pool.
        candidates.sort(key=lambda target: -capacities[target])
        fallbacks.append({source: candidates})
    changed = settings.get("context_window_fallbacks") != fallbacks
    settings["context_window_fallbacks"] = fallbacks
    # Keep full candidates for post-compression filtering. The request hook
    # takes at most three eligible targets; native depth is capped at one.
    # max_fallbacks alone does not bound every sibling in a long target list.
    return changed


def build(root: Path, base_config: Path | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    data = load_data(root)
    profiles = normalize_profiles(root, data)
    base_envs = parse_base_envs(base_config)
    tier_profiles = {g: select_profiles(profiles, g) for g in PUBLIC_GROUPS}
    deployments = []
    selected = []
    lane_profiles = {}
    tier_lanes = {g: [] for g in PUBLIC_GROUPS}
    profiles_by_id: dict[str, ModelProfile] = {}
    family_groups_seen: dict[str, set[str]] = {}

    def add_deployments(group: str, p: ModelProfile, *, direct=False) -> None:
        priority = GROUP_BASE_PRIORITY[group] + ACCESS_PENALTY.get(p.access_class, 8) + (p.operator_priority or 1)
        envs = [p.api_key_env_hint] if p.native_deployment else credentials_for(p.provider, root, data, base_envs)
        family = p.native_deployment["model_name"] if direct else family_name(group, p)
        if not p.native_deployment and family in family_groups_seen.get(group, set()):
            return
        rows = make_family_deployments(group, p, envs, priority, data, family=family if direct else None)
        if not rows:
            return
        family_groups_seen.setdefault(group, set()).add(family)
        for dep, info in rows:
            lane = info["quota_lane"]
            if lane in lane_profiles:
                raise ValueError(f"duplicate deployment identity {lane!r}")
            deployments.append(dep)
            lane_profiles[lane] = info
            profiles_by_id[lane] = p
            selected.append(
                {
                    "group": group,
                    "provider": p.provider,
                    "model_id": p.model_id,
                    "family": family,
                    "lane": lane,
                    "route": p.route,
                    "physical_protocol": info["physical_protocol"],
                    "key_env": info["credential_slot"],
                    "fabric_priority": priority,
                    "access_class": p.access_class,
                    "score": round(suitability_score(p, group), 3),
                }
            )
        if not direct and family not in tier_lanes[group]:
            tier_lanes[group].append(family)

    for group, plist in tier_profiles.items():
        for p in plist:
            add_deployments(group, p)
    for p in profiles:
        if p.native_deployment:
            group = "agent-opportunistic" if p.access_class == "trial" else "agent-local-json"
            if eligible_for_group(p, group):
                add_deployments(group, p, direct=True)
    for g in tier_lanes:
        # tier_lanes holds family names; sort by the family's best fabric priority.
        fam_prio = {
            f: min(int(lp["fabric_priority"]) for lp in lane_profiles.values() if lp["family_model_name"] == f)
            for f in tier_lanes[g]
        }
        tier_lanes[g].sort(key=lambda f: (fam_prio[f], f))
        # The structured aliases are optional capability surfaces: if the
        # inventories expose no structured-capable lanes this run, skip them
        # rather than fail the whole fabric. Every other group is mandatory.
        if not tier_lanes[g] and g not in _STRUCTURED_ALIASES:
            raise ValueError(f"no routes selected for {g}")

    degrade = {
        "agent-local-json-fast": ["agent-local-json-fast"],
        "agent-local-json": ["agent-local-json"],
        "agent-fast": ["agent-fast"],
        # The structured aliases degrade ONLY among their own structured lanes —
        # they must never fall sideways into a non-structured fast/general lane,
        # or a schema-constrained request would again silently lose
        # response_format.
        "agent-structured-fast": ["agent-structured-fast", "agent-structured"],
        # The structured aliases degrade ONLY among their own structured lanes —
        # they must never fall sideways into a non-structured fast/general lane,
        # or a schema-constrained request would again silently lose
        # response_format.
        "agent-structured": ["agent-structured", "agent-structured-fast"],
        "agent-structured-reasoning": ["agent-structured-reasoning"],
        "agent-general": ["agent-general", "agent-fast"],
        "agent-code": ["agent-code", "agent-general", "agent-fast"],
        "agent-reasoning": ["agent-reasoning", "agent-code", "agent-general", "agent-fast"],
        "agent-long-context": ["agent-long-context", "agent-reasoning", "agent-general", "agent-fast"],
        "agent-vision": ["agent-vision", "agent-reasoning", "agent-general"],
        "browser": ["browser", "agent-reasoning", "agent-general", "agent-fast"],
        "agent-opportunistic": ["agent-opportunistic"],
    }

    def pool(g: str) -> list[str]:
        # This order is dispatch policy: physical dispatch preserves public
        # tier degradation and model priorities before spreading providers.
        return list(dict.fromkeys(lane for tier in degrade[g] for lane in tier_lanes[tier]))

    smart_tiers = {
        "SIMPLE": pool("agent-fast"),
        "MEDIUM": pool("agent-general"),
        "COMPLEX": pool("agent-code"),
        "REASONING": pool("agent-reasoning"),
    }
    public = [auto_router_entry("smart-agent", smart_tiers, tier_lanes["agent-general"][0], smart=True)]
    for name in PUBLIC_GROUPS:
        lanes = pool(name)
        # Skip the optional structured aliases when no structured lanes resolved this run.
        if not lanes and name in _STRUCTURED_ALIASES:
            continue
        # Native schemas must not be dropped on the public vision alias either.
        # Vision calls may also request response_format=json_schema; the request
        # profiler will admit only physical routes that support both contracts.
        # Keep response_format intact so an unsupported physical route fails instead
        # of returning unconstrained output that only looks like valid JSON.
        public.append(
            auto_router_entry(
                name,
                {t: lanes for t in ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]},
                (tier_lanes[name] or lanes)[0],
                smart=False,
                drop_params=(name not in (_STRUCTURED_ALIASES | {"agent-vision"})),
            )
        )
    # Backwards-compatible names from the existing config.
    public.append(
        auto_router_entry(
            "fast",
            {t: pool("agent-fast") for t in ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]},
            tier_lanes["agent-fast"][0],
            smart=False,
        )
    )
    public.append(
        auto_router_entry(
            "quality",
            {t: pool("agent-reasoning") for t in ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]},
            tier_lanes["agent-reasoning"][0],
            smart=False,
        )
    )

    # Fallback chains are scoped to each public surface's declared degradation path. Exact
    # quota is rechecked at the deployment boundary; we do not let a fast lane jump sideways
    # into vision/browser merely because its numeric priority happens to be close.
    # Family groups consolidate every credential key into one model_name, so fallback
    # edges move from key-lane names to family names: failover to another key happens
    # inside the family (LiteLLM same-model load balancing), and cross-family edges
    # here only engage once the whole family is unavailable.
    family_priorities: dict[str, int] = {}
    family_providers: dict[str, str] = {}
    family_keys: dict[str, set[str]] = {}
    for lane_info in lane_profiles.values():
        fam = lane_info["family_model_name"]
        priority = int(lane_info["fabric_priority"])
        family_priorities[fam] = min(family_priorities.get(fam, 1 << 31), priority)
        family_providers[fam] = lane_info["provider"]
        family_keys.setdefault(fam, set()).add(lane_info["credential_slot"])
    distinct_families = sorted(family_priorities)

    fallbacks = []

    def ordered_fallbacks(family: str, universe: list[str]) -> list[str]:
        # Keep the entire declared pool reachable after Auto Router selects a family.
        # LiteLLM owns traversal, attempt deduplication, retries and exhaustion.
        src_provider = family_providers[family]
        src_priority = family_priorities[family]
        src_keys = family_keys[family]
        ordered = sorted(
            (x for x in universe if x != family),
            key=lambda x: (
                abs(family_priorities[x] - src_priority),
                family_priorities[x],
                family_providers[x] == src_provider,
                not family_keys[x].isdisjoint(src_keys),
                x,
            ),
        )
        chosen = []
        seen_providers = set()
        for x in ordered:
            prov = family_providers[x]
            if prov not in seen_providers:
                chosen.append(x)
                seen_providers.add(prov)
        for x in ordered:
            if x not in chosen:
                chosen.append(x)
        return chosen

    seen_fallback_families = set()
    for group in [g for g in PUBLIC_GROUPS if g != "agent-opportunistic"]:
        universe = pool(group)
        for family in tier_lanes[group]:
            if family in seen_fallback_families:
                continue
            fallbacks.append({family: ordered_fallbacks(family, universe)})
            seen_fallback_families.add(family)
    # Opportunistic families only fail over among themselves; never escape into strict fabric implicitly.
    for family in tier_lanes["agent-opportunistic"]:
        fallbacks.append({family: ordered_fallbacks(family, tier_lanes["agent-opportunistic"])})
        seen_fallback_families.add(family)
    for row in public:
        params = row["litellm_params"]
        tiers = params["complexity_router_config"]["tiers"]
        universe = list(dict.fromkeys(family for families in tiers.values() for family in families))
        default = params["complexity_router_default_model"]
        fallbacks.append({row["model_name"]: [*ordered_fallbacks(default, universe), default]})
    max_fallbacks = 1

    config = {
        "model_list": [*public, *deployments],
        "router_settings": {
            "routing_strategy": "simple-shuffle",
            "enable_weighted_failover": True,
            "enable_pre_call_checks": True,
            "optional_pre_call_checks": ["enforce_model_rate_limits"],
            "redis_host": "os.environ/REDIS_HOST",
            "redis_port": "os.environ/REDIS_PORT",
            "redis_password": "os.environ/REDIS_PASSWORD",
            "num_retries": 2,
            "max_fallbacks": max_fallbacks,
            "timeout": 240,
            "retry_after": 1,
            "retry_policy": {
                "RateLimitErrorRetries": 2,
                "InternalServerErrorRetries": 2,
                "TimeoutErrorRetries": 2,
                "AuthenticationErrorRetries": 0,
                "BadRequestErrorRetries": 0,
            },
            "allowed_fails": 2,
            "cooldown_time": 90,
            "fallbacks": fallbacks,
            "default_fallbacks": [],
        },
        "litellm_settings": {
            "drop_params": True,
            "set_verbose": False,
            "disable_retry_on_max_parallel_request_limit_error": True,
            "enable_json_schema_validation": True,
            "callbacks": [
                "plugins.output_contract_validator.output_contract_validator",
                "plugins.request_profile_router.request_profile_callback",
                "plugins.runtime_resilience.runtime_resilience_callback",
                "plugins.egress.egress_callback",
            ],
            "cache": True,
            "cache_params": {
                "type": "redis",
                "host": "os.environ/REDIS_HOST",
                "port": "os.environ/REDIS_PORT",
                "password": "os.environ/REDIS_PASSWORD",
                "namespace": "agentic",
                "mode": "default_off",
                "ttl": 120,
                "supported_call_types": ["acompletion"],
            },
        },
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            "database_url": "os.environ/DATABASE_URL",
            "max_parallel_requests": 128,
            "global_max_parallel_requests": 256,
        },
    }
    configure_context_window_fallbacks(config)
    from plugins.model_catalog import model_cards

    cards = model_cards(config)
    for row in public:
        card = cards[row["model_name"]]
        row["model_info"].update(
            {
                "max_tokens": card.get("context_window"),
                "max_input_tokens": card.get("max_input_tokens"),
                "max_output_tokens": card.get("max_tokens"),
                "capabilities": card["capabilities"],
            }
        )
    quotas = build_quota_config(data, selected, lane_profiles)
    source_manifest = {}
    for provider, filename in INVENTORY_FILES.items():
        path = root / provider / filename
        d = data[provider]
        source_manifest[provider] = {
            "file": str(path.relative_to(root)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "schema_version": d.get("schema_version"),
            "verified_on": d.get("verified_on"),
            "last_refresh_utc": d.get("last_refresh_utc") or d.get("generated_at"),
        }
    selected_providers = sorted({x["provider"] for x in selected})
    for provider, definition in data.items():
        if definition.get("_custom"):
            source_manifest[provider] = {
                "file": "custom_providers.json",
                "format": "litellm-model-list",
                "definition_sha256": hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest(),
            }
    all_inventory_providers = sorted(data)
    report = {
        "schema_version": 2,
        "target_litellm": "latest",
        "source_root": str(root),
        "inventory_sources": source_manifest,
        "selection_policy": {
            "source_of_truth": "provider JSON inventories + gemini_lane_config operator policy",
            "trial_in_smart_agent": False,
            "semantic_cache": False,
            "background_health_checks": "selective-monitoring-only",
            "derived_capacity_is_hard_quota": False,
            "disabled_providers": {"vercel": "payment-method requirement outside free-only policy"},
            "opencode_session_scope": "persistent_per_actual_credential",
            "gemini_quota_topology": "one independent project per configured credential; aliases share the same pool",
        },
        "credential_topology": {
            p: credentials_for(p, root, data, base_envs) for p in sorted({x["provider"] for x in selected})
        },
        "tier_models": {
            g: [asdict(p) | {"score": round(suitability_score(p, g), 3)} for p in tier_profiles[g]]
            for g in PUBLIC_GROUPS
        },
        "deployments": selected,
        "text_task_exclusions": [
            {"provider": p.provider, "model_id": p.model_id, "reason": p.text_exclusion_reason}
            for p in profiles
            if not p.general_text_eligible
        ],
        "inventory_counts": {
            "eligible_chat_profiles": len(profiles),
            "providers_with_eligible_chat": sorted({p.provider for p in profiles}),
            "selected_providers": selected_providers,
            "not_selected_or_no_eligible_chat": sorted(set(all_inventory_providers) - set(selected_providers)),
        },
    }
    apply_monitoring_policy(config, quotas, report)
    from gateway_safety_config import configure_optional_compression, configure_request_safety

    configure_request_safety(config, quotas)
    configure_optional_compression(config)
    from gateway_native_quotas import configure_native_quota_routing

    configure_native_quota_routing(config)
    configure_context_window_fallbacks(config)
    # A public vision request may carry a strict native JSON schema. Normal
    # and context-window native failover must never select a family whose
    # physical deployments are not all image/schema compatible.
    from gateway_vision_contract import configure_agent_vision_contract

    configure_agent_vision_contract(config, quotas)
    return config, quotas, report


def _request_capacity_per_day(rule: dict[str, Any]) -> float | None:
    if rule.get("metric") != "requests":
        return None
    try:
        limit = float(rule.get("limit"))
    except (TypeError, ValueError):
        return None
    if rule.get("window") == "calendar" and rule.get("calendar") == "day":
        return limit
    if rule.get("window") == "rolling":
        try:
            seconds = float(rule.get("window_seconds"))
            return limit * 86400.0 / seconds if seconds > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def apply_monitoring_policy(config: dict[str, Any], quotas: dict[str, Any], report: dict[str, Any]) -> None:
    """Enable cheap synthetic health monitoring only where the inventories support it.

    Health probes are real provider calls. The strict default is therefore:
    * only permanent/account-confirmed free capacity;
    * only lanes with source-derived hard request capacity >= 10K requests/day equivalent;
    * no USD/Neuron-budgeted lanes;
    * no unknown-limit lanes, previews, included-credit, or trial/dev lanes;
    * no Gemini/OpenCode native probes outside the deployment-admission path.

    Everything else is observed through real traffic + Prometheus + the catalog-change callback.
    """
    min_requests_per_day = 10_000.0
    enabled: list[str] = []
    disabled: dict[str, str] = {}
    probed_physical_routes: set[tuple[str, str, str]] = set()
    pools = quotas.get("pools", {})
    model_pools = quotas.get("model_pools", {})
    lane_profiles = quotas.get("lane_profiles", {})

    for entry in config.get("model_list", []):
        info = entry.get("model_info") or {}
        lane = info.get("quota_lane")
        if not lane:
            continue
        access = str(info.get("access_class") or "")
        reason = None
        if info.get("provider") in {"gemini", "opencode"}:
            # Native synthetic health calls are not the audited Router deployment
            # path. Do not spend quota or bypass the session/egress admission hooks.
            reason = "requires credential session/region admission; observe real routed traffic instead"
        if reason is None and access not in {"zero_cost", "account_confirmed_free"}:
            reason = f"access_class={access or 'unknown'}"
        rules = [r for pid in model_pools.get(lane, []) for r in (pools.get(pid, {}) or {}).get("limits", [])]
        if reason is None and any(r.get("metric") in {"usd", "neurons"} for r in rules):
            reason = "budgeted quota metric"
        request_caps = [v for r in rules if (v := _request_capacity_per_day(r)) is not None]
        if reason is None and not request_caps:
            reason = "unknown/no source-derived hard request capacity"
        if reason is None and min(request_caps) < min_requests_per_day:
            reason = f"scarce request capacity < {int(min_requests_per_day)}/day equivalent"
        physical = (
            str(info.get("provider") or ""),
            str(info.get("inventory_model_id") or ""),
            str(info.get("credential_slot") or ""),
        )
        if reason is None and physical in probed_physical_routes:
            reason = "duplicate public-tier lane for an already-probed provider/model/credential"
        if reason is None:
            probed_physical_routes.add(physical)

        # Health checks are chat probes for this fabric. Keep them tiny and bounded.
        info["mode"] = "chat"
        info["health_check_timeout"] = 45
        caps = (lane_profiles.get(lane) or {}).get("capabilities") or {}
        info["health_check_max_tokens"] = 32 if caps.get("reasoning") else 8
        if reason:
            info["disable_background_health_check"] = True
            info["health_check_policy_reason"] = reason
            disabled[lane] = reason
        else:
            info["disable_background_health_check"] = False
            info["health_check_policy_reason"] = "source-derived generous permanent free capacity"
            enabled.append(lane)

    general = config.setdefault("general_settings", {})
    general.update(
        {
            "background_health_checks": True,
            "health_check_interval": 21600,
            "health_check_details": True,
            # Health checks are monitoring-only by default. Real-traffic cooldown/fallback remains
            # the authoritative routing signal for this quota-sensitive fabric.
            "enable_health_check_routing": False,
            "health_check_ignore_transient_errors": True,
            "health_check_skip_disabled_background_models": True,
        }
    )
    llm_settings = config.setdefault("litellm_settings", {})
    llm_settings.setdefault("request_timeout", 120)
    callbacks = llm_settings.setdefault("callbacks", [])
    for cb in ["prometheus", "plugins.provider_change_detector.provider_change_detector"]:
        if cb not in callbacks:
            callbacks.append(cb)

    report["monitoring_policy"] = {
        "prometheus": True,
        "catalog_change_detector": True,
        "background_health_checks": True,
        "health_check_interval_seconds": 21600,
        "health_check_routing": False,
        "health_check_ignore_transient_errors": True,
        "minimum_source_derived_request_capacity_per_day": int(min_requests_per_day),
        "enabled_lane_count": len(enabled),
        "disabled_lane_count": len(disabled),
        "enabled_lanes": enabled,
        "disabled_reasons": disabled,
        "note": "Synthetic checks are real calls. Runtime traffic + Prometheus monitors all other lanes without probe spend.",
    }
    report["network_egress_policy"] = {
        "mode": "credential_affine_verified_egress",
        "identity_source": "generated quota_credential / credential_slot metadata",
        "model_registry_duplicated": False,
        "sticky_per_credential": True,
        "provider_429_rotates_egress": False,
        "transport_hook": "plugins.egress.egress_callback",
        "default_enabled": True,
        "gemini_region_policy": "warp_egress/gemini_regions.json",
        "gemini_region_evidence": "two HTTPS reflectors through the exact proxy; fresh country and IP agreement",
        "gemini_unverified_exit_fail_open": False,
        "target_litellm": "latest",
    }

    # --- Safety assertion: agent-structured-fast must have ≥ 2 verified json_schema families ---
    # Find lanes by public_tier value; derive route_contract from the serialized model_info.
    fast_structured_families: set[str] = set()
    has_any_route_contract = False
    for m in config.get("model_list", []):
        info = m.get("model_info") or {}
        if info.get("public_tier") != "agent-structured-fast":
            continue
        rc = info.get("route_contract") or {}
        if rc:
            has_any_route_contract = True
        sc = rc.get("structured_output", {}).get("json_schema", {})
        if sc.get("support") in GOOD_SCHEMA_SUPPORT:
            fast_structured_families.add(f"{info.get('provider', '?')}:{sc.get('enforcement', 'unknown')}")
    # Only enforce the ≥ 2 families rule when at least 2 different providers have
    # migrated (have route_contract in their model_info).  Single-provider migration
    # is expected during the rollout; the check kicks in once a second provider joins.
    migrated_providers: set[str] = set()
    for m in config.get("model_list", []):
        info = m.get("model_info") or {}
        if info.get("public_tier") == "agent-structured-fast" and info.get("route_contract"):
            migrated_providers.add(info.get("provider", "?"))
    if len(migrated_providers) >= 2 and len(fast_structured_families) < 2:
        raise SystemExit(
            f"ABORT: agent-structured-fast has only {len(fast_structured_families)} "
            f"verified json_schema families ({fast_structured_families}); "
            f"need ≥ 2 independent families.  Add or verify a provider before "
            f"regenerating."
        )


def env_example(config: dict[str, Any]) -> str:
    text = yaml.safe_dump(config, sort_keys=False)
    envs = sorted(set(re.findall(r"os\.environ/([A-Z0-9_]+)", text)))
    extras = [
        "# Legacy name retained as lane metadata; quota guard is removed.",
        "PROVIDER_QUOTA_CONFIG=/app/provider_quotas.generated.json",
        "PROVIDER_CHANGE_PREFIX=litellm:catalog_change",
        "PROVIDER_CHANGE_WINDOW_SECONDS=900",
        "PROVIDER_CHANGE_STATE_TTL_SECONDS=604800",
        "REDIS_URL=",
        "REDIS_DB=0",
        "# Credential-affine verified egress (required for Gemini):",
        "EGRESS_ENABLED=true",
        "EGRESS_ALLOWED_BACKENDS=singbox,raw_proxy,openvpn",
        "WARP_EGRESS_REDIS_URL=redis://redis:6379/0",
        "WARP_EGRESS_REDIS_PREFIX=litellm:warp_egress:v1",
        "WARP_EGRESS_FINGERPRINT_SECRET=",
        "WARP_EGRESS_ADMIN_TOKEN=",
        "WARP_EGRESS_FAIL_OPEN=false",
        "WARP_EGRESS_FAILURE_THRESHOLD=3",
        "WARP_EGRESS_HEALTH_INTERVAL_SECONDS=30",
        "WARP_EGRESS_REQUIRE_UNIQUE_EXIT=true",
        "WARP_EGRESS_EXTERNAL_IP_URL=https://ifconfig.co/json",
        "WARP_EGRESS_REQUIRE_EXTERNAL_IP=true",
        "WARP_EGRESS_EXTERNAL_VERIFY_INTERVAL_SECONDS=300",
        "# Multi-source egress pool capacity (VPNGate/raw-proxy pool). Leave commented",
        "# to derive from EGRESS_LITELLM_CONFIG credentials; uncomment to override.",
        "# EGRESS_LITELLM_CONFIG=/app/config.yaml",
        "# EGRESS_TARGET_UNIQUE_EXITS=120",
        "# EGRESS_DESIRED_HEALTHY_EXITS=144",
        "# EGRESS_CANDIDATE_WORKERS=220",
        "# Optional built-in LiteLLM alerting:",
        "# SLACK_WEBHOOK_URL=",
        "# ALERTING_WEBHOOK_URL=",
        "# GRAFANA_ADMIN_PASSWORD=",
    ]
    lines = [
        "# Generated from the LiteLLM config. Fill only the credentials/services you actually use.",
        "# Upstream runtime; omit overrides to use these Compose defaults:",
        "# LITELLM_IMAGE=ghcr.io/berriai/litellm:latest",
        "# LITELLM_RUNTIME_IMAGE=applypilot-litellm:latest",
        "# WARP_EGRESS_* are legacy state/secret names, not a Cloudflare backend.",
    ]
    if any(e.startswith("CLOUDFLARE_WORKERS_AI_OPENAI_BASE") for e in envs):
        lines.extend(
            [
                "# Shared account for all slots unless a per-slot account is supplied:",
                "CLOUDFLARE_ACCOUNT_ID=",
                "CLOUDFLARE_WORKERS_AI_OPENAI_BASE=",
                "# Optional: when a numbered key belongs to a different account, set",
                "# its matching account ID. Never put actual tokens in generated files.",
            ]
        )
        lines.extend(f"CLOUDFLARE_ACCOUNT_ID_{n}=" for n in range(1, 8))
    for e in envs:
        # Resolved internally from account IDs by gateway_cloudflare_auth.
        if e.startswith("CLOUDFLARE_WORKERS_AI_OPENAI_BASE"):
            continue
        lines.append(f"{e}=")
    extras.extend(
        [
            "# Interactive request/stream safety; includes routing, retries and stream consumption.",
            "GATEWAY_REQUEST_DEADLINE_SECONDS=180",
            "GATEWAY_STREAM_IDLE_SECONDS=60",
            "# Official Headroom sidecar is included in the main Compose stack by default.",
            "GATEWAY_HEADROOM_ENABLED=true",
            "HEADROOM_API_BASE=http://headroom:8787",
            "# Unified monitoring automatically uses LITELLM_MASTER_KEY from this file.",
            "# Optional dedicated token (must be accepted by LiteLLM /metrics):",
            "# LITELLM_METRICS_TOKEN=",
            "# Gemini geo observations; no model calls are used for geography:",
            "GEMINI_EGRESS_COUNTRY_TTL_SECONDS=600",
            "GEMINI_EGRESS_GEO_CONCURRENCY=4",
            "# OpenCode sessions are random once per actual credential, persistent in Redis.",
            "# Do not supply or rotate session headers from the application.",
        ]
    )
    lines.extend(extras)
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers-root", type=Path, required=True)
    ap.add_argument("--base-config", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    config, quotas, report = build(args.providers_root, args.base_config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "# GENERATED from supplied provider JSON inventories.\n# Target: unmodified upstream LiteLLM :latest.\n# Monitoring: Prometheus + selective background health checks + catalog-change callback.\n"
        "# Credential/IP independence must be verified in real egress; shared provider limits may span keys and models.\n"
        "# Do not hand-edit generated lane metadata; change the inventories/operator policy or generator instead.\n\n"
    )
    (args.out_dir / "litellm.yaml").write_text(header + yaml.safe_dump(config, sort_keys=False, width=140))
    (args.out_dir / "provider_quotas.generated.json").write_text(json.dumps(quotas, indent=2, sort_keys=True) + "\n")
    (args.out_dir / "selection-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (args.out_dir / ".env.example").write_text(env_example(config))


if __name__ == "__main__":
    main()
