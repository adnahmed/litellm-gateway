"""Shared route-level output contract schema for provider inventories.

Every provider updater emits a ``route_contract`` alongside the legacy
``capabilities`` booleans.  The generator reads ``route_contract`` for
eligibility decisions; legacy fields remain for one transition cycle.

A ``route_contract`` describes what the *exact* route (provider + API base
+ endpoint + model + adapter + serving config) can actually enforce, not
what a catalog or gateway *claims* to support.
"""
from __future__ import annotations

from typing import Any

SUPPORT_STATES = frozenset({
    "verified",
    "documented",
    "reported",
    "inferred",
    "unknown",
    "unsupported",
    "observed_failed",
})


def capability(
    support: str = "unknown",
    *,
    wire: str | None = None,
    enforcement: str = "unknown",
    streaming: bool | None = None,
    source: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Build a single structured-output capability entry.

    Parameters
    ----------
    support:
        One of SUPPORT_STATES.  Meaning is strict:

        * verified        — passed a live contract probe on this precise route
        * documented      — current official documentation says supported
        * reported        — a model catalog or gateway endpoint claims it
        * inferred        — derived from model name, description, or param presence
        * unknown         — no evidence either way
        * unsupported     — official documentation says it is unsupported
        * observed_failed — a live contract test failed
    wire:
        The wire-format identifier, e.g.
        ``response_format.json_object``, ``response_format.json_schema``,
        ``guided_json``, ``openai_tools``.
    enforcement:
        How strictly the provider enforces the schema.  Common values:

        * json_syntax          — guarantees parseable JSON, not schema shape
        * best_effort          — provider tries but may violate in edge cases
        * strict               — provider rejects non-conforming output
        * constrained          — guided decoding / constrained generation
        * native_constrained   — native server-side schema enforcement
        * provider_validated   — provider validates against the schema
        * gateway_validated    — gateway validates before forwarding
        * forced_tool_validated — schema enforced through forced tool call
        * backend_dependent    — enforcement depends on the serving backend
        * none                 — no enforcement at all
        * unknown
    streaming:
        Whether streaming is supported for this capability.  ``None`` means
        unknown.
    source:
        URL or reference documenting this capability.
    note:
        Free-text clarification.
    """
    if support not in SUPPORT_STATES:
        raise ValueError(
            f"invalid capability support state: {support!r}; "
            f"must be one of {sorted(SUPPORT_STATES)}"
        )
    return {
        "support": support,
        "wire": wire,
        "enforcement": enforcement,
        "streaming": streaming,
        "source": source,
        "note": note,
    }


def route_contract(
    *,
    protocol: str,
    json_object: dict[str, Any] | None = None,
    json_schema: dict[str, Any] | None = None,
    forced_tool_schema: dict[str, Any] | None = None,
    tools: dict[str, Any] | None = None,
    reasoning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete route-level output contract.

    Parameters
    ----------
    protocol:
        The wire protocol, e.g. ``openai_chat``, ``openai_responses``,
        ``gemini``, ``anthropic_messages``.
    json_object:
        Contract for ``response_format.type = json_object``.
    json_schema:
        Contract for ``response_format.type = json_schema``.
    forced_tool_schema:
        Contract for forced-tool structured output
        (``tools`` + ``tool_choice``).
    tools:
        Tool-calling capability summary.
    reasoning:
        Reasoning/thinking capability summary.
    """
    return {
        "version": "1.0",
        "protocol": protocol,
        "structured_output": {
            "json_object": json_object or capability(),
            "json_schema": json_schema or capability(),
            "forced_tool_schema": forced_tool_schema or capability(),
        },
        "tools": tools or {
            "support": "unknown",
            "tool_choice_auto": "unknown",
            "tool_choice_required": "unknown",
            "tool_choice_named": "unknown",
        },
        "reasoning": reasoning or {
            "supported": None,
            "default": "unknown",
            "minimum": "unknown",
            "can_disable": None,
            "disable_wire": None,
            "response_fields": [],
            "shares_completion_budget": None,
        },
    }
