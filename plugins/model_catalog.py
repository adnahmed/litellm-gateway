"""Public model metadata derived from the same pinned revision as inference."""
from collections import defaultdict


def positive(value):
    return value if type(value) is int and value > 0 else None


def model_cards(config):
    groups = defaultdict(list)
    aliases = {}
    for row in config.get("model_list", []):
        params = row.get("litellm_params") or {}
        if params.get("model") == "auto_router/complexity_router":
            tiers = (params.get("complexity_router_config") or {}).get("tiers") or {}
            aliases[row["model_name"]] = list(dict.fromkeys(name for names in tiers.values() for name in names))
        else:
            groups[row["model_name"]].append(row.get("model_info") or {})
    cards = {}
    for name in [*groups, *aliases]:
        routed = name in aliases
        members = [info for family in aliases[name] for info in groups[family]] if routed else groups[name]
        known = [info for info in members if positive(info.get("context_window_tokens"))]
        context = (max if routed else min)(info["context_window_tokens"] for info in known) if known else None
        budget_members = [info for info in known if info["context_window_tokens"] == context] if routed else members
        outputs = [positive(info.get("max_output_tokens")) for info in budget_members]
        inputs = [positive(info.get("max_input_tokens")) for info in budget_members]
        output = min(outputs) if outputs and all(outputs) else None
        input_limit = min(inputs) if inputs and all(inputs) else None
        capabilities = {}
        for key in ("reasoning", "vision", "tools", "streaming", "structured"):
            values = [(info.get("capabilities") or {}).get(key) for info in members]
            capabilities[key] = any(value is True for value in values) if routed else bool(values) and all(value is True for value in values)
        card = {
            "name": name,
            "metadata_status": "known" if context and len(known) == len(members) else "partial" if context else "unknown",
            "routing_mode": "auto" if routed else "explicit",
            "capabilities": capabilities,
            "supported_parameters": ["include_reasoning"] if capabilities["reasoning"] else [],
            "architecture": {"input_modalities": ["text", "image"] if capabilities["vision"] else ["text"]},
            "top_provider": {},
        }
        if context:
            card.update(context_window=context, contextWindow=context, context_length=context)
            card["top_provider"]["context_length"] = context
        if output:
            card.update(max_tokens=output, maxTokens=output, max_output_tokens=output)
            card["top_provider"]["max_completion_tokens"] = output
        if input_limit:
            card["max_input_tokens"] = input_limit
        cards[name] = card
    return cards


def enrich_models(payload, config):
    cards = model_cards(config)
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        for row in payload["data"]:
            if isinstance(row, dict) and row.get("id") in cards:
                card = cards[row["id"]]
                row.update(card)
                if card["routing_mode"] == "auto":
                    # API discovery gives agents a practical per-turn default,
                    # not a physical maximum that consumes their entire context.
                    # Explicit requests and physical families keep actual limits.
                    physical = card.get("max_output_tokens")
                    context = card.get("context_window")
                    if physical and context and context > 1:
                        default = min(16384, physical, max(1, context // 4))
                        row["max_available_output_tokens"] = physical
                        row["maxTokens"] = default
                        row["max_tokens"] = default
                        row["max_output_tokens"] = default
                        row["top_provider"] = {**card["top_provider"], "max_completion_tokens": default}
                        row["output_budget_semantics"] = "recommended_per_turn_not_physical_limit"
    return payload
