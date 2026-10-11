"""Request capacity checks using the gateway's existing lane metadata.

Unknown limits remain unknown. These estimates do not overwrite the provider
catalog, truncate history, or infer a provider limit from Pi's context budget.
"""
from __future__ import annotations


def positive_int(value):
    return value if type(value) is int and value > 0 else None


def requested_output_tokens(request):
    # Match Chat Completions, Responses and Anthropic Messages without allowing
    # a smaller legacy field to conceal a larger explicit output reservation.
    values = [positive_int(request.get(key)) for key in
              ("max_completion_tokens", "max_tokens", "max_output_tokens")]
    return max((value for value in values if value is not None), default=None)


def capacity_reasons(lane, prompt_tokens, output_tokens):
    """Return proven mismatches; total context includes the output reservation."""
    reasons = []
    prompt = positive_int(prompt_tokens)
    requested = positive_int(output_tokens)
    input_limit = positive_int(lane.get("max_input_tokens"))
    context_limit = positive_int(lane.get("context_window_tokens")) or positive_int(lane.get("max_tokens"))
    output_limit = positive_int(lane.get("max_output_tokens"))
    if requested and output_limit and requested > output_limit:
        reasons.append("output_limit: requested output exceeds deployment maximum")
    if prompt and input_limit and prompt > input_limit:
        reasons.append("input_limit: prompt exceeds deployment input ceiling")
    # Use the same default reservation as quota admission. A caller-specified
    # value is never enlarged or reduced here.
    reserve = requested if requested is not None else min(4096, output_limit or 4096)
    if prompt and context_limit and prompt + reserve > context_limit:
        reasons.append("input_limit: prompt plus output reservation exceeds deployment context window")
    return reasons


def capacity_error(model, reasons):
    """Keep context errors typed so LiteLLM's native context fallbacks can run."""
    import litellm
    is_context = any(reason.startswith("input_limit:") for reason in reasons)
    error_type = litellm.ContextWindowExceededError if is_context else litellm.BadRequestError
    code = "context_length_exceeded" if is_context else "max_output_tokens_exceeded"
    error = error_type(
        message="Request cannot fit this deployment: " + "; ".join(reasons) + " [" + code + "]",
        model=str(model), llm_provider="gateway_capacity",
    )
    error._applypilot_error_code = code
    error._applypilot_pre_transmission = True
    return error
