"""LiteLLM YAML fragment helpers.

Nearly every updater has a ``yaml_quote`` (``json.dumps`` for a safe double-
quoted scalar) and an ad-hoc ``litellm_yaml``/``yml``/``yaml`` model_list
emitter. The emitter keeps the provider-specific bits (api_base, api_key_env,
per-model comments) in the caller, but the scalar quoting and the standard
``- model_name: <id>`` + ``litellm_params:`` block are shared here.
"""
from __future__ import annotations

import json


def yaml_quote(value: object) -> str:
    """Render ``value`` as a double-quoted YAML scalar via JSON.

    ``json.dumps`` produces valid double-quoted YAML for strings (escaping
    backslashes/quotes/newlines), which is what the inlined ``yaml_quote`` /
    ``yaml_scalar`` helpers all did.
    """
    return json.dumps(value)


def emit_model_entry(
    model_id: str,
    *,
    api_base: str,
    api_key_env: str,
    prefix_model: str = "openai/",
    extra_params: dict[str, object] | None = None,
    comments: list[str] | None = None,
) -> list[str]:
    """Emit one LiteLLM ``- model_name:`` deployment block (list of lines).

    Produces:
        - model_name: "<model_id>"
          litellm_params:
            model: "openai/<model_id>"
            api_base: "<api_base>"
            api_key: os.environ/<api_key_env>
            ...
        [<comments> as `    # ...` lines]
    """
    lines = [
        f"  - model_name: {yaml_quote(model_id)}",
        "    litellm_params:",
        f"      model: {yaml_quote(prefix_model + model_id)}",
        f"      api_base: {yaml_quote(api_base)}",
        f"      api_key: os.environ/{api_key_env}",
    ]
    if extra_params:
        for key, value in extra_params.items():
            lines.append(f"      {key}: {value}")
    for comment in comments or []:
        lines.append(f"    # {comment}")
    return lines
