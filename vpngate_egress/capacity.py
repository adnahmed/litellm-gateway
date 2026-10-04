"""Capacity derivation shared by the pool and the controller.

The source of truth for the number of egress exits we need is the generated LiteLLM
config: the count of *distinct* ``os.environ/KEY`` api_key references across
``model_list``. Multiple model deployments that reuse the same key (e.g. several Gemini
routes all on ``GEMINI_KEY_1``) are ONE egress identity, since they share the credential
that would otherwise be rate-limited from a single exit IP.

Env vars only *override* the calculated value; they are never the default.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=8)
def _count_config(path: str, mtime_ns: int, size: int) -> int:
    # Signature is part of the key: a changed generated config is re-read.
    # Never cache environment overrides or provider secret values.
    raw = Path(path).read_text(encoding="utf-8")
    config = yaml.safe_load(raw) or {}

    credentials = {
        api_key.removeprefix("os.environ/")
        for deployment in config.get("model_list", [])
        if isinstance(
            api_key := deployment.get("litellm_params", {}).get("api_key"),
            str,
        )
        and api_key.startswith("os.environ/")
    }
    credentials.update(
        slot for deployment in config.get('model_list', [])
        if isinstance(slot := deployment.get('model_info', {}).get('credential_slot'), str)
        and slot.startswith('public:')
    )

    return len(credentials)


def count_required_egress_exits(config_path: str) -> int:
    path = Path(config_path)
    try:
        stat = path.stat()
        return _count_config(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        logging.getLogger(__name__).warning(
            "LiteLLM config not found at %s; no credential-derived capacity", config_path)
        return 0


def target_unique_exits() -> int:
    override = os.getenv("EGRESS_TARGET_UNIQUE_EXITS")

    if override is not None and override.strip():
        return int(override)

    path = os.getenv(
        "EGRESS_LITELLM_CONFIG",
        "/app/config.yaml",
    )

    calculated = count_required_egress_exits(path)

    if calculated <= 0:
        raise RuntimeError(
            f"could not derive egress capacity from LiteLLM config {path!r}"
        )

    return calculated
