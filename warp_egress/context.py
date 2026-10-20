from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class EgressContext:
    credential_id: str
    credential_slot: str
    worker_id: str
    proxy_url: str
    exit_ip: str | None = None


current_egress: ContextVar[EgressContext | None] = ContextVar(
    "litellm_warp_egress_context",
    default=None,
)

request_egress: ContextVar[dict[str, EgressContext] | None] = ContextVar(
    'litellm_request_egress_bindings', default=None,
)


def set_egress(context: EgressContext) -> None:
    current_egress.set(context)


def clear_egress() -> None:
    current_egress.set(None)
