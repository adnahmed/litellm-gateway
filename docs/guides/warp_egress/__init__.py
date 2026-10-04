"""Credential-affine Cloudflare WARP egress support for the LiteLLM Agent Fabric."""

from .context import current_egress, EgressContext, clear_egress, set_egress

__all__ = ["current_egress", "EgressContext", "clear_egress", "set_egress"]
