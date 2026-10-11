"""Backend-neutral credential-affine proxy egress.

The package name is retained for import and deployment compatibility; it does
not select Cloudflare WARP. Backend policy is controlled by EGRESS_ALLOWED_BACKENDS.
"""

from .context import current_egress, EgressContext, clear_egress, set_egress

__all__ = ["current_egress", "EgressContext", "clear_egress", "set_egress"]
