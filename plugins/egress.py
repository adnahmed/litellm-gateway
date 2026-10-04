"""Backend-neutral callback entrypoint; WARP backend is retired.

The legacy module remains the shared lease/transport implementation so existing
Redis identity, quota accounting, and monitoring do not get silently reset.
"""
from warp_egress.callback import warp_egress_callback as egress_callback

__all__ = ["egress_callback"]
