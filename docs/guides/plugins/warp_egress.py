"""Thin re-export loader for the credential-affine WARP egress callback.

The canonical, self-contained implementation lives in this same bundle at
``warp_egress/callback.py`` (vendored from the standalone litellm-proxy repo,
which is the source of truth). This module keeps the
``plugins.warp_egress.warp_egress_callback`` config reference working without
duplicating the logic here.
"""

from warp_egress.callback import warp_egress_callback

__all__ = ["warp_egress_callback"]
