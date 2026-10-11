#!/usr/bin/env python3
"""Check installed LiteLLM/router interfaces and egress shim without model calls.

The old custom quota-backend Redis/accounting tests are intentionally retired.
"""
from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check():
    from gateway_compat import check_gateway_interfaces
    from gateway_native_quotas import has_legacy_quota_hooks
    from gateway_runtime import documents
    from warp_egress.transport_patch import install_transport_patch
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    root = Path(__file__).resolve().parents[1]
    check_gateway_interfaces()
    config, _ = documents(root)
    if has_legacy_quota_hooks(config):
        raise RuntimeError('Legacy quota hooks remain in checked-in config')
    settings = config['router_settings']
    if not settings.get('enable_pre_call_checks') or 'enforce_model_rate_limits' not in settings.get('optional_pre_call_checks', []):
        raise RuntimeError('Native deployment rate-limit admission is disabled')
    install_transport_patch()
    if (AsyncHTTPHandler.client.fget.__name__ != 'async_client_getter'
            or HTTPHandler.client.fget.__name__ != 'sync_client_getter'):
        raise RuntimeError('Credential-affine transport shim is missing')
    print('PASS: native LiteLLM routing settings and egress integration available')
    print('NOTE: no shared/hourly/daily/credit quota enforcement is implied by this check')


if __name__ == '__main__':
    try:
        check()
    except Exception as exc:
        print('FAIL:', type(exc).__name__, str(exc)[:200], file=sys.stderr)
        sys.exit(1)
