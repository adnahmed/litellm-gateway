#!/usr/bin/env python3
"""Static native-limit audit. Retained pool metadata is not an active guard."""
from __future__ import annotations

from audit_native_quotas import inspect, ROOT

if __name__ == '__main__':
    state = inspect(ROOT)
    for field in ('physical_deployments', 'families', 'physical_credential_identities',
                  'native_deployments_with_parallel_cap', 'native_deployments_with_rpm',
                  'native_deployments_with_tpm', 'informational_legacy_quota_pools',
                  'unmapped_scope_counts'):
        print(f'{field}={state[field]}')
    print('Native per-deployment limits do not multiply shared-account or per-IP quotas.')
