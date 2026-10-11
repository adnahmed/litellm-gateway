#!/usr/bin/env python3
"""Offline audit: compare retained provider quota metadata to native deployments.

This reports unsupported shared/hourly/daily/credit scopes; it does NOT
claim that a configured per-deployment RPM/TPM is a hard, pooled quota.
No API calls, secrets, redis writes or provider probes.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def inspect(root: Path):
    config = yaml.load((root / 'litellm.yaml').read_text(encoding='utf-8'),
                       Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    quotas = json.loads((root / 'provider_quotas.generated.json').read_text(encoding='utf-8'))
    profiles = quotas.get('lane_profiles') or {}
    native = [row for row in config['model_list'] if row.get('model_info', {}).get('quota_lane')]
    names = [row['model_info']['quota_lane'] for row in native]
    if len(names) != len(set(names)) or set(names) != set(profiles):
        raise ValueError('Physical lane identities no longer match the inventory')
    pools = quotas.get('pools') or {}
    consumers = defaultdict(set)
    for lane, pool_ids in (quotas.get('model_pools') or {}).items():
        for pool_id in pool_ids:
            consumers[pool_id].add(lane)
    unsupported = Counter()
    by_provider = Counter()
    for pool_id, pool in pools.items():
        rules = pool.get('limits') or []
        if not rules:
            continue
        by_provider[pool_id.split(':', 1)[0]] += 1
        lanes = consumers[pool_id]
        if len(lanes) != 1:
            unsupported['shared_across_deployments'] += 1
        if any(r.get('window') != 'rolling' or r.get('window_seconds') != 60 for r in rules):
            unsupported['non_minute_window'] += 1
        if any(r.get('metric') not in {'requests', 'tokens'} for r in rules):
            unsupported['credits_or_separate_token_accounting'] += 1
    for row in native:
        params = row.get('litellm_params') or {}
        if params.get('max_parallel_requests') is None:
            raise ValueError('Missing native max_parallel_requests on lane ' + row['model_info']['quota_lane'])
    return {
        'physical_deployments': len(native),
        'physical_credential_identities': len(set(quotas.get('lane_credentials', {}).values())),
        'families': len(quotas.get('families') or {}),
        'native_deployments_with_rpm': sum('rpm' in x['litellm_params'] for x in native),
        'native_deployments_with_tpm': sum('tpm' in x['litellm_params'] for x in native),
        'native_deployments_with_parallel_cap': sum('max_parallel_requests' in x['litellm_params'] for x in native),
        'informational_legacy_quota_pools': len(pools),
        'pools_with_rules': sum(bool(x.get('limits')) for x in pools.values()),
        'unmapped_scope_counts': dict(unsupported),
        'note': 'Retained pool metadata is NOT enforced by the retired quota guard. Native deployment RPM/TPM and cooldowns do not enforce shared account/IP or hourly/daily/credit pools.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--strict', action='store_true', help='Return exit code 2 when native parity is incomplete')
    args = parser.parse_args()
    result = inspect(args.root)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for key, value in result.items():
            print(f'{key}: {value}')
    if args.strict and any(result['unmapped_scope_counts'].values()):
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
