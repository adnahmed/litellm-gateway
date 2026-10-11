"""Offline-provider smoke check for native LiteLLM context recovery.

Run inside the gateway image. Uses synthetic text, native pre-call checks and
LiteLLM's documented mock_response feature. No real keys, provider inference,
Redis writes, persistent session changes or source patches. Not a gateway hook.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from importlib.metadata import version
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_saved_config(path: Path) -> None:
    import yaml
    from generate_from_inventories import configure_context_window_fallbacks

    with path.open(encoding='utf-8') as handle:
        config = yaml.load(handle, Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))
    if configure_context_window_fallbacks(config):
        raise RuntimeError('Saved configuration lacks the current generated context fallback policy')
    if config['router_settings'].get('enable_pre_call_checks') is not True:
        raise RuntimeError('Native pre-call checks are disabled')
    count = len(config['router_settings']['context_window_fallbacks'])
    print(f'PASS: saved runtime configuration has {count} native context fallback mappings', flush=True)


async def verify(full_size: bool) -> None:
    import litellm
    from generate_from_inventories import configure_context_window_fallbacks
    from plugins import gateway_revision
    from plugins.request_profile_router import RequestProfileCallback

    print('Installed LiteLLM:', version('litellm'), '(informational; not pinned)', flush=True)
    required = {'context_window_fallbacks', 'enable_pre_call_checks'}
    if not required.issubset(set(litellm.Router.get_valid_args())):
        raise RuntimeError('Installed Router does not expose the required native fallback settings')
    scale = 100 if full_size else 1
    small_limit, large_limit = 1600 * scale, 10000 * scale
    small, large, alias = 'check-small', 'check-large', 'check-auto'
    rows = []
    lanes = {}
    for name, count, limit in ((small, 7, small_limit), (large, 1, large_limit)):
        for index in range(count):
            lane = f'{name}:{index}'
            info = {'id': lane, 'max_input_tokens': limit, 'context_window_tokens': limit,
                    'max_output_tokens': 1024, 'family_model_name': name,
                    'family_group': alias, 'quota_lane': lane}
            # gpt-4o is only a known tokenizer fixture here. These test limits
            # and mock responses do not assert any real provider capability.
            rows.append({'model_name': name, 'model_info': info,
                         'litellm_params': {'model': 'openai/gpt-4o',
                                           'api_key': 'unused-mock-key',
                                           'api_base': 'http://127.0.0.1:9/v1',
                                           'mock_response': name}})
            lanes[lane] = info
    public = {'model_name': alias, 'litellm_params': {
        'model': 'auto_router/complexity_router',
        'complexity_router_config': {
            'tiers': {tier: [small, large] for tier in ('SIMPLE', 'MEDIUM', 'COMPLEX', 'REASONING')},
            'classifier_type': 'heuristic', 'session_affinity': False,
        },
        'complexity_router_default_model': small,
    }}
    config = {'model_list': [public, *rows], 'router_settings': {
        'enable_pre_call_checks': True, 'num_retries': 0, 'max_fallbacks': 8,
        'fallbacks': [{small: [large]}, {large: []}], 'default_fallbacks': [],
    }}
    configure_context_window_fallbacks(config)
    quotas = {'families': {name: [lane for lane in lanes if lane.startswith(name + ':')]
                           for name in (small, large)}, 'lane_profiles': lanes}
    snapshot = SimpleNamespace(config=config, quotas=quotas, cache={})
    token = gateway_revision._request.set(snapshot)
    try:
        callback = RequestProfileCallback()
        # Deliberately instantiate only physical fixtures. This exercises the
        # failing native family path without relying on optional auto-router APIs.
        control_router = litellm.Router(model_list=rows, **config['router_settings'])
        request = {'model': small, 'messages': [{'role': 'user', 'content': 'x ' * (8034 * scale)}],
                   'max_tokens': 8}
        count = litellm.token_counter(model='gpt-4o', messages=request['messages'])
        if not small_limit < count < large_limit:
            raise RuntimeError(f'Fixture token estimate {count} does not fall between the test limits')
        print(f'Fixture: {count} input tokens; seven {small_limit}-input primary entries; '
              f'one {large_limit}-input fallback', flush=True)

        prepared = await callback.async_pre_call_hook(None, None, deepcopy(request), 'acompletion')
        if prepared.get('disable_fallbacks') is True or prepared.get('fallbacks') != []:
            raise RuntimeError('Gateway did not preserve context-only recovery for a direct model request')
        try:
            await control_router.acompletion(**{**deepcopy(prepared), 'disable_fallbacks': True})
        except litellm.ContextWindowExceededError:
            print('PASS: old disable_fallbacks behavior reproduces the context-window rejection', flush=True)
        else:
            raise RuntimeError('Control unexpectedly succeeded with fallbacks disabled')

        router = litellm.Router(model_list=rows, **config['router_settings'])
        response = await router.acompletion(**prepared)
        if response.choices[0].message.content != large:
            raise RuntimeError('Native context fallback did not return the larger mock deployment')
        print('PASS: native context fallback recovers the same oversized request', flush=True)

        streamed = await callback.async_pre_call_hook(
            None, None, {**deepcopy(request), 'stream': True}, 'acompletion')
        result = await router.acompletion(**streamed)
        text = ''
        async for chunk in result:
            if chunk.choices:
                text += chunk.choices[0].delta.content or ''
        if text != large:
            raise RuntimeError('Streaming did not return the larger mock deployment')
        print('PASS: native streaming context fallback also recovers', flush=True)

        brief = await callback.async_pre_call_hook(
            None, None, {'model': small, 'messages': [{'role': 'user', 'content': 'hello'}],
                         'max_tokens': 8}, 'acompletion')
        response = await router.acompletion(**brief)
        if response.choices[0].message.content != small:
            raise RuntimeError('An ordinary fitting request unnecessarily changed model')
        print('PASS: a fitting request still uses the originally requested model', flush=True)

        for controls in ({'disable_fallbacks': True}, {'context_window_fallbacks': []}):
            restricted = await callback.async_pre_call_hook(
                None, None, {**deepcopy(request), **controls}, 'acompletion')
            for key, value in controls.items():
                if restricted.get(key) != value:
                    raise RuntimeError('Explicit caller fallback controls were overwritten')
        # Public aliases must retain recovery to their generated pool, too.
        public_request = await callback.async_pre_call_hook(
            None, None, {**deepcopy(request), 'model': alias}, 'acompletion')
        mapping = {k: v for row in public_request['context_window_fallbacks'] for k, v in row.items()}
        if large not in mapping.get(alias, []):
            raise RuntimeError('Public alias lost its native fallback policy')
        print('PASS: caller controls and public-alias fallback maps are preserved', flush=True)
    finally:
        gateway_revision._request.reset(token)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-size', action='store_true', help='exercise an approximately 803k-token synthetic request')
    parser.add_argument('--config', type=Path, help='also check the installed saved runtime configuration')
    parser.add_argument('--config-only', action='store_true', help='only check --config; do not run mock inference')
    args = parser.parse_args()
    try:
        if args.config_only and args.config is None:
            parser.error('--config-only requires --config')
        if not args.config_only:
            asyncio.run(verify(args.full_size))
        if args.config:
            check_saved_config(args.config)
    except Exception as exc:
        # Synthetic requests only, but keep diagnostics bounded nonetheless.
        print('FAIL:', type(exc).__name__, str(exc).splitlines()[0][:400], file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
