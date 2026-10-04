#!/usr/bin/env python3
"""Pinned-SDK and real-Redis gate. No model calls, submissions or counter resets.

Run in the rebuilt LiteLLM container. Temporary fixtures use a random namespace,
TTL-bounded writes, and deletion of exactly the fixture keys. Never FLUSH/SCAN.
"""
from __future__ import annotations
import asyncio
import copy
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

class CheckFailed(RuntimeError):
    pass

def require(ok, message):
    if not ok:
        raise CheckFailed(message)

async def check():
    require(version('litellm') == '1.98.0', 'Wrong LiteLLM version; keep the pinned image')
    import litellm
    from plugins import provider_quota_guard as module, quota_admission as q
    from inspect import signature
    from litellm.integrations.custom_logger import CustomLogger
    for name in ('async_log_success_event', 'async_log_failure_event'):
        arguments = {key: None for key in signature(getattr(CustomLogger, name)).parameters if key != 'self'}
        signature(getattr(module.provider_quota_callback, name)).bind(**arguments)
    print('PASS: quota observers bind the pinned SDK native logging callback signatures')
    from warp_egress.transport_patch import install_transport_patch
    install_transport_patch()  # verifies the actual installed HTTP handler shape/version
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    require(AsyncHTTPHandler.client.fget.__name__ == 'async_client_getter', 'Async transport shim is absent')
    require(HTTPHandler.client.fget.__name__ == 'sync_client_getter', 'Sync transport shim is absent')
    print('PASS: transport shim installs on the real pinned HTTP handlers (not a public-egress probe)')
    # These overrides affect only this isolated checker process/namespace.
    # They do not change the running proxy or its operational configuration.
    os.environ['PROVIDER_GLOBAL_INFLIGHT']='24'
    os.environ['PROVIDER_APPLICATION_RESERVE']='6'
    os.environ['PROVIDER_INFLIGHT_TEST']='8'
    backend=copy.copy(module._backend)
    backend.prefix += ':remediation-check:' + uuid.uuid4().hex
    backend.pools={
        'shared':{'limits':[{'metric':'tokens','window':'rolling','window_seconds':60,'limit':10}]},
        'a':{'limits':[{'metric':'requests','window':'rolling','window_seconds':60,'limit':100}]},
        'b':{'limits':[{'metric':'requests','window':'rolling','window_seconds':60,'limit':100}]}}
    backend.model_pools={'lane-a':['shared','a'],'lane-b':['shared','b']}
    backend.families={};backend.lane_credentials={'lane-a':'test_A','lane-b':'test_B'}
    keys=set();receipts=[]
    amounts={'requests':1.,'tokens':2.,'input_tokens':1.,'output_tokens':1.}
    for lane in ('lane-a','lane-b'):
        names,_,_=q.plan(backend,[lane],amounts,workload='apply');keys.update(names)
    try:
        await backend.redis.ping()
        results=await asyncio.gather(*[q.admit(backend,['lane-a' if i%2 else 'lane-b'],amounts,workload='apply') for i in range(12)])
        receipts=[r for ok,_,r in results if ok]
        require(len(receipts)==5, 'Overlapping pool reservations overshot or falsely under-admitted')
        for receipt in receipts:
            await q.release(backend,receipt)
            await q.release(backend,receipt)  # idempotent cleanup
        result=await q.admit(backend,['lane-a'],amounts,workload='apply')
        require(result[0], 'Pending tokens/slots were not released')
        receipts.append(result[2])
        original_backend = module._backend
        try:
            module._backend = backend
            settled_keys, _ = module._settlement_plan(result[2], ['lane-a'], {'tokens': 3.})
            keys.update(settled_keys)
            require(await module._settle_receipt(result[2], ['lane-a'], {'tokens': 3.}),
                    'First usage settlement was not recorded')
            require(not await module._settle_receipt(result[2], ['lane-a'], {'tokens': 3.}),
                    'Repeated native failure notification double-settled usage')
            require(await backend._usage('shared', backend.pools['shared']['limits'][0], time.time()) == 3.,
                    'Settled usage differs from the received response')
        finally:
            module._backend = original_backend
        from warp_egress.provider_policy import credential_hold_key
        health=credential_hold_key(backend.prefix,'test_B');keys.add(health)
        await backend.redis.set(health,'isolated-health-fixture',ex=60)
        require(not (await q.admit(backend,['lane-b'],amounts,workload='apply'))[0],
                'Credential health hold was ignored at dispatch')
        print('PASS: real Redis atomic overlapping limits, pending tokens, idempotent release/usage settlement and credential holds')
    finally:
        # Names come only from the isolated plan; never delete operational state.
        if keys:
            require(all(k.startswith(backend.prefix+':') for k in keys),'Invalid fixture cleanup boundary')
            await backend.redis.delete(*sorted(keys))
        await backend.redis.aclose()
    print('PASS: local integration gate. Provider credentials/exit acceptance and real job throughput are NOT certified.')

if __name__=='__main__':
    try:
        asyncio.run(check())
    except Exception as exc:
        detail=str(exc) if isinstance(exc,CheckFailed) else 'Check failed; inspect installed SDK, mounted plugins and Redis connectivity locally'
        print(f'FAIL [{type(exc).__name__}]: {detail}',file=sys.stderr)
        raise SystemExit(1)
