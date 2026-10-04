"""Offline v3 regressions: real HTTPX streams, mocked public endpoints/Redis.

No provider keys, public-proxy traffic, external DNS or inference calls.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import fnmatch
import gzip
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import httpx
import pytest

from warp_egress import regions, error_body
from warp_egress.context import EgressContext, current_egress
from warp_egress.observability import proxy_event_hooks
from warp_egress.policy import classify_failure, EgressAction, EgressEvent
from warp_egress.state import EgressState


class AStream(httpx.AsyncByteStream):
    def __init__(self, body=b'{}', *, delay=0, error=None):
        self.body, self.delay, self.error = body, delay, error
        self.iterations, self.closed = 0, False

    async def __aiter__(self):
        self.iterations += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        yield self.body

    async def aclose(self):
        self.closed = True


class SStream(httpx.SyncByteStream):
    def __init__(self, body=b'{}', error=None):
        self.body, self.error, self.closed, self.iterations = body, error, False, 0

    def __iter__(self):
        self.iterations += 1
        if self.error:
            raise self.error
        yield self.body

    def close(self):
        self.closed = True


def api_error(message):
    class APIConnectionError(Exception):
        pass
    return APIConnectionError(message)


@pytest.mark.parametrize('exc', [
    httpx.ResponseNotRead(), httpx.StreamConsumed(), httpx.StreamClosed(), httpx.RequestNotRead(),
    api_error('GroqException - Attempted to access streaming response content, without having called `read()`.'),
])
def test_stream_state_errors_are_not_proxy_failures(exc):
    assert classify_failure(exc) == (EgressEvent.EGRESS_CLIENT_ERROR, EgressAction.OBSERVE_ONLY)


def test_provider_429_still_wins_over_wrapped_error_text():
    exc = api_error('Attempted to access streaming response content')
    exc.status_code = 429
    assert classify_failure(exc) == (EgressEvent.PROVIDER_429, EgressAction.LET_LITELLM_HANDLE)


def test_real_connection_failure_is_still_charged():
    exc = RuntimeError('GroqException - All connection attempts failed')
    exc.status_code = 500
    assert classify_failure(exc)[1] == EgressAction.MARK_WORKER_FAILURE


def test_fallback_error_does_not_contaminate_current_worker_classification():
    exc = RuntimeError('provider internal error. Received Model Group=a\nError doing the fallback: All connection attempts failed')
    exc.status_code = 500
    assert classify_failure(exc) == (EgressEvent.PROVIDER_5XX, EgressAction.LET_LITELLM_HANDLE)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [400, 401, 403, 429, 500, 503])
async def test_streamed_http_error_retains_status_and_readable_body(status):
    stream = AStream(b'{"error":{"message":"fixture error"}}')
    def handle(request):
        return httpx.Response(status, headers={'Retry-After': '31'}, stream=stream)
    hooks = proxy_event_hooks('http://fixture:8080', asynchronous=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), event_hooks=hooks) as client:
        res = await client.send(client.build_request('POST', 'https://provider.invalid/'), stream=True)
        with pytest.raises(httpx.HTTPStatusError) as caught:
            res.raise_for_status()
        assert caught.value.response.json()['error']['message'] == 'fixture error'
        assert res.status_code == status and res.headers['retry-after'] == '31'
        assert res.extensions['applypilot_egress_error_body']['read_error'] is None
    assert stream.closed


@pytest.mark.asyncio
async def test_retry_branch_can_read_error_text_without_response_not_read():
    # Reproduce the error-handling shape: initial ConnectError, fresh-client
    # streaming retry, raise_for_status, caller reads e.response.text.
    attempts = []
    def handle(request):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError('fixture connection failure', request=request)
        return httpx.Response(429, stream=AStream(b'{"error":"quota"}'), headers={'Retry-After':'12'})
    transport = httpx.MockTransport(handle)
    def client():
        return httpx.AsyncClient(transport=transport,
            event_hooks=proxy_event_hooks('http://fixture:8080', asynchronous=True))
    async with client() as original:
        try:
            await original.send(original.build_request('POST','https://provider.invalid/'),stream=True)
        except httpx.ConnectError:
            async with client() as retry:
                res = await retry.send(retry.build_request('POST','https://provider.invalid/'),stream=True)
                with pytest.raises(httpx.HTTPStatusError) as err:
                    res.raise_for_status()
                assert err.value.response.text == '{"error":"quota"}'
                assert classify_failure(err.value)[0] == EgressEvent.PROVIDER_429
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_successful_sse_is_not_consumed_by_hooks():
    stream = AStream(b'data: fixture\n\n')
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request:
        httpx.Response(200, stream=stream, headers={'content-type':'text/event-stream'})),
        event_hooks=proxy_event_hooks('http://fixture:8080', asynchronous=True)) as client:
        res = await client.send(client.build_request('POST','https://provider.invalid/'),stream=True)
        assert stream.iterations == 0 and not stream.closed
        with pytest.raises(httpx.ResponseNotRead):
            _ = res.content
        assert await res.aread() == b'data: fixture\n\n'


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['large', 'timeout', 'decode', 'gzip'])
async def test_error_body_limit_failure_and_compression(kind, monkeypatch):
    monkeypatch.setattr(error_body,'ERROR_BODY_TIMEOUT', .02)
    body = b'{"error":"fixture"}'
    stream = AStream(gzip.compress(body) if kind == 'gzip' else body,
                     delay=.1 if kind == 'timeout' else 0,
                     error=httpx.DecodingError('private fixture') if kind == 'decode' else None)
    if kind == 'large':
        stream.body = b'x' * (error_body.MAX_ERROR_BODY+1)
    res = httpx.Response(429, stream=stream, request=httpx.Request('POST','https://provider.invalid/'),
                         headers={'retry-after':'12', **({'content-encoding':'gzip'} if kind == 'gzip' else {})})
    await error_body.prepare_async_error_body(res)
    assert res.status_code == 429 and res.headers['retry-after'] == '12'
    assert len(res.content) <= error_body.MAX_ERROR_BODY and stream.closed
    if kind == 'gzip':
        assert res.content == body and not res.extensions['applypilot_egress_error_body']['read_error']
    else:
        assert res.extensions['applypilot_egress_error_body']['read_error']
        assert 'Upstream HTTP 429' in res.text
        assert 'private fixture' not in res.text


@pytest.mark.parametrize('status', [200, 429, 503])
def test_sync_hook_buffers_only_errors(status):
    stream = SStream(b'{"error":"fixture"}')
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status,stream=stream)),
        event_hooks=proxy_event_hooks('http://fixture:8080', asynchronous=False)) as client:
        res = client.send(client.build_request('POST','https://provider.invalid/'),stream=True)
        if status == 200:
            assert stream.iterations == 0
            res.close()
        else:
            assert res.json() == {'error':'fixture'} and stream.closed


@pytest.mark.asyncio
async def test_existing_hooks_see_readable_error_body_and_are_not_mutated():
    seen = []
    async def existing(response):
        seen.append(response.text)
    original = {'response':[existing]}
    hooks = proxy_event_hooks('http://user:secret@proxy.invalid:8080', original, asynchronous=True)
    assert original == {'response':[existing]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(503,stream=AStream(b'fixture'))),
                                event_hooks=hooks) as client:
        res = await client.get('https://provider.invalid/')
    assert seen == ['fixture']
    assert 'secret' not in json.dumps(res.request.extensions)


@pytest.fixture
def geo_transport(monkeypatch):
    real = httpx.AsyncClient
    calls = []
    options = []
    answers = {
        'ifconfig.co': {'ip':'8.8.8.8','country_iso':'US'},
        'api.myip.com': {'ip':'8.8.8.8','cc':'US'},
        'ipwho.is': {'ip':'8.8.8.8','success':True,'country_code':'US'},
    }
    async def handle(request):
        calls.append(request)
        answer = answers[request.url.host]
        if callable(answer):
            return await answer(request)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200,json=answer)
    def factory(**kwargs):
        options.append(kwargs)
        return real(transport=httpx.MockTransport(handle), timeout=kwargs['timeout'], trust_env=False)
    monkeypatch.setattr(regions.httpx,'AsyncClient',factory)
    return answers,calls,options


@pytest.mark.asyncio
async def test_three_country_sources_match(geo_transport):
    answers, calls, options = geo_transport
    before = time.time()
    res = await regions.probe_country('http://fixture:8080','8.8.8.8')
    assert res['country_code']=='US' and res['country_exit_ip']=='8.8.8.8'
    assert res['country_verified_at'] >= before and len(calls)==3
    assert res['country_source']=='ifconfig+ipwhois+myip'
    assert options[0]['trust_env'] is False
    import ssl
    assert options[0]['verify'].verify_mode == ssl.CERT_REQUIRED and options[0]['verify'].check_hostname
    assert options[0]['proxy']=='http://fixture:8080'
    assert all('authorization' not in c.headers for c in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize('failed', ['ifconfig.co','api.myip.com','ipwho.is'])
async def test_one_country_reflector_outage_does_not_block_two_agreeing_sources(geo_transport,failed):
    answers, _, _ = geo_transport
    answers[failed] = httpx.ConnectError('secret proxy URL must not appear')
    res = await regions.probe_country('http://fixture:8080','8.8.8.8')
    assert res['country_code']=='US' and res['country_verified_at']>0
    assert 'secret' not in json.dumps(res)


@pytest.mark.asyncio
async def test_one_country_vote_never_admits(geo_transport):
    answers, _, _ = geo_transport
    answers['api.myip.com']=httpx.ConnectError('fixture')
    answers['ipwho.is']=httpx.ConnectError('fixture')
    res=await regions.probe_country('http://fixture:8080','8.8.8.8')
    assert res['country_verified_at']==0 and res['preserve_previous']
    assert res['observed_country']=='US'


@pytest.mark.asyncio
@pytest.mark.parametrize('variant',['ip','country'])
async def test_third_source_conflict_vetoes_two_positive_votes(geo_transport,variant):
    answers, _, _ = geo_transport
    answers['ipwho.is']['ip' if variant=='ip' else 'country_code']='1.1.1.1' if variant=='ip' else 'DE'
    res=await regions.probe_country('http://fixture:8080','8.8.8.8')
    assert res['country_source']=='conflicting_exit_evidence'
    assert res['country_verified_at']==0 and not res.get('preserve_previous')


@pytest.mark.asyncio
@pytest.mark.parametrize('variant',['html','large','unknown','apierror','missingip','ratelimit','nanretry'])
async def test_geo_failure_details_preserve_useful_reason(geo_transport,variant):
    answers, _, _ = geo_transport
    answers['api.myip.com']=httpx.ConnectError('fixture')
    answers['ipwho.is']=httpx.ConnectError('fixture')
    variants={
        'html':httpx.Response(200,content=b'<html>private</html>'),
        'large':httpx.Response(200,content=b'x'*(regions.MAX_GEO_BODY+1)),
        'unknown':{'ip':'8.8.8.8','country_iso':'XX'},
        'apierror':{'success':False,'message':'private'},
        'missingip':{'country_iso':'US'},
        'ratelimit':httpx.Response(429,headers={'retry-after':'123'}),
        'nanretry':httpx.Response(429,headers={'retry-after':'NaN'}),
    }
    answers['ifconfig.co']=variants[variant]
    res=await regions.probe_country('http://fixture:8080','8.8.8.8')
    row=next(row for row in res['reflectors'] if row['source']=='ifconfig')
    assert res['country_verified_at']==0 and row['error_type']
    assert 'private' not in json.dumps(res)
    if variant in {'ratelimit','nanretry'}:
        assert row['error_type']=='http_429'
        assert row['retry_after_seconds']==(123 if variant=='ratelimit' else 86400)


@pytest.mark.asyncio
async def test_geo_deadline_records_timeout(geo_transport):
    answers, _, _ = geo_transport
    async def slow(request):
        await asyncio.sleep(.1)
        return httpx.Response(200,json={'ip':'8.8.8.8','cc':'US'})
    for host in answers:
        answers[host]=slow
    res=await regions.probe_country('http://fixture:8080','8.8.8.8',timeout=.02)
    assert res['country_verified_at']==0
    assert all(row['error_type']=='timeout' for row in res['reflectors'])


@pytest.mark.parametrize('bad', ['127.0.0.1','10.0.0.1','invalid',''])
@pytest.mark.asyncio
async def test_nonpublic_expected_ip_is_not_looked_up(geo_transport,bad):
    _,calls,_=geo_transport
    res=await regions.probe_country('http://fixture:8080',bad)
    assert res['country_verified_at']==0 and not calls


def test_duplicate_geo_authorities_rejected(monkeypatch):
    monkeypatch.setattr(regions,'REFLECTORS',(('one','https://one.invalid/a','cc'),('two','https://one.invalid/b','cc')))
    with pytest.raises(ValueError):
        regions.country_reflectors()


class MemoryRedis:
    """Deterministic contract fake; not a substitute for real Redis/Lua integration."""
    def __init__(self):
        self.hashes, self.values, self.expiry = {}, {}, {}
        self.fail_eval = False

    async def hgetall(self,key):
        return dict(self.hashes.get(key,{}))

    async def hset(self,key,*args,mapping=None):
        self.hashes.setdefault(key,{}).update({str(k):str(v) for k,v in (mapping or {}).items()})
        return 1

    async def set(self,key,value,nx=False,ex=None):
        if self.expiry.get(key,float('inf')) <= time.time():
            self.values.pop(key,None)
        if nx and key in self.values:
            return False
        self.values[key]=value
        if ex:
            self.expiry[key]=time.time()+ex
        return True

    async def get(self,key):
        return self.values.get(key)

    async def mget(self,keys):
        return [self.values.get(k) for k in keys]

    async def scan_iter(self,pattern):
        for key in sorted(set(self.hashes)|set(self.values)):
            if fnmatch.fnmatch(key,pattern):
                yield key

    async def eval(self,script,nkeys,key,*args):
        assert script == regions._STORE_COUNTRY and nkeys==1
        if self.fail_eval:
            raise RuntimeError('private fixture Redis error')
        h=self.hashes.get(key,{})
        if h.get('exit_ip')!=args[0] or h.get('proxy_url')!=args[1] or h.get('exit_verified')!='1':
            return 0
        if float(h.get('country_checked_at','0'))>float(args[5]):
            return 0
        fields=('country_code','country_exit_ip','country_verified_at','country_checked_at','country_source','country_probe_details')
        h.update(dict(zip(fields,args[2:])))
        return 1


async def make_state():
    state=EgressState(MemoryRedis())
    await state.upsert_worker('rawproxy-fixture','http://fixture:8080',True,backend='raw_proxy',
        exit_ip='8.8.8.8',exit_verified=True,verified_at=time.time(),verification_ttl=900,state='available')
    return state


@pytest.mark.asyncio
async def test_scan_reports_and_stores_country_probe_details(geo_transport):
    state=await make_state()
    diag={}
    counts=await regions.refresh_country_evidence(state,diagnostics=diag)
    worker=await state.worker('rawproxy-fixture')
    assert counts['eligible']==1 and worker.country_code=='US'
    assert diag['attempted']==diag['verified']==diag['stored']==1
    details=json.loads((await state.redis.hgetall(state.worker_key(worker.worker_id)))['country_probe_details'])
    assert len(details['reflectors'])==3 and details['expected_ip']==worker.exit_ip
    again={}
    await regions.refresh_country_evidence(state,diagnostics=again)
    assert again['attempted']==0


@pytest.mark.asyncio
async def test_individual_task_failure_is_reported_not_silently_hidden(geo_transport):
    state=await make_state()
    state.redis.fail_eval=True
    diag={}
    counts=await regions.refresh_country_evidence(state,diagnostics=diag)
    assert counts['eligible']==0 and diag['task_errors']==1 and diag['stored']==0
    assert diag['task_error_types']=={'RuntimeError':1}
    assert 'private fixture' not in json.dumps(diag)


@pytest.mark.asyncio
async def test_exit_change_during_country_probe_does_not_attach_country(monkeypatch):
    state=await make_state()
    async def changed(*args,**kw):
        await state.redis.hset(state.worker_key('rawproxy-fixture'),mapping={'exit_ip':'1.1.1.1'})
        return {'country_code':'US','country_exit_ip':'8.8.8.8','country_verified_at':time.time(),
                'country_checked_at':time.time(),'country_source':'fixture+fixture2','reflectors':[]}
    monkeypatch.setattr(regions,'probe_country',changed)
    diag={}
    await regions.refresh_country_evidence(state,diagnostics=diag)
    assert diag['store_race_skipped']==1 and diag['stored']==0
    assert (await state.worker('rawproxy-fixture')).country_code==''


@pytest.mark.asyncio
async def test_provider_geo_429_sets_backoff_without_changing_exit(geo_transport):
    answers,calls,_=geo_transport
    answers['ipwho.is']=httpx.Response(429,headers={'retry-after':'600'})
    state=await make_state()
    diag={}
    await regions.refresh_country_evidence(state,diagnostics=diag)
    assert diag['source_errors']=={'ipwhois:http_429':1}
    assert await state.redis.get(regions._geo_backoff_key(state,'8.8.8.8','ipwhois'))
    calls.clear()
    result=await regions.probe_country('http://fixture:8080','8.8.8.8',blocked_sources={'ipwhois'})
    assert result['country_code']=='US'
    assert {c.url.host for c in calls}=={'ifconfig.co','api.myip.com'}
    assert (await state.worker('rawproxy-fixture')).exit_ip=='8.8.8.8'


@pytest.mark.asyncio
@pytest.mark.parametrize('oldage',[100,700])
async def test_outage_never_renews_old_country_evidence(geo_transport,oldage):
    answers,_,_=geo_transport
    for host in answers:
        answers[host]=httpx.ConnectError('fixture')
    state=await make_state()
    old=time.time()-oldage
    await state.redis.hset(state.worker_key('rawproxy-fixture'),mapping={'country_code':'US',
        'country_exit_ip':'8.8.8.8','country_verified_at':old,'country_checked_at':0,'country_source':'old+evidence'})
    diag={}
    await regions.refresh_country_evidence(state,diagnostics=diag)
    worker=await state.worker('rawproxy-fixture')
    assert worker.country_verified_at==(old if oldage<regions.COUNTRY_TTL else 0)
    assert diag['preserved']==(1 if oldage<regions.COUNTRY_TTL else 0)


def script(name):
    path=Path(__file__).parents[1]/'scripts'/f'{name}.py'
    spec=importlib.util.spec_from_file_location('v3_'+name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.asyncio
async def test_inventory_exposes_geo_errors_and_labels_historical_failure(geo_transport):
    state=await make_state()
    diag={}
    await regions.refresh_country_evidence(state,diagnostics=diag)
    await state.redis.hset(state.prefix+':region_controller:status',mapping={
        'last_completed_at':time.time(),'diagnostics':json.dumps(diag)})
    await state.redis.hset(state.worker_key('rawproxy-fixture'),mapping={
        'last_probe_details':json.dumps({'verified':False,'checked_at':time.time()-600})})
    args=SimpleNamespace(config='/nonexistent',slot=None,worker=None,limit=3,probe_stale=False)
    report,_=await script('diagnose_egress').inventory(state,args)
    assert report['region_controller']['diagnostics']['stored']==1
    entry=report['sample_workers'][0]
    assert entry['country_probe_matches_current_exit'] is True
    assert entry['country_last_checked_age_seconds'] is not None
    assert entry['last_probe_details_note'].startswith('Historical failure')


@pytest.mark.asyncio
async def test_raw_source_diagnostic_does_not_require_singbox(monkeypatch,capsys):
    mod=script('diagnose_egress_sources')
    def wrong():
        raise AssertionError('raw proxy should not call binary_version')
    monkeypatch.setattr(mod,'binary_version',wrong)
    await mod.main(SimpleNamespace(self_check=False,backend='raw_proxy',dns=False,fetch=False,config_check=False,limit=5))
    row=json.loads(capsys.readouterr().out)
    assert row['sing_box']['applicable'] is False
    assert 'api.myip.com' in row['country_reflector_configuration']['hosts']


@pytest.mark.asyncio
async def test_proxy_tcp_probe_uses_local_listener_only():
    async def connection(reader,writer):
        await reader.read()
        writer.close()
        await writer.wait_closed()
    server=await asyncio.start_server(connection,'127.0.0.1',0)
    port=server.sockets[0].getsockname()[1]
    mod=script('diagnose_egress')
    try:
        result=await mod.probe_proxy_tcp(f'http://user:secret@127.0.0.1:{port}',1)
        assert result['ok'] and result['resolved_addresses']==['127.0.0.1']
        assert 'secret' not in json.dumps(result)
    finally:
        server.close()
        await server.wait_closed()
    closed=await mod.probe_proxy_tcp(f'http://127.0.0.1:{port}',1)
    assert closed['ok'] is False and closed['error_type']=='connection_refused'
