"""Local contracts only. Synthetic IPs/processes are NOT live proxy capacity evidence."""
from __future__ import annotations
import asyncio
from collections import Counter
import importlib.util
import ipaddress
import json
from pathlib import Path
import ssl
import time
from types import SimpleNamespace
import httpx
import pytest
import yaml

from vpngate_egress import verification as v, capacity, pool, raw_runtime as raw, singbox_controller as sb, controllers
from vpngate_egress.candidate_history import CandidateHistory
from vpngate_egress.refill import DiscoveryCache, refill_delay
from vpngate_egress.scheduling import rotate
from vpngate_egress.sources.base import EgressCandidate
from warp_egress.identity import credential_id, credential_slot_from_request
from warp_egress.state import EgressState, _stale_exit
from test_egress_v2_regressions import MemoryRedis


class LockedRedis(MemoryRedis):
    """Make the fixture enforce inter-task allocation locks (not a Redis server)."""
    def __init__(self):
        super().__init__()
        self.locks = {}
    def lock(self, key, **kwargs):
        return self.locks.setdefault(key, asyncio.Lock())


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setenv('WARP_EGRESS_REQUIRE_UNIQUE_EXIT', 'true')
    monkeypatch.setenv('EGRESS_ALLOWED_BACKENDS', 'singbox,raw_proxy,openvpn')
    monkeypatch.setenv('EGRESS_TARGET_UNIQUE_EXITS', '105')
    monkeypatch.delenv('EGRESS_DESIRED_HEALTHY_EXITS', raising=False)
    monkeypatch.delenv('EGRESS_CANDIDATE_WORKERS', raising=False)
    monkeypatch.setenv('EGRESS_REFILL_SECONDS', '5')
    return EgressState(LockedRedis())


def mock_network(monkeypatch, handler, urls=None):
    original = httpx.AsyncClient
    monkeypatch.setattr(v, 'REFLECTOR_V4_URLS', tuple(urls or (
        'https://one.invalid', 'https://two.invalid', 'https://three.invalid',
        'https://four.invalid', 'https://five.invalid')))
    monkeypatch.setattr(v, 'REFLECTOR_QUORUM', 2)
    monkeypatch.setattr(v, 'HEDGE_DELAY', .01)
    captures = []
    def client(**kwargs):
        captures.append(dict(kwargs))
        kwargs.pop('proxy')
        return original(**kwargs, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(v.httpx, 'AsyncClient', client)
    return captures


@pytest.mark.asyncio
async def test_fast_quorum_only_calls_two_hosts(monkeypatch):
    seen = []
    async def handler(req):
        seen.append(req.url.host)
        await asyncio.sleep(.001)
        return httpx.Response(200, text='8.8.8.8')
    captures = mock_network(monkeypatch, handler)
    result = await v.verify_public_ipv4('http://proxy.invalid:8080', timeout=.5)
    assert result['verified'] and result['reflector_attempts'] == 2
    assert seen == ['one.invalid', 'two.invalid']
    assert captures[0]['trust_env'] is False
    assert captures[0]['verify'].verify_mode == ssl.CERT_REQUIRED
    assert captures[0]['verify'].check_hostname


@pytest.mark.asyncio
async def test_hedge_rescues_one_success_and_slow_primary(monkeypatch):
    cancelled = []
    async def handler(req):
        if req.url.host == 'two.invalid':
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append('two.invalid')
        return httpx.Response(200, text='8.8.8.8')
    mock_network(monkeypatch, handler)
    start = time.monotonic()
    result = await v.verify_public_ipv4('http://proxy.invalid:80', timeout=.5)
    assert time.monotonic()-start < .2
    assert result['verified'] and result['reflector_attempts'] == 3
    assert cancelled == ['two.invalid']
    assert result['reflector_requests_cancelled'] == 1


@pytest.mark.asyncio
async def test_fallback_can_confirm_when_two_original_hosts_fail(monkeypatch):
    async def handler(req):
        if req.url.host in {'two.invalid','three.invalid'}:
            return httpx.Response(403)
        return httpx.Response(200,text='8.8.8.8')
    mock_network(monkeypatch, handler)
    result = await v.verify_public_ipv4('http://proxy.invalid:80', timeout=.5)
    assert result['verified'] and result['reflector_attempts'] == 4
    assert result['error_counts'] == {'http_403':2}


@pytest.mark.parametrize('status', [403,429,500,503])
@pytest.mark.asyncio
async def test_http_errors_and_partial_ip_are_not_dead_worker(monkeypatch,status):
    async def handler(req):
        return httpx.Response(200,text='8.8.8.8') if req.url.host=='one.invalid' else httpx.Response(status)
    mock_network(monkeypatch, handler)
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.1)
    assert not result['verified'] and result['exit_ip'] is None
    assert result['outcome']=='inconclusive' and result['worker_penalty'] is False
    assert result['reflector_votes']=={'8.8.8.8':1}


@pytest.mark.asyncio
async def test_observed_conflict_fails_closed(monkeypatch):
    async def handler(req):
        return httpx.Response(200,text='8.8.8.8' if req.url.host=='one.invalid' else '9.9.9.9')
    mock_network(monkeypatch, handler)
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.1)
    assert not result['verified'] and result['outcome']=='identity_conflict'
    assert result['worker_penalty']


@pytest.mark.asyncio
async def test_all_transport_failures_still_penalized(monkeypatch):
    async def handler(req):
        raise httpx.ConnectError('redacted example') from ConnectionRefusedError()
    mock_network(monkeypatch, handler)
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.1)
    assert result['outcome']=='transport_failure' and result['worker_penalty']
    assert result['reflector_attempts']==5


@pytest.mark.asyncio
async def test_partial_evidence_survives_deadline(monkeypatch):
    async def handler(req):
        if req.url.host=='one.invalid':return httpx.Response(200,text='8.8.8.8')
        await asyncio.sleep(10)
        return httpx.Response(200,text='8.8.8.8')
    mock_network(monkeypatch,handler)
    started=time.monotonic()
    result=await v.verify_public_ipv4('http://proxy.invalid:80',timeout=.04)
    assert time.monotonic()-started<.3
    assert result['reflector_votes']=={'8.8.8.8':1}
    assert result['outcome']=='inconclusive' and not result['verified']


@pytest.mark.asyncio
async def test_setup_error_never_bans_worker_or_logs_secrets(monkeypatch):
    def bad(**kwargs):raise ImportError('secret-proxy-password')
    monkeypatch.setattr(v.httpx,'AsyncClient',bad)
    result=await v.verify_public_ipv4('socks5://user:secret-proxy-password@x:1080',timeout=1)
    assert result['worker_penalty'] is False
    assert 'secret-proxy-password' not in json.dumps(result)


@pytest.mark.asyncio
async def test_external_cancellation_cleans_up_all_requests(monkeypatch):
    active=0
    async def handler(req):
        nonlocal active
        active+=1
        try:await asyncio.sleep(100)
        finally:active-=1
    mock_network(monkeypatch,handler)
    task=asyncio.create_task(v.verify_public_ipv4('http://proxy.invalid:80',timeout=10))
    await asyncio.sleep(.015)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):await task
    assert active==0


def test_context_reused_without_disabling_tls():
    a=v._verified_tls_context(); b=v._verified_tls_context()
    assert a is b and a.verify_mode==ssl.CERT_REQUIRED and a.check_hostname


def test_cached_capacity_invalidated_on_file_change(tmp_path):
    p=tmp_path/'config.yaml';capacity._count_config.cache_clear()
    p.write_text('model_list:\n- litellm_params: {api_key: os.environ/KEY_1}\n')
    assert capacity.count_required_egress_exits(str(p))==1
    assert capacity.count_required_egress_exits(str(p))==1
    assert capacity._count_config.cache_info().hits==1
    p.write_text(p.read_text()+'- litellm_params: {api_key: os.environ/KEY_2}\n')
    assert capacity.count_required_egress_exits(str(p))==2


def test_uploaded_config_capacity_and_alias_mapping(monkeypatch):
    path=Path(__file__).parents[1]/'litellm.yaml'
    assert capacity.count_required_egress_exits(str(path))==105
    monkeypatch.delenv('EGRESS_TARGET_UNIQUE_EXITS',raising=False)
    monkeypatch.setenv('EGRESS_LITELLM_CONFIG',str(path))
    assert pool.resolve_target_active()==105
    assert pool.resolve_target_healthy(105)==126
    assert pool.resolve_max_candidates(105,126)==190
    monkeypatch.setenv('WARP_EGRESS_FINGERPRINT_SECRET','test-only-secret')
    a={'model':'alias-a','model_info':{'quota_credential':'GROQ_KEY_1'}}
    b={'model':'alias-b','model_info':{'quota_credential':'GROQ_KEY_1'}}
    assert credential_id(credential_slot_from_request(a))==credential_id(credential_slot_from_request(b))
    assert credential_id('GROQ_KEY_1')!=credential_id('GROQ_KEY_2')


@pytest.mark.parametrize('amount',[31,350])
@pytest.mark.asyncio
async def test_105_concurrent_credential_leases_remain_exclusive(state,amount):
    for i in range(amount):
        ip=str(ipaddress.ip_address('11.0.0.1')+i)
        await raw._register(state,f'raw-fixture-{i}',f'http://proxy{i}.invalid:8080',ip,time.time())
    leases=await asyncio.gather(*(state.assign_lease(f'cred_fixture_{i}') for i in range(105)))
    good=[l for l in leases if l is not None]
    assert len(good)==min(amount,105)
    assert len({l.exit_ip for l in good})==len(good)
    assert len({l.worker_id for l in good})==len(good)
    assert (await state.isolation_audit())['ok']
    current=await state.get_lease('cred_fixture_0')
    assert current.worker_id==good[0].worker_id and current.exit_ip==good[0].exit_ip
    assert abs(current.assigned_at-good[0].assigned_at)<.00001


@pytest.mark.parametrize('fresh,target,errors,expected',[(0,126,0,5),(31,126,0,5),(126,126,0,300),(350,126,0,300),(0,126,1,10),(0,126,9,300)])
def test_refill_delay_is_deficit_driven(monkeypatch,fresh,target,errors,expected):
    monkeypatch.setenv('EGRESS_REFILL_SECONDS','5')
    assert refill_delay(fresh,target,300,errors=errors)==expected


@pytest.mark.asyncio
async def test_discovery_cache_does_not_re_download_every_refill():
    cache=DiscoveryCache(ttl=300);calls=0
    async def fetch(report):
        nonlocal calls
        calls+=1;report['fixture']={'candidates':10000}
        return list(range(10000))
    first,_=await cache.get(fetch)
    for _ in range(10):
        value,_=await cache.get(fetch)
        assert value is first
    assert calls==1 and cache.describe()['cache_hit']


@pytest.mark.asyncio
async def test_empty_feed_refresh_retains_candidates_but_no_worker_evidence():
    cache=DiscoveryCache(ttl=1,max_stale=10)
    async def good(report):return {'source':[1,2,3]}
    async def empty(report):return {}
    value,_=await cache.get(good)
    cache.attempted_at-=2;cache.next_attempt_at-=2
    retained,_=await cache.get(empty)
    assert retained is value and cache.last_error=='empty_refresh_retained_candidates'
    cache.loaded_at-=20;cache.attempted_at-=2;cache.next_attempt_at-=2
    value,_=await cache.get(empty)
    assert value=={}


def test_stable_cursor_does_not_skip_when_admitted_items_disappear(tmp_path):
    p=tmp_path/'cursor.json';items=list(range(20));managed=set()
    got=[]
    for _ in range(5):
        selected=rotate(items,4,p,eligible=lambda x:x not in managed)
        got.extend(selected);managed.update(selected)
    assert got==list(range(20))


def test_history_one_write_per_batch_including_exception(tmp_path,monkeypatch):
    h=CandidateHistory(tmp_path/'history.json');count=0;save=h._save_now
    def counted():
        nonlocal count
        count+=1;save()
    monkeypatch.setattr(h,'_save_now',counted)
    with pytest.raises(RuntimeError):
        with h.batch():
            for i in range(190):h.record_failure('x',str(i))
            raise RuntimeError('interrupt')
    assert count==1 and len(json.loads((tmp_path/'history.json').read_text()))==190


@pytest.mark.asyncio
async def test_raw_just_verified_not_immediately_probed_again(state,monkeypatch):
    await raw._register(state,'raw-fixture','http://fixture.invalid:80','8.8.8.8',time.time())
    async def fail(*a,**k):pytest.fail('redundant immediate verification')
    monkeypatch.setattr(raw,'verify_public_ipv4',fail)
    await raw.maintain_once(state,asyncio.Lock(),concurrency=1,timeout=1,next_checks={})


@pytest.mark.parametrize('changed',[False,True])
@pytest.mark.asyncio
async def test_raw_partial_probe_preserves_ttl_but_never_conflicting_ip(state,monkeypatch,changed):
    stamp=time.time()-100
    await raw._register(state,'raw-fixture','http://fixture.invalid:80','8.8.8.8',stamp)
    async def partial(*a,**k):return {'verified':False,'worker_penalty':False,'error':'reflector_quorum_not_reached','reflector_votes':{'9.9.9.9' if changed else '8.8.8.8':1}}
    monkeypatch.setattr(raw,'verify_public_ipv4',partial)
    for _ in range(3):
        await raw.maintain_once(state,asyncio.Lock(),concurrency=1,timeout=1,next_checks={})
    w=await state.worker('raw-fixture')
    assert abs(w.verified_at-stamp)<.001
    if changed:assert w.state=='quarantined'
    else:assert w.consecutive_failures==0 and w.healthy


@pytest.mark.asyncio
async def test_partial_discovery_not_added_to_history_failure_count(monkeypatch):
    h=CandidateHistory()
    async def partial(*a,**k):return {'verified':False,'worker_penalty':False,'error':'reflector_quorum_not_reached'}
    c=EgressCandidate('fixture','http','8.8.8.8:80')
    await pool.probe_candidates([c],probe_fn=partial,history=h)
    assert not h.get('fixture',c.endpoint)


@pytest.mark.asyncio
async def test_pool_stops_launching_when_target_filled():
    calls=0
    async def probe(*a,**k):
        nonlocal calls
        calls+=1
        return {'verified':True,'exit_ip':'8.8.8.8'}
    await pool.probe_candidates([EgressCandidate('fixture','http',f'8.8.8.8:{i+1}') for i in range(190)],
        concurrency=1,probe_fn=probe,should_probe=lambda:calls<4)
    assert calls==4


@pytest.mark.parametrize('active,expected',[(105,126),(300,350)])
@pytest.mark.asyncio
async def test_singbox_synthetic_350_candidates_honor_credential_target(state,monkeypatch,tmp_path,active,expected):
    monkeypatch.setenv('EGRESS_TARGET_UNIQUE_EXITS',str(active))
    monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'cursor.json')
    async def discover(report):
        return {'fixture':[{'outbound':{'type':'vless','server':f'host{i}.invalid','server_port':443,'uuid':str(i)}} for i in range(350)]}
    async def start(self):pass
    async def bound(self):return True
    async def stop(self):pass
    async def port(port):return False
    async def probe(url,**kw):
        n=int(url.rsplit(':',1)[1])-sb.SINGBOX_PORT_BASE
        return {'verified':True,'exit_ip':str(ipaddress.ip_address('11.1.0.1')+n),'checked_at':time.time()}
    monkeypatch.setattr(sb,'_discover_nodes',discover)
    monkeypatch.setattr(sb._SingboxChild,'start',start)
    monkeypatch.setattr(sb._SingboxChild,'wait_bound',bound)
    monkeypatch.setattr(sb._SingboxChild,'stop',stop)
    monkeypatch.setattr(sb,'_port_open',port)
    monkeypatch.setattr(sb,'_verify_v4_exit',probe)
    children=await sb._refresh_singbox(state,concurrency=20,timeout=1,history=CandidateHistory())
    assert len(children)==expected
    assert len({w.exit_ip for w in await state.workers()})==expected


@pytest.mark.asyncio
async def test_raw_refills_from_cached_candidates_without_repeating_prefix(state,monkeypatch,tmp_path):
    monkeypatch.setenv('EGRESS_CANDIDATE_WORKERS','3')
    monkeypatch.setattr(raw,'CURSOR_PATH',tmp_path/'cursor.json')
    fetches=0
    async def fetch(sources,report,**kwargs):
        nonlocal fetches
        fetches+=1
        return [EgressCandidate('fixture','http',f'11.0.0.{i+1}:80') for i in range(20)]
    async def probe(url,**kw):
        return {'verified':True,'exit_ip':url.split('//')[1].split(':')[0],'checked_at':time.time()}
    monkeypatch.setattr(raw,'fetch_all',fetch)
    monkeypatch.setattr(raw,'build_sources',lambda **k:[SimpleNamespace(name='fixture')])
    monkeypatch.setattr(raw,'probe_discovery',probe)
    cache=DiscoveryCache(ttl=300)
    for _ in range(4):await raw.refresh(state,concurrency=2,timeout=1,history=CandidateHistory(),discovery_cache=cache)
    assert fetches==1 and len(await state.workers())==12


@pytest.mark.asyncio
async def test_raw_wrapper_forwards_discovery_cache(monkeypatch):
    cache=DiscoveryCache(); seen=[]
    async def refresh(state,**kwargs):seen.append(kwargs['discovery_cache']);return {}
    monkeypatch.setattr(raw,'refresh',refresh)
    await controllers._refresh_raw_proxy(None,concurrency=2,timeout=1,history=None,discovery_cache=cache)
    assert seen==[cache]


@pytest.mark.parametrize('backend',['raw_proxy','singbox'])
@pytest.mark.asyncio
async def test_real_controller_driver_uses_refill_then_normal_delay(state,monkeypatch,backend):
    from vpngate_egress import controller_status
    delays=[];caches=[];calls=0
    class StopDriver(Exception):pass
    async def noop(*args,**kwargs):return None
    async def sleep(delay):
        delays.append(delay)
        if len(delays)==2:raise StopDriver()
    async def refresh(*args,**kwargs):
        nonlocal calls
        calls+=1;caches.append(kwargs['discovery_cache'])
        n=1 if calls==1 else 126
        if backend=='raw_proxy':return {str(i):{'exit_ip':f'11.0.0.{i+1}'} for i in range(n)}
        children=kwargs['existing_children'];children.clear()
        children.update({str(i):SimpleNamespace(exit_ip=f'11.0.0.{i+1}',verified_at=time.time()) for i in range(n)})
        return children
    monkeypatch.setattr(state,'sweep',noop)
    monkeypatch.setattr(state,'reconcile_exclusive_leases',noop)
    monkeypatch.setattr(controller_status,'heartbeat',noop)
    monkeypatch.setattr(asyncio,'sleep',sleep)
    if backend=='raw_proxy':
        monkeypatch.setattr(controllers,'EgressState',lambda:state)
        monkeypatch.setattr(raw,'maintenance_loop',noop)
        monkeypatch.setattr(controllers,'_refresh_raw_proxy',refresh)
        with pytest.raises(StopDriver):await controllers.run_raw_proxy_controller(poll_interval=300,history_path=None)
    else:
        monkeypatch.setattr(sb,'EgressState',lambda:state)
        monkeypatch.setattr(sb,'heartbeat',noop)
        monkeypatch.setattr(sb,'_maintenance_loop',noop)
        monkeypatch.setattr(sb,'_retire_singbox',noop)
        monkeypatch.setattr(sb,'_cleanup_children',noop)
        monkeypatch.setattr(sb,'_refresh_singbox',refresh)
        with pytest.raises(StopDriver):await sb.run_singbox_controller(poll_interval=300)
    assert delays==[5,300] and caches[0] is caches[1]


@pytest.mark.parametrize('expired,changed',[(False,False),(True,False),(False,True)])
@pytest.mark.asyncio
async def test_singbox_inconclusive_maintenance_does_not_leak_children_or_refresh_ttl(state,monkeypatch,expired,changed):
    ob={'type':'vless','server':'fixture.invalid','server_port':443,'uuid':'fixture'}
    child=sb._SingboxChild('singbox-fixture',ob)
    stamp=time.time()-(10000 if expired else 100)
    await sb._register(state,child,'8.8.8.8',stamp)
    child.next_check=0;children={child.worker_id:child};stopped=[]
    async def bound():return True
    async def stop():stopped.append(True)
    async def partial(*a,**k):return {'verified':False,'worker_penalty':False,'error':'reflector_quorum_not_reached','reflector_votes':{'9.9.9.9' if changed else '8.8.8.8':1}}
    monkeypatch.setattr(child,'bound',bound)
    monkeypatch.setattr(child,'stop',stop)
    monkeypatch.setattr(sb,'_verify_v4_exit',partial)
    await sb._maintain_once(state,children,asyncio.Lock(),concurrency=1,timeout=1)
    w=await state.worker(child.worker_id)
    assert abs(w.verified_at-stamp)<.001
    if expired or changed:
        assert stopped and not children
        assert w.state==('quarantined' if changed else 'draining')
    else:
        assert not stopped and children and w.consecutive_failures==0


@pytest.mark.asyncio
async def test_read_only_diagnostic_reports_real_credential_shortfall(state):
    path=Path(__file__).parents[1]/'scripts'/'diagnose_egress.py'
    spec=importlib.util.spec_from_file_location('diagnose_v4_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for i in range(31):
        await raw._register(state,f'raw-fixture-{i}',f'http://p{i}.invalid:80',f'11.0.0.{i+1}',time.time())
    before=json.dumps(state.redis.hashes,sort_keys=True)
    args=SimpleNamespace(config=str(Path(__file__).parents[1]/'litellm.yaml'),slot=None,worker=None,limit=0)
    report,_=await module.inventory(state,args)
    assert report['credential_coverage']['shortfall_to_one_exit_per_credential']==74
    assert not report['credential_coverage']['capacity_ready_before_provider_region_checks']
    assert before==json.dumps(state.redis.hashes,sort_keys=True)


def test_probe_summary_distinguishes_observation_from_admission():
    summary=v.ProbeSummary()
    summary.observe({'verified':True,'exit_ip':'8.8.8.8','outcome':'verified','reflector_attempts':2,'latency_ms':20})
    summary.observe({'verified':False,'reflector_votes':{'9.9.9.9':1},'outcome':'inconclusive','reflector_attempts':5,'latency_ms':15000})
    report=summary.report()
    assert report['completed_candidates']==2
    assert report['candidates_with_public_ip_observation']==2
    assert report['quorum_verified_candidates_before_dedupe']==1
    assert report['reflector_http_attempts']==7
    assert report['outcomes']=={'verified':1,'inconclusive':1}


@pytest.mark.asyncio
async def test_candidate_max_age_also_applies_during_retry_cache_window():
    cache = DiscoveryCache(ttl=300, max_stale=3600)
    async def good(report):
        return ["candidate"]
    async def empty(report):
        return []
    await cache.get(good)
    # A failed refresh may be recent while retained candidates are too old.
    cache.loaded_at -= 3700
    value, _ = await cache.get(empty)
    assert value == []
    assert cache.last_error == "empty_feed"
