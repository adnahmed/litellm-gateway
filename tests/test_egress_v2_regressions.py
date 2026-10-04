"""Offline regression tests: mock transports/processes, in-memory Redis, no public proxies."""
from __future__ import annotations
import asyncio
import copy
from dataclasses import replace
import fnmatch
import importlib.util
import json
from pathlib import Path
import socket
import time
from types import SimpleNamespace
import httpx
import pytest
import yaml
from vpngate_egress import verification as verify, raw_runtime as raw, singbox_controller as sb
from vpngate_egress import pool
from vpngate_egress.candidate_history import CandidateHistory
from vpngate_egress.scheduling import interleave, rotate, proxy_universe
from vpngate_egress.sources import build_sources, fetch_all
from vpngate_egress.sources.base import EgressCandidate
from vpngate_egress.sources.common import PlainListSource, parse_plain
from vpngate_egress.sources.singbox import _outbounds_from_singbox_json, github_mirror, build_singbox_sources
from warp_egress.state import EgressState, backend_allowed, _stale_exit
from warp_egress.policy import classify_failure, EgressAction, EgressEvent

class MemoryRedis:
    def __init__(self): self.hashes = {}; self.values = {}
    async def hgetall(self, key): return dict(self.hashes.get(key, {}))
    async def hset(self, key, *args, mapping=None):
        target = self.hashes.setdefault(key, {})
        target.update({str(k): str(v) for k, v in (mapping or {}).items()})
        if len(args) == 2: target[str(args[0])] = str(args[1])
        return 1
    async def hincrby(self,key,field,amount):
        h=self.hashes.setdefault(key,{});h[field]=str(int(h.get(field,0))+amount);return int(h[field])
    async def get(self,k):return self.values.get(k)
    async def mget(self,keys):return [self.values.get(k) for k in keys]
    async def set(self,k,v,*args,**kwargs):self.values[k]=str(v);return True
    async def delete(self,*keys):
        for k in keys:self.hashes.pop(k,None);self.values.pop(k,None)
        return len(keys)
    async def exists(self,k):return int(k in self.hashes or k in self.values)
    async def scan_iter(self,pattern):
        for k in sorted(set(self.hashes)|set(self.values)):
            if fnmatch.fnmatch(k,pattern):yield k
    def lock(self,*a,**k):return asyncio.Lock()
    def pipeline(self,transaction=False):
        r=self
        class P:
            def __init__(self):self.commands=[]
            def get(self,key):self.commands.append(('get',key));return self
            def hgetall(self,key):self.commands.append(('hgetall',key));return self
            async def execute(self):
                return [await getattr(r,method)(key) for method,key in self.commands]
        return P()
    async def aclose(self):pass

@pytest.fixture(autouse=True)
def capacity_fixture(monkeypatch):
    monkeypatch.setenv('EGRESS_TARGET_UNIQUE_EXITS','12')

@pytest.fixture
def state(monkeypatch):
    monkeypatch.setenv('WARP_EGRESS_REQUIRE_UNIQUE_EXIT','true')
    monkeypatch.setenv('EGRESS_ALLOWED_BACKENDS','singbox,raw_proxy,openvpn')
    return EgressState(MemoryRedis())

@pytest.fixture
def ob():return {'type':'vless','tag':'label','server':'example.invalid','server_port':443,
                 'uuid':'00000000-0000-4000-8000-000000000001','tls':{'enabled':True},
                 'transport':{'type':'ws','path':'/one'}}

def proxy(source='fixture', ip='8.8.8.8', proto='http', port=8080):
    return EgressCandidate(source, proto, f'{ip}:{port}')

@pytest.mark.parametrize('bad',['10.0.0.1','127.0.0.1','0.0.0.0','203.0.113.1','192.168.1.1','::1','2001:4860:4860::8888','nonsense',''])
def test_only_public_ipv4_exit(bad):assert not verify._is_ipv4(bad)

@pytest.mark.parametrize('good',['8.8.8.8','1.1.1.1','9.9.9.9'])
def test_public_ipv4(good):assert verify._is_ipv4(good)

@pytest.mark.parametrize('line',['127.0.0.1:80','8.8.8.8:0','8.8.8.8:65536','user:pass@8.8.8.8:80','garbage','socks4://8.8.8.8:80'])
def test_bad_plain_candidates(line):assert parse_plain(line,source='x') == []

@pytest.mark.parametrize('scheme',['http','https','socks5'])
def test_plain_protocol_preserved(scheme):assert parse_plain(f'{scheme}://8.8.8.8:80',source='x')[0].protocol == scheme

def test_raw_dedupe_preserves_protocols_and_ports():
    rows=[replace(proxy(proto=p,port=port),reported_exit_ip='1.1.1.1') for p in ('http','socks5') for port in (80,443)]
    assert len(proxy_universe(rows+rows)) == 4

def test_round_robin_sources():assert interleave({'a':[1,2,3],'b':[4,5]}) == [1,4,2,5,3]

def test_cursor_rotates_and_persists(tmp_path):
    path=tmp_path/'c.json'
    assert rotate(list(range(10)),3,path)==[0,1,2]
    assert rotate(list(range(10)),3,path)==[3,4,5]
    assert rotate(list(range(10)),3,path)==[6,7,8]
    assert rotate(list(range(10)),3,path)==[9,0,1]

def test_corrupt_cursor_recovers(tmp_path):
    path=tmp_path/'c';path.write_text('invalid')
    assert rotate([1,2,3],2,path)==[1,2]

@pytest.mark.asyncio
async def test_plain_feed_does_not_starve_second_protocol(monkeypatch):
    from vpngate_egress.sources import common
    called=[]
    async def get(url,**kw):
        called.append(url)
        return '\n'.join(f'8.8.8.8:{p}' for p in range(1000,2700)) if url=='httpfeed' else '9.9.9.9:1080'
    monkeypatch.setattr(common,'get_text',get)
    class S(PlainListSource):name='fixture';urls=[('http','httpfeed'),('socks5','socksfeed')]
    rows=await S(max_items=2).fetch()
    assert set(called)=={'httpfeed','socksfeed'}
    assert [r.protocol for r in rows]==['http','socks5']
    assert len(await S().fetch())==1701


def test_sources_added_and_warp_not_selected(monkeypatch):
    names={s.name for s in build_sources(exclude={'vpngate','vpnbook'})}
    assert {'roosterkid','proxymaster','aliilapro'} <= names
    assert len(names)==28
    monkeypatch.setenv('EGRESS_SINGBOX_INCLUDE_ALL','true')
    assert len(build_singbox_sources(None))==3
    monkeypatch.setenv('EGRESS_SINGBOX_INCLUDE_ALL','false')
    assert len(build_singbox_sources(None))==2

@pytest.mark.asyncio
async def test_source_timeout_and_failure_do_not_cancel_other_source(monkeypatch):
    monkeypatch.setenv('EGRESS_SOURCE_TIMEOUT_SECONDS','.02')
    class S:
        def __init__(self,name):self.name=name
        async def fetch(self):
            if self.name=='slow':await asyncio.sleep(.1)
            if self.name=='bad':raise ValueError('redact')
            return [proxy(self.name)]
    report={}
    rows=await fetch_all([S('good'),S('slow'),S('bad')],report=report)
    assert len(rows)==1 and report['slow']['error_type']=='TimeoutError'
    assert report['bad']['error_type']=='ValueError'

@pytest.mark.parametrize('field',['uuid','server_port','transport','tls'])
def test_identity_retains_same_listener_config_variants(ob,field):
    other=copy.deepcopy(ob)
    other[field]={'uuid':'different','server_port':444,'transport':{'type':'ws','path':'/two'},'tls':{'enabled':True,'server_name':'other.invalid'}}[field]
    assert sb._node_key(other)!=sb._node_key(ob)

def test_tag_only_changes_do_not_duplicate(ob):
    assert sb._node_key({**ob,'tag':'different'})==sb._node_key(ob)

def test_credentials_are_not_in_worker_id(ob):
    assert ob['uuid'] not in sb._worker_id('a',sb._node_key(ob))

def test_generated_config_no_warp_or_direct_and_dns_explicit(ob):
    ob['tls']['insecure']=True
    cfg=sb._build_node_config(ob,12345)
    assert [o['type'] for o in cfg['outbounds']]==['vless']
    assert cfg['outbounds'][0]['tls']['insecure'] is False
    assert cfg['outbounds'][0]['domain_resolver']=='bootstrap'
    assert cfg['route']['final']=='node' and cfg['route']['default_domain_resolver']=='bootstrap'
    assert cfg['dns']['servers']==[{'type':'local','tag':'bootstrap'}]
    assert ob['tls']['insecure'] is True  # no mutation of parsed source data

@pytest.mark.parametrize('bad_type',['wireguard','direct','selector','urltest','socks','http'])
def test_disallowed_types_rejected(ob,bad_type):
    with pytest.raises(ValueError):sb._build_node_config({**ob,'type':bad_type},12345)

@pytest.mark.parametrize('field',['detour','bind_interface','netns','plugin','plugin_opts'])
def test_chained_or_external_config_rejected(ob,field):
    with pytest.raises(ValueError):sb._build_node_config({**ob,field:'warp'},12345)


def test_feed_endpoints_not_imported(ob):
    payload={'outbounds':[ob,{'type':'wireguard','server':'1.1.1.1','server_port':2408}, {**ob,'detour':'warp'}],
             'endpoints':[{'type':'wireguard','tag':'warp'}]}
    result=_outbounds_from_singbox_json(json.dumps(payload).encode())
    assert result==[ob]

def test_github_mirror_path():
    assert github_mirror('https://raw.githubusercontent.com/owner/repo/main/verified/singbox.json')=='https://cdn.jsdelivr.net/gh/owner/repo@main/verified/singbox.json'

@pytest.mark.asyncio
async def test_verifier_quorum_and_no_environment_proxy(monkeypatch):
    captured={}
    original=httpx.AsyncClient
    async def transport(req):
        return httpx.Response(200,text='8.8.8.8' if req.url.host!='ifconfig.co' else '9.9.9.9')
    def client(**kwargs):
        captured.update(kwargs)
        kwargs.pop('proxy')
        return original(**kwargs,transport=httpx.MockTransport(transport))
    monkeypatch.setattr(verify.httpx,'AsyncClient',client)
    row=await verify.verify_public_ipv4('socks5://proxy.invalid:1080',timeout=1)
    assert row['verified'] and row['exit_ip']=='8.8.8.8'
    assert captured['proxy']=='socks5://proxy.invalid:1080'
    import ssl
    assert captured['trust_env'] is False
    assert captured['verify'].verify_mode == ssl.CERT_REQUIRED
    assert captured['verify'].check_hostname is True
    assert len(row['reflectors'])==2 and row['checked_at']>0

@pytest.mark.asyncio
async def test_verifier_missing_dependency_not_dead_proxy(monkeypatch):
    def bad(**kwargs):raise ImportError('socksio missing with secret')
    monkeypatch.setattr(verify.httpx,'AsyncClient',bad)
    row=await verify.verify_public_ipv4('socks5://user:secret@proxy.invalid:1080',timeout=1)
    assert row['error']=='client_setup:missing_dependency'
    assert 'secret' not in json.dumps(row)

@pytest.mark.asyncio
async def test_verifier_failure_status_and_deadline(monkeypatch):
    monkeypatch.setattr(verify, 'REFLECTOR_V4_URLS', ('https://api.ipify.org', 'https://ipv4.icanhazip.com', 'https://ifconfig.co/ip'))
    original=httpx.AsyncClient
    async def transport(req):
        if req.url.host=='api.ipify.org':return httpx.Response(429,text='rate limited')
        if req.url.host=='ifconfig.co':return httpx.Response(200,text='127.0.0.1')
        await asyncio.sleep(1);return httpx.Response(200,text='8.8.8.8')
    def client(**kw):kw.pop('proxy');return original(**kw,transport=httpx.MockTransport(transport))
    monkeypatch.setattr(verify.httpx,'AsyncClient',client)
    started=time.monotonic();row=await verify.verify_public_ipv4('http://proxy.invalid:80',timeout=.03)
    assert not row['verified'] and time.monotonic()-started<.5
    assert row['error_counts']=={'http_429':1,'timeout':1,'not_public_ipv4':1}

@pytest.mark.parametrize('urls,quorum',[(('https://one.invalid/a','https://one.invalid/b'),2),(('http://a.invalid','https://b.invalid'),2),(('https://a.invalid','https://b.invalid'),1)])
def test_quorum_configuration_fails_closed(monkeypatch,urls,quorum):
    monkeypatch.setattr(verify,'REFLECTOR_V4_URLS',urls);monkeypatch.setattr(verify,'REFLECTOR_QUORUM',quorum)
    with pytest.raises(ValueError):verify.reflector_urls()


def test_dns_chain_categorized():
    try:
        try:raise socket.gaierror(-2,'name not found')
        except Exception as cause:raise httpx.ConnectError('wrapped') from cause
    except Exception as exc:assert verify.error_kind(exc)=='dns_error'

@pytest.mark.asyncio
async def test_admission_streams_before_slowest_probe():
    event=asyncio.Event();release=asyncio.Event();seen=[]
    async def fake(url,**kw):
        if '9.9.9.9' in url:await release.wait()
        return {'verified':True,'exit_ip':'8.8.8.8','checked_at':time.time()}
    async def accept(row):seen.append(row);event.set()
    task=asyncio.create_task(pool.probe_candidates([proxy(),proxy(ip='9.9.9.9')],probe_fn=fake,on_result=accept,timeout=1))
    await asyncio.wait_for(event.wait(),1)
    assert len(seen)==1 and not task.done()
    release.set();await task

@pytest.mark.asyncio
async def test_one_probe_exception_does_not_kill_batch():
    async def fake(url,**kw):
        if '9.9.9.9' in url:raise RuntimeError('fixture')
        return {'verified':True,'exit_ip':'8.8.8.8'}
    rows=await pool.probe_candidates([proxy(),proxy(ip='9.9.9.9')],probe_fn=fake)
    assert [r.verified for r in rows]==[True,False]

@pytest.mark.asyncio
async def test_singbox_freshness_is_completion_time(state,ob):
    child=sb._SingboxChild('singbox-test',ob)
    done=time.time();await sb._register(state,child,'8.8.8.8',done)
    w=await state.worker(child.worker_id)
    assert abs(w.verified_at-done)<1e-6 and not _stale_exit(w,done+1)
    assert _stale_exit(w,done+sb.SINGBOX_VERIFICATION_TTL+1)

@pytest.mark.asyncio
async def test_raw_admission_report_uses_preinsert_snapshot(state,monkeypatch,tmp_path):
    monkeypatch.setattr(raw,'CURSOR_PATH',tmp_path/'raw.json')
    monkeypatch.setattr(raw,'resolve_target_active',lambda:2);monkeypatch.setattr(raw,'resolve_target_healthy',lambda _:2)
    monkeypatch.setattr(raw,'resolve_max_candidates',lambda *a:2)
    monkeypatch.setattr(raw,'build_sources',lambda **kw:[SimpleNamespace(name='fixture')])
    async def fetched(*args,report=None,**kw):report['fixture']={'candidates':1};return [proxy()]
    monkeypatch.setattr(raw,'fetch_all',fetched)
    async def probe(url,**kw):return {'verified':True,'exit_ip':'8.8.8.8','checked_at':time.time()}
    monkeypatch.setattr(raw,'probe_discovery',probe)
    rows=await raw.refresh(state,concurrency=2,timeout=1)
    assert len(rows)==1
    status=await state.redis.hgetall(f'{state.prefix}:controller:raw_proxy:status')
    assert json.loads(status['source_contribution'])['fixture']['new_unique_exit_ips']==1

@pytest.mark.asyncio
async def test_feed_outage_does_not_retire_raw_workers(state,monkeypatch,tmp_path):
    await raw._register(state,'raw-test','http://8.8.8.8:80','8.8.8.8',time.time())
    async def fetched(*a,**kw):return []
    monkeypatch.setattr(raw,'fetch_all',fetched);monkeypatch.setattr(raw,'CURSOR_PATH',tmp_path/'c')
    rows=await raw.refresh(state,concurrency=1,timeout=1)
    assert 'raw-test' in rows and (await state.worker('raw-test')).state=='available'

@pytest.mark.asyncio
async def test_raw_failed_refresh_does_not_extend_ttl(state,monkeypatch):
    done=time.time()-100;await raw._register(state,'raw-test','http://8.8.8.8:80','8.8.8.8',done)
    async def failed(*a,**kw):return {'verified':False,'error':'fixture_failure','checked_at':time.time()}
    monkeypatch.setattr(raw,'verify_public_ipv4',failed)
    await raw.maintain_once(state,asyncio.Lock(),concurrency=1,timeout=1,next_checks={})
    w=await state.worker('raw-test')
    assert abs(w.verified_at-done)<1e-6 and w.consecutive_failures==1

@pytest.mark.asyncio
async def test_raw_maintenance_respects_concurrent_quarantine(state,monkeypatch):
    await raw._register(state,'raw-test','http://8.8.8.8:80','8.8.8.8',time.time()-10)
    async def success(*a,**kw):
        await state.redis.hset(state.worker_key('raw-test'),mapping={'quarantine_until':time.time()+100,'state':'quarantined'})
        return {'verified':True,'exit_ip':'8.8.8.8','checked_at':time.time()}
    monkeypatch.setattr(raw,'verify_public_ipv4',success)
    await raw.maintain_once(state,asyncio.Lock(),concurrency=1,timeout=1,next_checks={'raw-test':0})
    assert (await state.worker('raw-test')).state=='quarantined'

@pytest.mark.asyncio
async def test_historical_raw_registry_is_bounded(state):
    for i in range(150):await raw._register(state,f'raw-{i}','http://8.8.8.8:80','8.8.8.8',time.time()-i)
    assert len(raw._managed_candidates(await state.workers(),12))==12

@pytest.mark.asyncio
async def test_singbox_historical_rows_do_not_bypass_budget(state,ob,monkeypatch,tmp_path):
    for i in range(648):
        await state.upsert_worker(f'singbox-old-{i}','socks5://old:1080',False,backend='singbox',state='dead')
    monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'c')
    rows={'fixture':[{'outbound':{**ob,'uuid':str(i)}} for i in range(100)]}
    live,new=sb._select_candidates(rows,CandidateHistory(),available_exits=set(),registered_ids=set(),max_candidates=7,target_healthy=10)
    assert live==[] and len(new)==7

@pytest.mark.asyncio
async def test_singbox_empty_feed_keeps_child_handles(state,ob,monkeypatch,tmp_path):
    child=sb._SingboxChild('singbox-test',ob)
    child.exit_ip='8.8.8.8';child.verified_at=time.time()
    children={child.worker_id:child}
    async def empty(*a,**k):return {}
    monkeypatch.setattr(sb,'_discover_nodes',empty);monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'c')
    result=await sb._refresh_singbox(state,existing_children=children,history=CandidateHistory(),concurrency=1,timeout=1)
    assert result[child.worker_id] is child

@pytest.mark.asyncio
async def test_maintenance_runs_during_blocked_discovery(state,ob,monkeypatch,tmp_path):
    child=sb._SingboxChild('singbox-test',ob);await sb._register(state,child,'8.8.8.8',time.time()-100)
    child.next_check=0;children={child.worker_id:child};release=asyncio.Event();entered=asyncio.Event();admission=asyncio.Lock()
    async def discover(*a,**k):entered.set();await release.wait();return {}
    async def bound():return True
    async def verified(*a,**k):return {'verified':True,'exit_ip':'8.8.8.8','checked_at':time.time()}
    monkeypatch.setattr(sb,'_discover_nodes',discover);monkeypatch.setattr(child,'bound',bound)
    monkeypatch.setattr(sb,'_verify_v4_exit',verified);monkeypatch.setattr(sb,'CURSOR_PATH',tmp_path/'c')
    task=asyncio.create_task(sb._refresh_singbox(state,existing_children=children,history=CandidateHistory(),concurrency=1,timeout=1,admission=admission))
    await entered.wait();await sb._maintain_once(state,children,admission,concurrency=1,timeout=1)
    assert not task.done() and time.time()-(await state.worker(child.worker_id)).verified_at<1
    release.set();await task

@pytest.mark.asyncio
async def test_singbox_quarantine_not_undone_midprobe(state,ob,monkeypatch):
    child=sb._SingboxChild('singbox-test',ob);await sb._register(state,child,'8.8.8.8',time.time()-20);child.next_check=0
    async def bound():return True
    async def verified(*a,**k):
        await state.redis.hset(state.worker_key(child.worker_id),mapping={'state':'quarantined','quarantine_until':time.time()+100})
        return {'verified':True,'exit_ip':'8.8.8.8','checked_at':time.time()}
    monkeypatch.setattr(child,'bound',bound);monkeypatch.setattr(sb,'_verify_v4_exit',verified)
    await sb._maintain_once(state,{child.worker_id:child},asyncio.Lock(),concurrency=1,timeout=1)
    assert (await state.worker(child.worker_id)).state=='quarantined'

@pytest.mark.parametrize('text,label',[('unknown field secret','config_unknown_field'),('address already in use','listener_port_collision'),('no such host password','dns_error'),('certificate secret','tls_certificate_error')])
def test_child_error_redaction(text,label):assert sb.child_error_category(text)==label

@pytest.mark.asyncio
async def test_warp_rejected_even_with_override(state,monkeypatch):
    monkeypatch.setenv('EGRESS_ALLOWED_BACKENDS','warp,singbox,raw_proxy')
    for wid,backend in [('warp-01','singbox'),('wow-01','raw_proxy'),('retired','warp')]:
        await state.upsert_worker(wid,'http://8.8.8.8:80',True,exit_ip='8.8.8.8',exit_verified=True,backend=backend)
        assert not backend_allowed(await state.worker(wid))
    assert await state.assign_lease('key') is None

@pytest.mark.asyncio
async def test_unique_exit_exclusivity_preserved(state):
    for wid,ip in [('raw-one','8.8.8.8'),('raw-two','9.9.9.9'),('raw-three','9.9.9.9')]:
        await raw._register(state,wid,'http://8.8.8.8:80',ip,time.time())
    a,b,c=[await state.assign_lease(f'credential-{n}') for n in range(3)]
    assert a and b and a.exit_ip!=b.exit_ip and c is None


def test_429_does_not_rotate():
    exc=RuntimeError('All connection attempts failed');exc.status_code=429
    assert classify_failure(exc)==(EgressEvent.PROVIDER_429,EgressAction.LET_LITELLM_HANDLE)


def test_wrapped_connection_error_counts_worker_failure():
    exc=RuntimeError('GroqException - All connection attempts failed');exc.status_code=500
    assert classify_failure(exc)[1]==EgressAction.MARK_WORKER_FAILURE

@pytest.mark.asyncio
async def test_diagnostic_reports_stale_workers_with_zero_capacity(state,tmp_path):
    path=Path(__file__).parents[1]/'scripts/diagnose_egress.py'
    spec=importlib.util.spec_from_file_location('diag_fixture',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    await raw._register(state,'raw-stale','http://8.8.8.8:80','8.8.8.8',time.time()-10000)
    args=SimpleNamespace(config=str(tmp_path/'missing'),slot=None,worker=None,limit=3,probe_stale=False)
    report,sample=await module.inventory(state,args)
    assert report['capacity']['fresh_verified_workers']==0
    assert sample and report['sample_workers'][0]['verification_age_seconds']>=10000
    assert set(report['controllers'])=={'singbox','raw_proxy'}


def test_compose_no_warp_services_and_controller_wiring():
    guides=Path(__file__).parents[1];data=yaml.safe_load((guides/'docker-compose.litellm.yml').read_text())
    assert not any('warp' in name for name in data['services'])
    for name in ('egress-singbox-controller','egress-raw-proxy-controller'):
        row=data['services'][name]
        assert row['depends_on']['redis']['condition']=='service_healthy'
        assert 'EGRESS_SOURCE_TIMEOUT_SECONDS' in row['environment']
        assert row['healthcheck'] and 'ports' not in row
    image=(guides/'Dockerfile.singbox-controller').read_text()
    assert ':latest' not in image and '@sha256:' in image and '--self-check' in image

@pytest.mark.asyncio
@pytest.mark.parametrize('module,class_name', [
    ('hproxy','HProxySource'), ('databay','DatabaySource'),
    ('jetkai','JetKaiSource'), ('proxifly','ProxiflySource'),
])
async def test_legacy_plain_adapters_fetch_every_protocol(monkeypatch, module, class_name):
    import importlib
    from vpngate_egress.sources import common
    cls = getattr(importlib.import_module(f'vpngate_egress.sources.{module}'), class_name)
    called = []
    async def get(url, **kw):
        called.append(url)
        return '9.9.9.9:1080' if 'socks5' in url else '\n'.join(f'8.8.8.8:{p}' for p in range(8000,8010))
    monkeypatch.setattr(common, 'get_text', get)
    rows = await cls(max_items=3).fetch()
    assert len(called) == len(cls.urls)
    assert 'socks5' in {r.protocol for r in rows}
    assert all(r.protocol != 'https' for r in rows)  # bare entries are HTTP CONNECT

@pytest.mark.asyncio
async def test_child_owns_local_process_and_removes_config(tmp_path, monkeypatch, ob):
    """A local fake binary tests lifecycle only, NOT real sing-box protocols."""
    import sys
    executable = tmp_path / 'fake-sing-box'
    executable.write_text(f'#!{sys.executable}\n' + '''import json,socket,sys,time
with open(sys.argv[sys.argv.index('-c')+1]) as f: cfg=json.load(f)
s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
s.bind(('127.0.0.1',cfg['inbounds'][0]['listen_port'])); s.listen(8)
print('fixture running',file=sys.stderr,flush=True)
while True:
    c,_=s.accept(); c.close()
''')
    executable.chmod(0o700)
    monkeypatch.setattr(sb,'SINGBOX_BIN',str(executable))
    monkeypatch.setattr(sb,'WORK_DIR',tmp_path/'configs')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
    child = sb._SingboxChild('singbox-fixture-local',ob)
    child.port = port
    try:
        await child.start()
        handle = child.proc
        assert await child.wait_bound(attempts=40,delay=.025)
        assert child.proc is handle and handle.returncode is None
        assert child.cfg_path.exists()
        assert child.cfg_path.stat().st_mode & 0o077 == 0
    finally:
        await child.stop()
    assert handle.returncode is not None
    assert child.proc is None and not child.cfg_path.exists()
    assert not await sb._port_open(port)

@pytest.mark.asyncio
async def test_colliding_hashed_ports_are_resolved(state, tmp_path, monkeypatch, ob):
    monkeypatch.setattr(sb, 'CURSOR_PATH', tmp_path/'cursor')
    monkeypatch.setattr(sb, '_socks_port', lambda key: 21000)
    nodes = [ob, {**ob, 'uuid':'different'}]
    async def discover(report=None): return {'fixture':[{'outbound':o} for o in nodes]}
    async def port_open(port): return False
    async def start(self): self.test_started = True
    async def wait(self): return True
    async def stop(self): self.test_started = False
    async def check(url, **kw):
        port = int(url.rsplit(':',1)[1])
        return {'verified':True,'exit_ip':f'8.8.8.{port-20990}','checked_at':time.time()}
    monkeypatch.setattr(sb,'_discover_nodes',discover)
    monkeypatch.setattr(sb,'_port_open',port_open)
    monkeypatch.setattr(sb._SingboxChild,'start',start)
    monkeypatch.setattr(sb._SingboxChild,'wait_bound',wait)
    monkeypatch.setattr(sb._SingboxChild,'stop',stop)
    monkeypatch.setattr(sb,'_verify_v4_exit',check)
    children = await sb._refresh_singbox(state, concurrency=2, timeout=.1, history=CandidateHistory())
    assert len(children)==2
    assert {c.port for c in children.values()} == {21000,21001}
    for wid in children:
        assert (await state.worker(wid)).verified_at > time.time()-1

@pytest.mark.asyncio
async def test_history_failure_is_protocol_scoped():
    history = CandidateHistory()
    bad = proxy(proto='http')
    good = proxy(proto='socks5')
    for _ in range(3):
        history.record_failure(bad.source, bad.proxy_url, reason='http_not_supported')
    async def verify_good(url, **kw):
        assert url == good.proxy_url
        return {'verified':True,'exit_ip':'9.9.9.9','checked_at':time.time()}
    rows = await pool.probe_candidates([bad,good], history=history, probe_fn=verify_good,
                                      history_key=lambda c:c.proxy_url)
    assert not rows[0].verified and rows[1].verified
