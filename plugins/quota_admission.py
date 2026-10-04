"""Atomic provider quota accounting, independent of worker concurrency.

Pending token estimates protect shared provider billing limits until measured
usage arrives. LiteLLM owns concurrency, retries and provider failover.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import time
import uuid

# All types are checked before ANY writes. Redis Lua execution is atomic but
# runtime script errors do not roll back earlier writes.
ADMIT = r'''
local spec = cjson.decode(ARGV[1])
local now = tonumber(ARGV[2])
local id = ARGV[3]
local blocked = nil
local due = 0
local scope = ''
local function block(reason, at, identity)
    if not blocked or at < 0 or (due >= 0 and at > due) then
        blocked = reason; scope = identity or ''; due = at
    end
end
for _, item in ipairs(spec.types) do
    local t = redis.call('TYPE', KEYS[item[1]])
    if type(t) == 'table' then t = t.ok end
    if t ~= 'none' and t ~= item[2] then return {0, 'quota state type mismatch'} end
end
for _, k in ipairs(spec.health) do
    if redis.call('EXISTS',KEYS[k]) == 1 then
        local ttl=redis.call('TTL',KEYS[k])
        block('credential quarantined', ttl > 0 and now+ttl or -1, KEYS[k])
    end
end
for _, k in ipairs(spec.holds or {}) do
    local value=redis.call('GET',KEYS[k])
    if value then
        local ok, hold=pcall(cjson.decode,value)
        if ok and tonumber(hold['until']) and tonumber(hold['until']) > now then
            block('runtime '..(hold.classification or 'hold'), tonumber(hold['until']), KEYS[k])
        end
    end
end
for _, k in ipairs(spec.cooldowns) do
    local at=tonumber(redis.call('GET',KEYS[k])) or 0
    if at > now then block('provider quota cooldown', at, KEYS[k]) end
end
local function sum_members(members)
    local sum = 0
    for _, member in ipairs(members) do
        local n = tonumber(string.match(member, '|([^|]+)$'))
        if not n or n < 0 then return nil end
        sum = sum + n
    end
    return sum
end
for _, r in ipairs(spec.rules) do
    local used = 0
    if r.kind == 'rolling' then
        used = sum_members(redis.call('ZRANGEBYSCORE',KEYS[r.k],'('..(now-r.seconds),'+inf'))
    elseif r.kind == 'anchored' then
        local anchor = tonumber(redis.call('GET',KEYS[r.a])) or 0
        if now < anchor + r.seconds then used = tonumber(redis.call('GET',KEYS[r.k]) or '0') end
    else
        used = tonumber(redis.call('GET',KEYS[r.k]) or '0')
    end
    if not used or used < 0 then return {0, 'invalid quota usage'} end
    if r.p then
        local pending = sum_members(redis.call('ZRANGEBYSCORE',KEYS[r.p],'('..now,'+inf'))
        if not pending then return {0, 'invalid pending quota usage'} end
        used = used + pending
    end
    if r.limit > 0 and ((r.amount > 0 and used+r.amount > r.limit) or (r.amount == 0 and used >= r.limit)) then
        local at=now+1
        if r.amount > r.limit then at=-1
        else
            local expirations={}
            if r.kind=='rolling' then
                local members=redis.call('ZRANGEBYSCORE',KEYS[r.k],'('..(now-r.seconds),'+inf','WITHSCORES')
                for i=1,#members,2 do
                    table.insert(expirations,{tonumber(members[i+1])+r.seconds,tonumber(string.match(members[i],'|([^|]+)$')) or 0})
                end
            else
                local reset=r.kind=='anchored' and ((tonumber(redis.call('GET',KEYS[r.a])) or now)+r.seconds) or r.reset_at
                table.insert(expirations,{reset,tonumber(redis.call('GET',KEYS[r.k])) or 0})
            end
            if r.p then
                local members=redis.call('ZRANGEBYSCORE',KEYS[r.p],'('..now,'+inf','WITHSCORES')
                for i=1,#members,2 do
                    table.insert(expirations,{tonumber(members[i+1]),tonumber(string.match(members[i],'|([^|]+)$')) or 0})
                end
            end
            table.sort(expirations,function(a,b) return a[1]<b[1] end)
            local remaining=used
            for _,event in ipairs(expirations) do
                remaining=remaining-event[2]; at=event[1]
                if remaining+r.amount<=r.limit then break end
            end
        end
        block(r.amount > r.limit and 'request exceeds quota window' or r.label..' remaining budget cannot fit request',at,r.scope)
    end
end
if blocked then return {0,blocked,tostring(due),scope} end
if spec.preview then return {1,'available'} end
for _, r in ipairs(spec.rules) do
    if r.metric == 'requests' and r.amount > 0 then
        if r.kind == 'rolling' then
            redis.call('ZREMRANGEBYSCORE',KEYS[r.k],'-inf',now-r.seconds)
            redis.call('ZADD',KEYS[r.k],now,id..'|'..r.amount)
            redis.call('EXPIRE',KEYS[r.k],r.ttl)
        elseif r.kind == 'anchored' then
            local anchor = tonumber(redis.call('GET',KEYS[r.a])) or 0
            if anchor <= 0 or now >= anchor + r.seconds then
                redis.call('SET',KEYS[r.a],tostring(now),'EX',r.ttl)
                redis.call('SET',KEYS[r.k],tostring(r.amount),'EX',r.ttl)
            else
                redis.call('INCRBYFLOAT',KEYS[r.k],r.amount)
                redis.call('EXPIRE',KEYS[r.k],r.ttl)
            end
        else
            redis.call('INCRBYFLOAT',KEYS[r.k],r.amount)
            redis.call('EXPIRE',KEYS[r.k],r.ttl)
        end
    elseif r.p and r.amount > 0 then
        redis.call('ZREMRANGEBYSCORE',KEYS[r.p],'-inf',now)
        redis.call('ZADD',KEYS[r.p],now+r.pending_seconds,r.member)
        redis.call('EXPIRE',KEYS[r.p],r.pending_seconds+60)
    end
end
return {1,'admitted'}
'''

RELEASE = r'''
local members=cjson.decode(ARGV[1])
for i,k in ipairs(KEYS) do
    local t=redis.call('TYPE',k)
    if type(t)=='table' then t=t.ok end
    if t~='none' and t~='zset' then return redis.error_reply('invalid reservation type') end
end
for i,k in ipairs(KEYS) do redis.call('ZREM',k,members[i]) end
return #KEYS
'''


def setting(name, default, minimum, maximum):
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be between {minimum} and {maximum}')
    return value


def estimates(kwargs):
    """Use the bundled tokenizer when available; never fetch a tokenizer here.

    token_counter can require downloading assets for some models; therefore use
    an already-initialized encoding only. UTF-8 bytes + framing is a conservative
    text fallback. Multimodal billing remains provider-authoritative.
    """
    from plugins.request_tokens import input_tokens
    prompt = input_tokens(kwargs)
    output = kwargs.get('max_completion_tokens', kwargs.get('max_tokens', 4096))
    if output is None:
        output = 4096
    output = max(0, int(output))
    return {'requests': 1.0, 'input_tokens': float(prompt), 'output_tokens': float(output),
            'tokens': float(prompt + output)}


def plan(backend, keys, amounts, *, workload='background', reservation_id=None, now=None):
    now = time.time() if now is None else now
    amounts=dict(amounts)
    pricing=backend.pricing_for_keys(keys)
    for metric,unit in (('usd','usd'),('neurons','neurons')):
        input_rate=float(pricing.get(f'input_{unit}_per_m_tokens') or 0)
        output_rate=float(pricing.get(f'output_{unit}_per_m_tokens') or 0)
        if input_rate or output_rate:
            amounts[metric]=(amounts.get('input_tokens',0)*input_rate+amounts.get('output_tokens',0)*output_rate)/1_000_000
    reservation_id = reservation_id or uuid.uuid4().hex
    redis_keys, types, pending = [], {}, []
    def key(name, kind):
        if name not in redis_keys:
            redis_keys.append(name)
        index=redis_keys.index(name)+1
        if index in types and types[index] != kind:
            raise ValueError('overlapping quota keys have incompatible types')
        types[index]=kind
        return index
    spec={'rules':[], 'cooldowns':[], 'health':[], 'holds':[],
          'lease_seconds':int(setting('PROVIDER_ADMISSION_LEASE_SECONDS', 360, 300, 3600))}
    for pid in backend.pools_for(keys):
        spec['cooldowns'].append(key(backend._cooldown_key(pid),'string'))
        for rule in backend.pools[pid].get('limits',[]):
            kind=rule.get('window','rolling'); metric=rule['metric']
            amount=float(amounts.get(metric,0)); limit=float(rule.get('limit',0))
            if not math.isfinite(amount) or amount < 0 or not math.isfinite(limit) or limit < 0:
                raise ValueError('quota amount/limit must be finite and nonnegative')
            effective = limit
            if metric == 'requests' and limit > 0:
                effective=max(1,math.floor(effective))
            row={'kind':kind,'metric':metric,'amount':amount,'limit':effective,'scope':pid,
                 'label':metric+' ('+pid.split(':',1)[0]+')'}
            if kind=='calendar':
                name,ttl=backend._calendar_key(pid,rule,now)
                row.update(k=key(name,'string'),ttl=ttl,reset_at=now+max(1,ttl-3600))
            elif kind=='anchored':
                row.update(k=key(backend._anchored_usage_key(pid,rule),'string'),
                           a=key(backend._anchor_key(pid,rule),'string'),
                           seconds=int(rule['window_seconds']),ttl=int(rule['window_seconds'])+3600)
            else:
                row.update(k=key(backend._rolling_key(pid,rule),'zset'),
                           seconds=int(rule['window_seconds']),ttl=int(rule['window_seconds'])+3600)
            if metric!='requests':
                # Pending per rule, not per family or credential alias. Every
                # request overlapping ANY pool sees the same reservation set.
                # A crashed call may have been billed. Keep the estimate for
                # the quota window, not just its concurrency lease. Calendar
                # reservations use a bucket-neutral key to survive midnight.
                identity=json.dumps([pid,rule],sort_keys=True,separators=(',',':'))
                pending_name=backend.prefix+':pending:'+hashlib.sha256(identity.encode()).hexdigest()
                row['pending_seconds']=max(spec['lease_seconds'],
                    row['seconds']+spec['lease_seconds'] if kind=='rolling' else row['ttl'])
                row['p']=key(pending_name,'zset')
                if amount:
                    row['member']=f'{reservation_id}|{amount:.17g}'
                    pending.append([pending_name,row['member']])
            spec['rules'].append(row)
    credentials=sorted({backend.lane_credentials[k] for k in keys if k in backend.lane_credentials})
    from warp_egress.provider_policy import credential_hold_key
    for credential in credentials:
        spec['health'].append(key(credential_hold_key(backend.prefix,credential),'string'))
    from plugins.runtime_policy import identity
    for lane in keys:
        ident=identity({'model_info':{'quota_lane':lane}},backend.config)
        if ident['provider']=='unknown' or ident['credential']=='unknown':
            continue
        scopes=['account','route']
        # The request-specific contract scopes are appended by inspect_request.
        for scope in scopes:
            parts=[ident['provider'],ident['credential'],scope]
            if scope!='account': parts.append(ident['model'])
            name=os.getenv('PROVIDER_RUNTIME_PREFIX','litellm:runtime:v1')+':hold:'+hashlib.sha256(json.dumps(parts).encode()).hexdigest()
            spec['holds'].append(key(name,'string'))
    spec['types']=[[index,kind] for index,kind in types.items()]
    return redis_keys, spec, {'id':reservation_id,'pending':pending,'estimates':amounts}


async def inspect_request(backend, lane, kwargs, *, estimated_amounts=None):
    """Read-only execution of the exact admission predicate, including leases."""
    metadata=kwargs.get('metadata') or {}
    amounts = estimates(kwargs) if estimated_amounts is None else estimated_amounts
    redis_keys,spec,_=plan(backend,[lane],amounts,workload=metadata.get('applypilot_workload','background'))
    from plugins.runtime_policy import identity
    from plugins.runtime_resilience import contract_kind
    ident=identity({'model_info':{'quota_lane':lane}},backend.config)
    kind=contract_kind(kwargs)
    if kind!='text':
        for scope in (kind,f"{kind}:budget:{kwargs.get('max_completion_tokens',kwargs.get('max_tokens','default'))}"):
            parts=[ident['provider'],ident['credential'],scope,ident['model']]
            name=os.getenv('PROVIDER_RUNTIME_PREFIX','litellm:runtime:v1')+':hold:'+hashlib.sha256(json.dumps(parts).encode()).hexdigest()
            if name not in redis_keys:
                redis_keys.append(name);spec['types'].append([len(redis_keys),'string'])
            spec['holds'].append(redis_keys.index(name)+1)
    spec['preview']=True
    if not redis_keys:
        return {'available':True}
    result=await backend.redis.eval(ADMIT,len(redis_keys),*redis_keys,json.dumps(spec,allow_nan=False),str(time.time()),'preview')
    def string(value): return value.decode() if isinstance(value,bytes) else str(value)
    verdict={'available':bool(result[0]),'reason':string(result[1]),
            'next_at':float(result[2]) if len(result)>2 else None,
            'scope':string(result[3]) if len(result)>3 else lane}
    if not verdict['available'] and ':hold:' in verdict['scope']:
        raw=await backend.redis.get(verdict['scope'])
        if raw:
            try: verdict['evidence_id']=json.loads(raw).get('evidence_id')
            except (ValueError,TypeError): pass
    elif not verdict['available'] and ':credential_health:' in verdict['scope']:
        raw=await backend.redis.get(verdict['scope']+':evidence')
        if raw: verdict['evidence_id']=string(raw)
    return verdict


async def admit(backend, keys, amounts, *, workload='background'):
    redis_keys,spec,receipt=plan(backend,keys,amounts,workload=workload)
    if not redis_keys:
        return True,None,None  # Virtual auto-router entry; physical hooks follow.
    result = await backend.redis.eval(ADMIT, len(redis_keys), *redis_keys,
        json.dumps(spec, allow_nan=False), str(time.time()), receipt['id'])
    reason = result[1].decode() if isinstance(result[1], bytes) else str(result[1])
    return bool(result[0]), None if result[0] else reason, receipt if result[0] else None


async def release(backend, receipt):
    if not isinstance(receipt,dict) or not receipt.get('pending'):
        return
    keys,members=zip(*receipt['pending'],strict=True)
    await backend.redis.eval(RELEASE,len(keys),*keys,json.dumps(members))
