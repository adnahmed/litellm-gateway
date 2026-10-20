"""Bounded Redis compare-and-set operations for one credential lease.

Python performs discovery/selection; Redis validates the observed versions and
commits ownership in one command. No scan, lock lease, renewal task or retry loop
runs inside an atomic operation. Existing redis-py is the only dependency.
"""
from __future__ import annotations

import json

LEASE_FIELDS = ("worker_id", "exit_ip", "generation", "assigned_at", "revision")
ROUTING_FIELDS = ("worker_id", "proxy_url", "healthy", "state", "exit_ip", "exit_verified",
                  "backend", "verified_at", "verification_ttl", "expires_at", "generation",
                  "country_code", "country_exit_ip", "country_verified_at")


def snapshot(row, fields=LEASE_FIELDS):
    return {field: row.get(field, "") for field in fields}


def payload(credential_id, row, **values):
    return json.dumps({"credential": credential_id, "exists": bool(row),
                       "expected": snapshot(row), **values}, separators=(",", ":"))


# KEYS[1] is always the credential's lease, including in orphan pruning.
_MATCH = """
local p = cjson.decode(ARGV[1])
if (redis.call('EXISTS', KEYS[1]) == 1) ~= p.exists then return 0 end
for field, value in pairs(p.expected) do
    if (redis.call('HGET', KEYS[1], field) or '') ~= value then return 0 end
end
"""
_WORKER = """
for field, value in pairs(p.worker) do
    if (redis.call('HGET', KEYS[2], field) or '') ~= value then return -1 end
end
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
if p.valid_until > 0 and now > p.valid_until then return -4 end
if now < p.not_before then return -4 end
local worker_owner = redis.call('GET', KEYS[3])
local exit_owner = p.has_exit and redis.call('GET', KEYS[4]) or false
"""

# 1 lease, 2 candidate record, 3/4 candidate claims, 5/6 prior claims, 7 denial key.
ASSIGN = _MATCH + _WORKER + """
if worker_owner and worker_owner ~= p.credential then return -2 end
if exit_owner and exit_owner ~= p.credential then return -3 end
if p.check_denied and redis.call('EXISTS', KEYS[7]) == 1 then return -5 end
local old_worker_owner = p.old_worker and redis.call('GET', KEYS[5]) or false
local old_exit_owner = p.old_exit and redis.call('GET', KEYS[6]) or false
-- All reads/type checks precede mutation.
local last_used = tonumber(redis.call('HGET', KEYS[1], 'last_used_at') or '0') or 0
redis.call('SET', KEYS[3], p.credential)
if p.has_exit then redis.call('SET', KEYS[4], p.credential) end
for field, value in pairs(p.lease) do
    if field ~= 'last_used_at' or tonumber(value) >= last_used then
        redis.call('HSET', KEYS[1], field, value)
    end
end
if p.old_worker and KEYS[5] ~= KEYS[3] and old_worker_owner == p.credential then
    redis.call('DEL', KEYS[5])
end
if p.old_exit and (not p.has_exit or KEYS[6] ~= KEYS[4]) and old_exit_owner == p.credential then
    redis.call('DEL', KEYS[6])
end
return 1
"""
VALIDATE = _MATCH + _WORKER + """
if worker_owner ~= p.credential then return -2 end
if p.has_exit and exit_owner ~= p.credential then return -3 end
return 1
"""
# 1 lease, 2 prior worker claim, 3 prior exit claim. A stale reader cannot delete
# a successor, even when the successor uses the same credential and worker.
RELEASE = _MATCH + """
local worker_owner = p.old_worker and redis.call('GET', KEYS[2]) or false
local exit_owner = p.old_exit and redis.call('GET', KEYS[3]) or false
if worker_owner == p.credential then redis.call('DEL', KEYS[2]) end
if exit_owner == p.credential then redis.call('DEL', KEYS[3]) end
redis.call('DEL', KEYS[1])
return 1
"""
PRUNE = _MATCH + """
if redis.call('GET', KEYS[2]) ~= p.credential then return 0 end
redis.call('DEL', KEYS[2])
return 1
"""
TOUCH = _MATCH + """
if not p.exists then return 0 end
redis.call('HSET', KEYS[1], 'last_used_at', ARGV[2])
return 1
"""

_TRANSPORT_WORKER = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
if ARGV[1] ~= '' and (redis.call('HGET', KEYS[1], 'exit_ip') or '') ~= ARGV[1] then return 0 end
if ARGV[2] ~= '' and (redis.call('HGET', KEYS[1], 'proxy_url') or '') ~= ARGV[2] then return 0 end
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
"""
TRANSPORT_FAILURE = _TRANSPORT_WORKER + """
local failures = redis.call('HINCRBY', KEYS[1], 'transport_failures', 1)
redis.call('HINCRBY', KEYS[1], 'consecutive_failures', 1)
redis.call('HSET', KEYS[1], 'last_failure_at', tostring(now), 'last_failure_reason', ARGV[3])
if failures >= tonumber(ARGV[4]) then
    local until_at = math.max(now + tonumber(ARGV[5]), tonumber(redis.call('HGET', KEYS[1], 'quarantine_until') or '0'))
    redis.call('HSET', KEYS[1], 'healthy', '0', 'state', 'quarantined', 'quarantine_until', tostring(until_at))
end
return failures
"""
TRANSPORT_SUCCESS = _TRANSPORT_WORKER + """
redis.call('HSET', KEYS[1], 'consecutive_failures', '0', 'transport_failures', '0', 'last_success_at', tostring(now))
return 1
"""
UPSERT_WORKER = """
local p = cjson.decode(ARGV[1])
local same = (redis.call('HGET', KEYS[1], 'exit_ip') or '') == p.exit_ip
    and (redis.call('HGET', KEYS[1], 'proxy_url') or '') == p.proxy_url
local failures = same and tonumber(redis.call('HGET', KEYS[1], 'transport_failures') or '0') or 0
p.transport_failures = tostring(failures)
if not same then
    p.country_code = ''
    p.country_exit_ip = ''
    p.country_verified_at = '0'
    p.country_checked_at = '0'
    p.country_source = ''
end
if same then
    local t = redis.call('TIME')
    local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
    local quarantine = tonumber(redis.call('HGET', KEYS[1], 'quarantine_until') or '0')
    if quarantine > now then
        p.healthy = '0'
        p.state = redis.call('HGET', KEYS[1], 'state') or 'quarantined'
        p.quarantine_until = tostring(quarantine)
    end
    if failures > 0 then
        p.consecutive_failures = tostring(math.max(failures, tonumber(redis.call('HGET', KEYS[1], 'consecutive_failures') or '0')))
    end
end
for field, value in pairs(p) do redis.call('HSET', KEYS[1], field, value) end
return 1
"""
