from __future__ import annotations

import fnmatch

import pytest

from warp_egress.state import EgressState


class _Lock:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


class _Pipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops: list[tuple[str, str]] = []

    def get(self, key: str):
        self.ops.append(("get", key))
        return self

    async def execute(self):
        return [await self.redis.get(key) for _, key in self.ops]


class MemoryRedis:
    def __init__(self):
        self.hashes: dict[str, dict[str, str]] = {}
        self.values: dict[str, str] = {}

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def hset(self, key, *args, mapping=None):
        target = self.hashes.setdefault(key, {})
        if mapping:
            target.update({str(k): str(v) for k, v in mapping.items()})
        if len(args) == 2:
            target[str(args[0])] = str(args[1])
        return 1

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value):
        self.values[key] = str(value)
        return True

    async def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)
            self.hashes.pop(key, None)
        return len(keys)

    async def exists(self, key):
        return int(key in self.values or key in self.hashes)

    async def hincrby(self, key, field, amount):
        target = self.hashes.setdefault(key, {})
        target[field] = str(int(target.get(field, "0")) + amount)
        return int(target[field])

    def lock(self, *args, **kwargs):
        return _Lock()

    def pipeline(self, transaction=False):
        return _Pipeline(self)

    async def scan_iter(self, pattern):
        for key in sorted(set(self.values) | set(self.hashes)):
            if fnmatch.fnmatch(key, pattern):
                yield key

    async def aclose(self):
        return None


@pytest.mark.asyncio
async def test_two_credentials_never_share_worker_or_verified_exit(monkeypatch):
    monkeypatch.setenv("WARP_EGRESS_REQUIRE_UNIQUE_EXIT", "true")
    state = EgressState(MemoryRedis())
    await state.upsert_worker("warp-01", "http://warp-01:8080", True, exit_ip="1.1.1.1", external_exit_ip="1.1.1.1", exit_verified=True)
    await state.upsert_worker("warp-02", "http://warp-02:8080", True, exit_ip="2.2.2.2", external_exit_ip="2.2.2.2", exit_verified=True)
    # Third daemon exists but is not a third public egress.
    await state.upsert_worker("warp-03", "http://warp-03:8080", True, exit_ip="2.2.2.2", external_exit_ip="2.2.2.2", exit_verified=True)

    a = await state.assign_lease("cred_a")
    b = await state.assign_lease("cred_b")
    c = await state.assign_lease("cred_c")

    assert a is not None and b is not None
    assert a.worker_id != b.worker_id
    assert a.exit_ip != b.exit_ip
    assert c is None  # fail closed: only two unique verified exits exist
    assert (await state.isolation_audit())["ok"] is True


@pytest.mark.asyncio
async def test_reconcile_revokes_later_lease_if_cloudflare_exits_converge(monkeypatch):
    monkeypatch.setenv("WARP_EGRESS_REQUIRE_UNIQUE_EXIT", "true")
    state = EgressState(MemoryRedis())
    await state.upsert_worker("warp-01", "http://warp-01:8080", True, exit_ip="1.1.1.1", external_exit_ip="1.1.1.1", exit_verified=True)
    await state.upsert_worker("warp-02", "http://warp-02:8080", True, exit_ip="2.2.2.2", external_exit_ip="2.2.2.2", exit_verified=True)

    first = await state.assign_lease("cred_a")
    second = await state.assign_lease("cred_b")
    assert first is not None and second is not None

    # Simulate a WARP reconnect/routing change causing warp-02 to converge on warp-01's exit.
    await state.upsert_worker("warp-02", "http://warp-02:8080", True, exit_ip="1.1.1.1", external_exit_ip="1.1.1.1", exit_verified=True)
    result = await state.reconcile_exclusive_leases()

    assert len(result["revoked"]) == 1
    assert result["revoked"][0]["reason"] == "exit_ip_collision"
    assert (await state.isolation_audit())["ok"] is True
