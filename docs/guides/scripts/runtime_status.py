"""List temporary runtime holds, or clear a narrowly selected hold after repair.

Run inside LiteLLM so the same Redis URL/prefix/credentials are used.
No provider calls. Clearing a hold does not reset quota counters or provider quotas.
"""
import argparse
import asyncio
import json
import os
import time
from redis.asyncio import Redis

async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider")
    ap.add_argument("--credential", help="Credential SLOT name, not an API key value")
    ap.add_argument("--model")
    ap.add_argument("--scope")
    ap.add_argument("--clear", action="store_true")
    args = ap.parse_args()
    if args.clear and not (args.provider and args.credential and args.scope):
        ap.error("--clear requires --provider, --credential and --scope; route holds also require --model")
    if args.clear and args.scope != "account" and not args.model:
        ap.error("Clearing a route/contract hold requires --model")
    url = os.getenv("REDIS_URL") or "redis://%s:%s/%s" % (os.getenv("REDIS_HOST", "localhost"), os.getenv("REDIS_PORT", "6379"), os.getenv("REDIS_DB", "0"))
    client = Redis.from_url(url, decode_responses=True, socket_connect_timeout=3, socket_timeout=3,
        **({"password": os.environ["REDIS_PASSWORD"]} if os.getenv("REDIS_PASSWORD") and not os.getenv("REDIS_URL") else {}))
    count = 0
    try:
        async for key in client.scan_iter(match=os.getenv("PROVIDER_RUNTIME_PREFIX", "litellm:runtime:v1") + ":hold:*", count=100):
            raw = await client.get(key)
            try:
                state = json.loads(raw or "{}")
                if float(state.get("until", 0)) <= time.time():
                    continue
            except (TypeError, ValueError):
                continue
            if any(getattr(args, f) and state.get(f) != getattr(args, f) for f in ("provider", "credential", "model", "scope")):
                continue
            row = {f: state.get(f) for f in ("provider", "credential", "model", "scope", "classification")}
            row["remaining_seconds"] = max(0, int(float(state["until"]) - time.time()))
            if args.clear:
                # Don't delete a concurrent new failure that arrived since the read.
                row["cleared"] = bool(await client.eval("if redis.call('get',KEYS[1]) == ARGV[1] then return redis.call('del',KEYS[1]) else return 0 end", 1, key, raw))
            print(json.dumps(row))
            count += 1
        print("Matching active holds:", count)
    except Exception as exc:
        print("Runtime hold store unavailable (" + type(exc).__name__ + ")")
        return 2
    finally:
        await client.aclose()
    return 0

if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
