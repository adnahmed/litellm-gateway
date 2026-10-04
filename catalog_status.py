#!/usr/bin/env python3
"""Print Redis-backed provider catalog-change suspects from provider_change_detector.py."""
from __future__ import annotations
import argparse, asyncio, json, os
from redis.asyncio import Redis

async def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--min-score',type=float,default=0.5)
    ap.add_argument('--limit',type=int,default=100)
    ap.add_argument('--json',action='store_true')
    a=ap.parse_args()
    prefix=os.getenv('PROVIDER_CHANGE_PREFIX','litellm:catalog_change')
    url=os.getenv('REDIS_URL')
    r=Redis.from_url(url,decode_responses=True) if url else Redis(
        host=os.getenv('REDIS_HOST','localhost'),port=int(os.getenv('REDIS_PORT','6379')),
        password=os.getenv('REDIS_PASSWORD') or None,db=int(os.getenv('REDIS_DB','0')),decode_responses=True)
    rows=[]
    for lane,score in await r.zrevrange(f'{prefix}:suspects',0,a.limit-1,withscores=True):
        if float(score)<a.min_score: continue
        state=await r.hgetall(f'{prefix}:state:{lane}')
        if state: rows.append(state)
    if a.json:
        print(json.dumps(rows,indent=2,sort_keys=True))
    else:
        if not rows:
            print('No catalog-refresh suspects at or above threshold.')
        for x in rows:
            print(f"{float(x.get('refresh_score',0)):>4.2f}  {x.get('provider','?'):<12} {x.get('model','?'):<48} "
                  f"{x.get('failures_in_window','?')}x {x.get('status') or '-':>3}  {x.get('classification','?')}")
    await r.aclose()

if __name__=='__main__': asyncio.run(main())
