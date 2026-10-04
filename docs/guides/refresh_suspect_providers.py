#!/usr/bin/env python3
"""Turn strong catalog-change suspicion into targeted provider updater runs.

Dry-run is the default. This script never rewrites/reloads LiteLLM itself; provider JSON refresh
must succeed first, after which the normal generator/validator step remains explicit.
"""
from __future__ import annotations
import argparse, asyncio, os, subprocess, sys
from pathlib import Path
from redis.asyncio import Redis

async def suspect_providers(min_score: float, limit: int) -> list[str]:
    prefix=os.getenv('PROVIDER_CHANGE_PREFIX','litellm:catalog_change')
    url=os.getenv('REDIS_URL')
    r=Redis.from_url(url,decode_responses=True) if url else Redis(
        host=os.getenv('REDIS_HOST','localhost'),port=int(os.getenv('REDIS_PORT','6379')),
        password=os.getenv('REDIS_PASSWORD') or None,db=int(os.getenv('REDIS_DB','0')),decode_responses=True)
    providers=[]
    for lane,score in await r.zrevrange(f'{prefix}:suspects',0,limit-1,withscores=True):
        if float(score)<min_score: continue
        state=await r.hgetall(f'{prefix}:state:{lane}')
        p=state.get('provider') if state else None
        if p and p != 'unknown' and p not in providers: providers.append(p)
    await r.aclose()
    return providers

async def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--providers-root',type=Path,required=True,help='path to the providers/ directory containing refresh_all.py')
    ap.add_argument('--min-score',type=float,default=0.80)
    ap.add_argument('--limit',type=int,default=200)
    ap.add_argument('--execute',action='store_true',help='actually run the targeted updater; default is dry-run')
    ap.add_argument('--probe',action='store_true',help='pass --probe to refresh_all.py')
    ap.add_argument('--scrape',choices=['auto','always','never'],default='auto')
    a=ap.parse_args()
    providers=await suspect_providers(a.min_score,a.limit)
    if not providers:
        print('No providers meet the refresh threshold.')
        return
    refresh=a.providers_root/'refresh_all.py'
    if not refresh.exists(): raise SystemExit(f'missing {refresh}')
    cmd=[sys.executable,str(refresh),*providers,'--scrape',a.scrape]
    if a.probe: cmd.append('--probe')
    print('Targeted provider refresh:', ' '.join(cmd))
    if not a.execute:
        print('Dry-run only. Add --execute to run it. Regenerate/validate LiteLLM only after the updater confirms changes.')
        return
    subprocess.run(cmd,check=True,cwd=a.providers_root)
    print('Refresh complete. Next: regenerate with generate_from_inventories.py before reload.')

if __name__=='__main__': asyncio.run(main())
