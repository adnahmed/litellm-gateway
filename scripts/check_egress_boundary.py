#!/usr/bin/env python3
"""Deployment-only direct-egress canary: TCP connects, no HTTP/model payloads.

Run inside the rebuilt LiteLLM container, AFTER remediation_preflight.py --running.
This does not send API keys or call a model. Any successful public TCP connection
is a hard failure. Refusals/unexpected errors are inconclusive, not a false pass.
"""
from __future__ import annotations
import errno
import os
import socket
import sys

PROBES=((socket.AF_INET,'1.1.1.1'),(socket.AF_INET,'8.8.8.8'),
        (socket.AF_INET6,'2606:4700:4700::1111'))
BLOCKED={errno.ENETUNREACH,errno.EHOSTUNREACH,errno.ENETDOWN,errno.EACCES,errno.EPERM,errno.ETIMEDOUT}

def check(connect=None):
    if os.getenv('EGRESS_ENABLED','').lower() not in {'1','true','yes','on'}:
        print('FAIL: EGRESS_ENABLED must be true');return 1
    failure=False
    for family,address in PROBES:
        try:
            with socket.socket(family,socket.SOCK_STREAM) as client:
                client.settimeout(2)
                if connect is None:client.connect((address,443))
                else:connect(client,(address,443))
            print(f'FAIL: direct public TCP connection succeeded ({family.name})')
            failure=True
        except OSError as exc:
            if family==socket.AF_INET6 and exc.errno==errno.EAFNOSUPPORT:
                print('PASS: IPv6 sockets are unavailable')
            elif isinstance(exc,TimeoutError) or exc.errno in BLOCKED:
                print(f'PASS: direct TCP probe blocked/timed out ({family.name})')
            else:
                print(f'INCONCLUSIVE: unexpected socket error ({family.name}, errno={exc.errno})')
                failure=True
    if not failure:
        print('PASS: no direct TCP probe connected. Combine with actual Docker network inspection; this is not a provider-readiness test.')
    return int(failure)

if __name__=='__main__':raise SystemExit(check())
