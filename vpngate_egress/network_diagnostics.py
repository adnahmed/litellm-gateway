"""Redacted network evidence. Never return exception messages, URLs or credentials."""
from __future__ import annotations
import errno
import os
from pathlib import Path
import socket
import ssl
from typing import Any

LOCAL_RESOURCE_ERRNOS = {errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM, errno.EADDRNOTAVAIL}


def exception_chain(exc: BaseException) -> list[BaseException]:
    result, stack, seen = [], [exc], set()
    while stack and len(result) < 16:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current)); result.append(current)
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        elif current.__context__ is not None:
            stack.append(current.__context__)
    return result


def exception_details(exc: BaseException) -> dict[str, Any]:
    rows = []
    for current in exception_chain(exc):
        row = {"type": type(current).__name__}
        n = getattr(current, 'errno', None)
        if isinstance(n, int):
            row["errno"] = n
            row["errno_name"] = (errno.errorcode.get(n, '') if not isinstance(current, socket.gaierror)
                                 else next((k for k in dir(socket) if k.startswith('EAI_') and getattr(socket,k) == n), ''))
        if isinstance(current, ssl.SSLCertVerificationError):
            row['verify_code'] = current.verify_code
        rows.append(row)
    return {"error_chain": rows, "local_resource_error": any(getattr(e, 'errno', None) in LOCAL_RESOURCE_ERRNOS for e in exception_chain(exc))}


def process_resources() -> dict[str, Any]:
    result: dict[str, Any] = {"pid": os.getpid(), "scope": "this process; socket totals are container network namespace"}
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        result.update(nofile_soft=soft, nofile_hard=hard)
    except (ImportError, OSError, ValueError):
        pass
    try:
        result['open_fds'] = len(list(Path('/proc/self/fd').iterdir()))
    except OSError:
        pass
    try:
        from collections import Counter
        counts = Counter()
        for filename in ('/proc/net/tcp', '/proc/net/tcp6'):
            for line in Path(filename).read_text().splitlines()[1:]:
                fields = line.split()
                if len(fields) > 3:
                    counts[fields[3]] += 1
        result['tcp_states'] = dict(counts)
    except OSError:
        pass
    cgroup = {}
    for name in ('memory.current', 'memory.max', 'memory.events', 'pids.current', 'pids.max'):
        try:
            cgroup[name] = (Path('/sys/fs/cgroup') / name).read_text().strip()
        except OSError:
            pass
    if cgroup:
        result['cgroup'] = cgroup
    # Values may contain authentication. Expose names/presence ONLY.
    result['proxy_environment_present'] = sorted(k for k in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','NO_PROXY','http_proxy','https_proxy','all_proxy','no_proxy') if os.getenv(k))
    result['feed_route'] = 'explicit_source_proxy' if os.getenv('EGRESS_SOURCE_PROXY_URL') else 'direct'
    result['feed_trust_env'] = False
    return result
