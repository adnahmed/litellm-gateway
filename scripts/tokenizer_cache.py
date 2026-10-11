"""Prepare official tiktoken assets at image build, not on a live request.

Only the worker process installs the no-network audit hook. The serving process
is never monkey-patched. tiktoken's public loader verifies its official hashes.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_CACHE = "/opt/gateway-tokenizers"


def _worker(offline: bool) -> None:
    if offline:
        def no_network(event, args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
                raise RuntimeError("Tokenizer cache miss: network access is forbidden during verification")
        sys.addaudithook(no_network)
    import tiktoken

    names = sorted(tiktoken.list_encoding_names())
    if not {"cl100k_base", "o200k_base"}.issubset(names):
        raise RuntimeError("Installed tiktoken lacks the required cl100k_base/o200k_base encodings")
    for name in names:
        encoding = tiktoken.get_encoding(name)
        sample = "Gateway tokenizer readiness: tools, paths, and context."
        if encoding.decode(encoding.encode(sample, disallowed_special=())) != sample:
            raise RuntimeError("Tokenizer round-trip failed for " + name)
    print(json.dumps({"event": "gateway_tokenizers_ready", "offline": offline,
                      "cache": os.environ["TIKTOKEN_CACHE_DIR"], "encodings": names}), flush=True)


def _run_worker(offline: bool) -> None:
    env = dict(os.environ)
    env.setdefault("TIKTOKEN_CACHE_DIR", DEFAULT_CACHE)
    if not env["TIKTOKEN_CACHE_DIR"]:
        raise RuntimeError("TIKTOKEN_CACHE_DIR must not be empty (that disables tiktoken caching)")
    if not offline:
        Path(env["TIKTOKEN_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    # A cold blocked fetch has no application-level timeout in tiktoken. Bound
    # the build subprocess; subprocess.run terminates it on timeout.
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "_offline" if offline else "_warm"],
                   env=env, check=True, timeout=60 if offline else 180)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("warm", "verify", "exec", "_warm", "_offline"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", DEFAULT_CACHE)
    try:
        if args.mode in {"_warm", "_offline"}:
            _worker(args.mode == "_offline")
        elif args.mode == "warm":
            _run_worker(False)
            _run_worker(True)  # Fresh process; not just an in-memory encoding hit.
        elif args.mode == "verify":
            _run_worker(True)
        else:
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                parser.error("exec requires a command")
            _run_worker(True)
            os.execvp(command[0], command)
    except (Exception, KeyboardInterrupt) as exc:
        print("Tokenizer preparation failed: " + str(exc) +
              ". Rebuild the image with access to the official tokenizer asset hosts; "
              "do not hide the error by disabling capacity checks.", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
