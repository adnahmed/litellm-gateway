"""Daily provider refresh; publication requests are applied by the live router."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from gateway_runtime import read_json, write_json

STOP = threading.Event()
ROOT = Path(os.getenv("GATEWAY_RUNTIME_DIR", "/gateway"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='refresh now, save the next daily run, and exit')
    args = parser.parse_args()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    interval = int(os.getenv("GATEWAY_REFRESH_SECONDS", "86400"))
    retry = int(os.getenv("GATEWAY_REFRESH_RETRY_SECONDS", "3600"))
    if interval < 60 or retry < 60:
        raise ValueError("Refresh and retry intervals must be at least 60 seconds")
    ROOT.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "refresh-schedule.json"
    state = {} if args.once else read_json(state_path, {})
    child = None
    try:
        while not STOP.is_set():
            if not args.once:
                state = read_json(state_path, state)
            wait = max(0, state.get("next_run_at", 0) - time.time())
            if STOP.wait(min(wait, 30)):
                break
            if wait > 0:
                continue
            command = [sys.executable, "-u", "/workspace/docs/refresh_gateway.py",
                       "--scrape", "never", "--out-dir", "/workspace/docs/guides",
                       "--base-config", str(ROOT / "current" / "litellm.yaml"),
                       "--runtime-dir", str(ROOT),
                       "--status-file", "/operations/provider_refresh_status.json"]
            print("Starting scheduled provider/gateway refresh", flush=True)
            child = subprocess.Popen(command, start_new_session=True,
                                     env={**os.environ, "GATEWAY_WORKFLOW_LOCK": str(ROOT / "refresh.lock")})
            while child.poll() is None and not STOP.wait(1):
                pass
            if STOP.is_set():
                break
            code = child.returncode
            state = {"last_finished_at": time.time(), "last_exit_code": code,
                     "next_run_at": time.time() + (interval if code == 0 else retry)}
            write_json(state_path, state)
            print(f"Scheduled refresh exited {code}; next run at {state['next_run_at']}", flush=True)
            if args.once:
                return code
        return 0
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
