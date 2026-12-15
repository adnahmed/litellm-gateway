#!/usr/bin/env python3
"""Refresh provider inventories and generate the gateway in one command.

Default mode publishes files only. --runtime-dir requests online application.
Existing individual scripts remain the source of truth for each stage.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator, Sequence

ROOT = Path(__file__).resolve().parent
PROVIDERS = ROOT / "providers"
OUTPUTS = ("litellm.yaml", "provider_quotas.generated.json", "selection-report.json", ".env.example")


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples (from the repository root):\n"
                "  python refresh_gateway.py\n"
                "  python refresh_gateway.py groq openrouter --scrape never\n"
                "  python refresh_gateway.py --check-only\n"
                "  python refresh_gateway.py --generate-only\n"
                "  python refresh_gateway.py --plan\n\n"
                "Inventories are refreshed in place. Generated files are staged\n"
                "before replacement. --runtime-dir requests container application."),
        allow_abbrev=False,
    )
    p.add_argument("providers", nargs="*", help="provider-name substrings, forwarded to refresh_all")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check providers without changing inventories or generated files")
    mode.add_argument("--generate-only", action="store_true", help="explicitly generate from current inventories, without refreshing")
    p.add_argument("--plan", action="store_true", help="print the stages; no commands, writes or network calls")
    p.add_argument("--env", type=Path, help="refresh credentials file; shell exports still win")
    p.add_argument("--offline", action="store_true", help="pass the existing offline mode through to refresh_all")
    p.add_argument("--probe", action="store_true", help="explicitly allow refresh_all's tiny provider probe requests")
    p.add_argument("--scrape", choices=("auto", "always", "never"), default="auto")
    p.add_argument("--headed", action="store_true", help="allow a visible provider sign-in browser")
    p.add_argument("-j", "--jobs", type=positive_int, help="parallelism within provider refresh, not between stages")
    p.add_argument("--timeout", type=positive_int, default=300, help="per-provider refresh timeout in seconds")
    p.add_argument("--status-file", type=Path, help="refresh_all's non-secret operations summary file")
    p.add_argument("--siliconflow-region", choices=("cn", "global"))
    p.add_argument("--allow-siliconflow-region-change", action="store_true")
    p.add_argument("--out-dir", type=Path, default=ROOT, help="generated output directory (default: gateway repository root)")
    p.add_argument("--base-config", type=Path, help="preserve credential slots from this config; defaults to the output's config or root litellm.yaml")
    p.add_argument("--runtime-dir", type=Path, help="request online application through the gateway's shared runtime directory")
    return p


def refresh_command(a: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "-u", str(PROVIDERS / "refresh_all.py"), *a.providers,
           "--scrape", a.scrape, "--timeout", str(a.timeout)]
    for name in ("check_only", "offline", "probe", "headed", "allow_siliconflow_region_change"):
        if getattr(a, name):
            cmd.append("--" + name.replace("_", "-"))
    for name in ("env", "status_file", "jobs", "siliconflow_region"):
        value = getattr(a, name)
        if value is not None:
            cmd.extend(["--" + name.replace("_", "-"), str(value.expanduser().resolve() if isinstance(value, Path) else value)])
    return cmd


def build_commands(stage: Path, base: Path | None) -> list[tuple[str, list[str], Path]]:
    generate = [sys.executable, "-u", str(ROOT / "generate_from_inventories.py"),
                "--providers-root", str(PROVIDERS), "--out-dir", str(stage)]
    if base:
        generate.extend(["--base-config", str(base)])
    return [("Generate candidate files", generate, ROOT)]


def show_command(title: str, cmd: Sequence[str]) -> None:
    rendered = subprocess.list2cmdline(list(cmd)) if os.name == "nt" else shlex.join(cmd)
    print(f"\n{title}\n  {rendered}", flush=True)


def run_stage(title: str, cmd: Sequence[str], cwd: Path) -> int:
    show_command(title, cmd)
    return subprocess.run(cmd, cwd=cwd, env={**os.environ, "PYTHONUTF8": "1"}, check=False).returncode


@contextmanager
def workflow_lock() -> Iterator[None]:
    """OS lock is released on process exit; no stale PID-based unlocking."""
    path = Path(os.getenv("GATEWAY_WORKFLOW_LOCK", str(ROOT / ".refresh-gateway.lock")))
    with path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another gateway refresh command is active. No second workflow was started.") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def publish(stage: Path, out: Path) -> Path | None:
    """Per-file replacement with a saved recovery set and rollback on caught errors.

    This is NOT a multi-file atomic transaction. A power loss or force-kill can
    interrupt publication; the manifest retains enough information to recover.
    """
    changed = []
    for name in OUTPUTS:
        src, dst = stage / name, out / name
        if not src.is_file() or src.is_symlink():
            raise RuntimeError(f"Generator did not produce an ordinary file: {name}")
        if dst.is_symlink() or (dst.exists() and not dst.is_file()):
            raise RuntimeError(f"Refusing to replace a non-ordinary output: {dst}")
        if not dst.exists() or src.read_bytes() != dst.read_bytes():
            changed.append(name)
    if not changed:
        print("\nGenerated files already match. Nothing replaced.", flush=True)
        return None

    history = out / ".gateway-history"
    if history.is_symlink():
        raise RuntimeError("Refusing a symlinked gateway history directory")
    history.mkdir(mode=0o700, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    recovery = Path(tempfile.mkdtemp(prefix=stamp, dir=history))
    manifest = {"state": "prepared", "out_dir": str(out), "files": {}}
    for name in changed:
        existed = (out / name).exists()
        manifest["files"][name] = {"existed": existed}
        if existed:
            shutil.copy2(out / name, recovery / name)
    manifest_path = recovery / "manifest.json"

    def save_manifest(state: str) -> None:
        manifest["state"] = state
        tmp = recovery / "manifest.tmp"
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, manifest_path)

    save_manifest("prepared")
    replaced = []
    try:
        for name in changed:
            # stage lives in out, so each os.replace stays on the same filesystem.
            os.replace(stage / name, out / name)
            replaced.append(name)
        save_manifest("published")
    except (OSError, KeyboardInterrupt):
        rollback_errors = []
        for name in reversed(replaced):
            try:
                if manifest["files"][name]["existed"]:
                    rollback = stage / (name + ".rollback")
                    shutil.copy2(recovery / name, rollback)
                    os.replace(rollback, out / name)
                else:
                    (out / name).unlink(missing_ok=True)
            except OSError as exc:
                rollback_errors.append(f"{name}: {exc}")
        save_manifest("rollback_failed" if rollback_errors else "rolled_back")
        if rollback_errors:
            raise RuntimeError(f"Publication interrupted; manual recovery required from {recovery}: " + "; ".join(rollback_errors))
        raise
    print(f"\nUpdated {len(changed)} generated files. Previous files: {recovery}", flush=True)
    return recovery


def main(argv: Sequence[str] | None = None) -> int:
    p = parser()
    a = p.parse_args(argv)
    if a.check_only and a.runtime_dir:
        p.error("--runtime-dir cannot be combined with --check-only")
    if a.generate_only and (a.providers or a.offline or a.probe or a.headed or a.env or a.jobs or a.status_file
                            or a.siliconflow_region or a.allow_siliconflow_region_change or a.scrape != "auto" or a.timeout != 300):
        p.error("--generate-only cannot be combined with provider-refresh options")
    out = a.out_dir.expanduser().resolve()
    base = a.base_config.expanduser().resolve() if a.base_config else (
        out / "litellm.yaml" if (out / "litellm.yaml").is_file() else ROOT / "litellm.yaml")
    if not base.is_file():
        if a.base_config:
            p.error(f"base config does not exist: {base}")
        base = None
    if a.plan:
        if not a.generate_only:
            show_command("1. Check inventories only" if a.check_only else "1. Refresh inventories", refresh_command(a))
        if not a.check_only:
            for title, cmd, _ in build_commands(out / "<temporary-stage>", base):
                show_command(title, cmd)
            print(f"\nThen back up and replace generated files under {out}.")
            print("Request an online runtime revision." if a.runtime_dir else "No service restart or deployment.")
        return 0
    try:
        with workflow_lock():
            if not a.generate_only and not a.check_only and not a.offline and a.runtime_dir:
                # Public benchmark metadata only; never run during offline/generate-only.
                run_stage("Refresh public Arena model intelligence",
                          [sys.executable, str(ROOT / "scripts" / "sync_arena_scores.py")], ROOT)
            if not a.generate_only:
                code = run_stage("1. Refresh provider inventories" if not a.check_only else "Check provider inventories only", refresh_command(a), PROVIDERS)
                if code:
                    print("\nStopped at provider refresh. Generated config was not changed.\nSome inventory JSONs may have refreshed; resolve the reported failure or safety block before retrying.", file=sys.stderr)
                    return code if code > 0 else 1
                if a.check_only:
                    print("\nCheck complete. No generation, publication or service restart.")
                    return 0
            out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".gateway-stage-", dir=out) as tmp:
                stage = Path(tmp)
                for title, cmd, cwd in build_commands(stage, base):
                    code = run_stage(title, cmd, cwd)
                    if code:
                        print(f"\nStopped: {title} failed. Generated config was not replaced. Inventories may have been refreshed.", file=sys.stderr)
                        return code if code > 0 else 1
                publish(stage, out)
            if a.runtime_dir:
                sys.path.insert(0, str(ROOT))
                from gateway_runtime import stage_revision
                stage_revision(out, a.runtime_dir.expanduser().resolve())
                print("\nGateway application requested. Check applied.json and application-failure.json in the runtime directory for the verified outcome.")
            else:
                print("\nGateway files are ready. Running services are unchanged.\nReview the changes, then reload/redeploy using your existing deployment procedure.")
            return 0
    except KeyboardInterrupt:
        print("\nCancelled. Check .gateway-history for interrupted publication and the runtime directory for any requested application.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"\nGateway refresh stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
