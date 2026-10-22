"""Stage and validate immutable configuration revisions for online application."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from uuid import uuid4

import yaml

RUNTIME_FILES = ("litellm.yaml", "provider_quotas.generated.json")


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def documents(source: Path) -> tuple[dict, dict]:
    config = yaml.load(
        (source / RUNTIME_FILES[0]).read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    )
    quotas = read_json(source / RUNTIME_FILES[1])
    if not isinstance(config, dict) or not isinstance(quotas, dict):
        raise ValueError("Gateway config and quotas must be objects")
    models = config.get("model_list")
    if not isinstance(models, list) or not models:
        raise ValueError("Refusing an empty gateway model list")
    ids = []
    for model in models:
        if (
            not isinstance(model, dict)
            or not model.get("model_name")
            or not model.get("litellm_params", {}).get("model")
        ):
            raise ValueError("Malformed gateway deployment")
        identifier = model.get("model_info", {}).get("id")
        if identifier:
            ids.append(str(identifier))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate gateway deployment IDs")
    for section in ("pools", "model_pools", "lane_profiles"):
        if not isinstance(quotas.get(section), dict):
            raise ValueError(f"Missing or malformed quota section: {section}")
    for model in models:
        lane = model.get("model_info", {}).get("quota_lane")
        if lane and lane not in quotas["lane_profiles"]:
            raise ValueError("Gateway model and quota revisions disagree on lane metadata")
    if (
        config.get("general_settings", {}).get("store_model_in_db")
        or os.getenv("STORE_MODEL_IN_DB", "").lower() == "true"
    ):
        raise ValueError("Generated gateway revisions require file-owned models; disable STORE_MODEL_IN_DB")
    return config, quotas


def _document_revision(config: dict, quotas: dict) -> str:
    # Inventory observation clocks are evidence, not routing changes.
    def runtime_values(value):
        if isinstance(value, dict):
            return {
                key: runtime_values(item)
                for key, item in value.items()
                if key not in {"source_verified_on", "source_last_refresh_utc"}
            }
        if isinstance(value, list):
            return [runtime_values(item) for item in value]
        return value

    # Formatting, YAML comments and report-only changes do not affect runtime.
    payload = json.dumps(runtime_values([config, quotas]), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def revision_id(source: Path) -> str:
    return _document_revision(*documents(source))


def revision_path(root: Path, revision: str) -> Path:
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError("Invalid gateway revision")
    path = root / "revisions" / revision
    matches = revision_id(path) == revision
    if not matches:
        config, quotas = documents(path)
        legacy = json.dumps([config, quotas], sort_keys=True, separators=(",", ":"), default=str)
        matches = hashlib.sha256(legacy.encode("utf-8")).hexdigest() == revision
    if path.is_symlink() or not matches:
        raise ValueError("Gateway revision is missing or has been modified")
    return path


def stage_revision(source: Path, root: Path) -> str:
    revision = revision_id(source)
    directory = root / "revisions"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / revision
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=directory) as name:
            stage = Path(name) / "revision"
            stage.mkdir()
            for filename in RUNTIME_FILES:
                shutil.copy2(source / filename, stage / filename)
            if revision_id(stage) != revision:
                raise ValueError("Gateway files changed during revision staging")
            os.rename(stage, target)
    revision_path(root, revision)
    write_json(root / "requested.json", {"revision": revision, "requested_at": time.time()})
    print(f"Gateway revision requested: {revision}", flush=True)
    return revision


def activate(root: Path, revision: str) -> None:
    revision_path(root, revision)
    link = root / (".current-" + uuid4().hex)
    try:
        link.symlink_to(Path("revisions") / revision, target_is_directory=True)
        os.replace(link, root / "current")
    finally:
        link.unlink(missing_ok=True)


def bootstrap(source: Path, root: Path, *, deployment: bool = False) -> str:
    root.mkdir(parents=True, exist_ok=True)
    applied = read_json(root / "applied.json")
    requested = read_json(root / "requested.json")
    revision = applied["revision"] if applied else requested["revision"] if requested else stage_revision(source, root)
    path = revision_path(root, revision)
    if deployment:
        config, quotas = documents(path)
        source_config, source_quotas = documents(source)
        changed = [
            section
            for section in ("general_settings", "litellm_settings")
            if config.get(section) != source_config.get(section)
        ]
        if quotas.get("redis_prefix") != source_quotas.get("redis_prefix"):
            changed.append("quota storage namespace")
        source_revision = _document_revision(source_config, source_quotas)
        deployed_source = read_json(root / "deployment-source.json", {})
        if not isinstance(deployed_source, dict):
            raise ValueError("Gateway deployment source marker must be an object")
        if deployed_source.get("source_revision") != source_revision:
            changed.append("deployment source catalog")
        os.environ["GATEWAY_DEPLOYMENT_SOURCE_REVISION"] = source_revision
        if changed:
            previous = revision
            revision = stage_revision(source, root)
            print(f"Gateway startup replacing revision {previous} with {revision}: " + ", ".join(changed), flush=True)
    if deployment:
        # Remove only the optional context fields introduced by the previous
        # :latest migration. Saved snapshots can outlive the image/config edit.
        # Keep every other setting and stage a new immutable revision; never
        # rewrite an old snapshot or change inventory, quota or proxy identities.
        path = revision_path(root, revision)
        config, quotas = documents(path)
        retired_fields = (
            "enable_context_window_escalation",
            "context_window_escalation_buffer",
            "context_compaction",
        )
        removed = 0
        for row in config["model_list"]:
            params = row.get("litellm_params", {})
            if params.get("model") != "auto_router/complexity_router":
                continue
            policy = params.get("complexity_router_config")
            if not isinstance(policy, dict):
                continue
            for key in retired_fields:
                if key in policy:
                    del policy[key]
                    removed += 1
        # Persisted live catalogs outlive code deployments. Derive the same
        # native fallback map as fresh generation from THIS revision's models,
        # not the potentially older checked-in catalog. No provider refresh.
        from gateway_cloudflare_auth import migrate_cloudflare_base_aliases
        from gateway_native_quotas import configure_native_quota_routing
        from gateway_safety_config import configure_optional_compression, configure_request_safety
        from generate_from_inventories import configure_context_window_fallbacks

        native_changed = configure_native_quota_routing(config)
        safety_changed = configure_request_safety(config, quotas)
        compression_changed = configure_optional_compression(config)
        # Workers AI numbered credentials may belong to different accounts.
        cloudflare_changed = migrate_cloudflare_base_aliases(config)
        recovery_changed = configure_context_window_fallbacks(config)
        from gateway_vision_contract import configure_agent_vision_contract

        vision_changed = configure_agent_vision_contract(config, quotas)
        if (
            removed
            or recovery_changed
            or cloudflare_changed
            or vision_changed
            or safety_changed
            or compression_changed
            or native_changed
        ):
            with tempfile.TemporaryDirectory(prefix=".context-cleanup-", dir=root) as name:
                stage = Path(name)
                (stage / RUNTIME_FILES[0]).write_text(
                    yaml.dump(config, Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper), sort_keys=False, width=140),
                    encoding="utf-8",
                )
                write_json(stage / RUNTIME_FILES[1], quotas)
                revision = stage_revision(stage, root)
            print(
                f"Gateway startup configured native routing (legacy quota guard retired), bounded request safety and context-window fallbacks "
                f"(removed {removed} retired context-policy settings); "
                "existing model deployments and quota state retained",
                flush=True,
            )
    if deployment or not (root / "current").exists():
        activate(root, revision)
    return revision


def health(root: Path) -> int:
    if not read_json(root / "serving.json", {}).get("ready"):
        return 1
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:4000/health/readiness", timeout=4) as response:
            return 0 if response.status == 200 else 1
    except OSError:
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bootstrap", "health"))
    parser.add_argument("--root", type=Path, default=Path("/gateway"))
    parser.add_argument("--source", type=Path, default=Path("/source"))
    args = parser.parse_args()
    if args.action == "bootstrap":
        bootstrap(args.source, args.root)
        return 0
    if args.action == "health":
        return health(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
