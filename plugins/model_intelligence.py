"""Public Arena quality evidence, inspired by OmniRoute's model-intelligence sync.

Data source: lmarena-ai/leaderboard-dataset (CC BY 4.0).
https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset
No request contents, credentials, or provider traffic are sent to this source.
Scores are preference ratings, not verified tool-use benchmarks.
"""
import json
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path


def model_key(name):
    # Match exact model version, not a guessed family or an effort variant.
    return re.sub(r"\s+", "-", str(name).strip().lower().rsplit("/", 1)[-1]).removesuffix(":free")


def model_identities(config, family):
    lanes = config.get("lane_profiles") or {}
    members = (config.get("families") or {}).get(family, [family])
    return {model_key(lanes[m]["inventory_model_id"]) for m in members
            if m in lanes and lanes[m].get("inventory_model_id")}


@lru_cache(maxsize=2)
def _read_scores(path, stamp):
    del stamp
    try:
        with open(path, encoding="utf-8") as source:
            value = json.load(source)
        if value.get("source") != "lmarena-ai/leaderboard-dataset":
            return {}
        return value
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def quality_scores():
    path = Path(os.getenv("PROVIDER_ERROR_DIRECTORY", "/app/provider-errors")) / "arena-model-quality.json"
    try:
        value = _read_scores(str(path), path.stat().st_mtime_ns)
        age = time.time() - float(value.get("retrieved_at", 0))
        categories = value.get("categories")
        return categories if 0 <= age <= 7 * 86400 and isinstance(categories, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def ranked_families(config, eligible, ranks, profile, alias):
    original = sorted(eligible, key=ranks.__getitem__)
    category = "coding" if alias == "agent-code" or "cod" in profile.task.lower() else "overall"
    raw = quality_scores().get(category, {})
    if not isinstance(raw, dict):
        return original, 0
    scores = {}
    identities = set()
    for family in original:
        ids = model_identities(config, family)
        if len(ids) != 1 or ranks[family][0] >= 2:
            continue
        mid = next(iter(ids))
        row = raw.get(mid)
        if not isinstance(row, dict):
            continue
        rating, votes = row.get("rating"), row.get("votes")
        if (isinstance(rating, (int, float)) and math.isfinite(rating)
                and isinstance(votes, (int, float)) and votes >= 1000):
            scores[family] = rating
            identities.add(mid)
    # Compare published evidence only when at least two different models match.
    # Unknown models remain eligible; recent provider failure remains a gate
    # on the quality preference, and the original fallback policy is untouched.
    if len(identities) < 2:
        return original, len(identities)
    return sorted(original, key=lambda f: (
        ranks[f][0] >= 2, f not in scores, -scores.get(f, 0), ranks[f]
    )), len(identities)
