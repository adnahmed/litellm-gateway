"""Refresh public model-intelligence scores, following OmniRoute's documented HF source.

Arena AI dataset: https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset
License: CC BY 4.0. Upstream inspiration:
https://github.com/cheaper-inference/OmniRoute/blob/main/src/lib/arenaEloHfSource.ts

Only public benchmark metadata is fetched. Last good snapshot survives failure.
"""
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
import urllib.request

SOURCE = "lmarena-ai/leaderboard-dataset"
URL = "https://datasets-server.huggingface.co/filter"


def key(display):
    name = str(display).strip().lower()
    match = re.search(r"\s*\((high|low|medium|xhigh|max|thinking)\)\s*$", name)
    if match:
        name = name[:match.start()] + "-" + match.group(1)
    elif re.search(r"\([^)]*\)\s*$", name):
        # Do not transfer a harness-specific rating to the bare model.
        return None
    return re.sub(r"\s+", "-", name.rsplit("/", 1)[-1]).removesuffix(":free")


def fetch(category):
    result = {}
    ambiguous = set()
    dates = set()
    offset = 0
    for _ in range(20):
        query = urllib.parse.urlencode({
            "dataset": SOURCE, "config": "text", "split": "latest",
            "where": "\"category\"='" + category + "'",
            "offset": offset, "length": 100,
        })
        with urllib.request.urlopen(URL + "?" + query, timeout=20) as response:
            page = json.loads(response.read(5_000_001))
        rows = page["rows"]
        for entry in rows:
            row = entry["row"]
            mid = key(row.get("model_name", ""))
            rating = row.get("rating")
            votes = row.get("vote_count") or 0
            if not mid or not isinstance(rating, (int, float)) or not math.isfinite(rating):
                continue
            if not isinstance(votes, (int, float)) or votes < 1000:
                continue
            value = {"rating": rating, "votes": votes,
                     "organization": row.get("organization"),
                     "publish_date": row.get("leaderboard_publish_date")}
            if value["publish_date"]:
                dates.add(value["publish_date"])
            if mid in ambiguous:
                continue
            if mid in result and result[mid] != value:
                result.pop(mid, None)
                ambiguous.add(mid)
                continue
            result[mid] = value
        offset += len(rows)
        if offset >= page["num_rows_total"]:
            break
        if not rows:
            raise ValueError("Incomplete leaderboard")
    else:
        raise ValueError("Leaderboard exceeds bounded pagination")
    if not result:
        raise ValueError("No sufficiently supported ratings")
    print(category, len(result), "models; dataset dates:", sorted(dates), flush=True)
    return result


def main():
    root = Path(os.getenv("PROVIDER_ERROR_DIRECTORY", "/provider-errors"))
    root.mkdir(parents=True, exist_ok=True)
    path = root / "arena-model-quality.json"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("source") == SOURCE and 0 <= time.time() - old["retrieved_at"] < 86400:
            print("Arena score snapshot is fresh", flush=True)
            return
    except (OSError, ValueError, TypeError, KeyError):
        pass
    try:
        categories = {c: fetch(c) for c in ("overall", "coding")}
        snapshot = {"source": SOURCE, "license": "CC BY 4.0",
                    "retrieved_at": time.time(), "categories": categories}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root,
                                         delete=False, prefix=".arena-") as f:
            json.dump(snapshot, f, separators=(",", ":"))
            temporary = f.name
        os.replace(temporary, path)
        print("Arena intelligence snapshot updated", flush=True)
    except Exception as exc:
        # Public-data failure must never block provider refresh or live routing.
        print("Arena sync unavailable; retaining last good scores:", type(exc).__name__, flush=True)


if __name__ == "__main__":
    main()
