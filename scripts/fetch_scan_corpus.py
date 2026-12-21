"""Fetch a seeded random sample of public GitHub ML repos into `corpus/` for `leakscan`.

Usage
-----
python scripts/fetch_scan_corpus.py --n-repos 150 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

QUERIES = [
    "SMOTE credit card fraud language:Python",
    "SMOTE customer churn language:Python",
    "SMOTE loan default language:Python",
    "SMOTE imbalanced classification language:Python",
    "fit_resample train_test_split language:Python",
    "RandomOverSampler fraud language:Python",
    "SMOTEENN imbalanced language:Python",
    "SMOTE disease prediction language:Python",
]


def _search_github(query: str, per_page: int = 50) -> list[dict]:
    url = (
        "https://api.github.com/search/repositories?"
        + urllib.parse.urlencode({"q": query, "per_page": per_page, "sort": "updated"})
    )
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "leakscan"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("items", [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone a seeded sample of public GitHub repos into corpus/.")
    parser.add_argument("--n-repos", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="corpus")
    args = parser.parse_args()

    seen: dict[str, dict] = {}
    for q in QUERIES:
        try:
            for item in _search_github(q):
                if not item.get("fork") and item.get("size", 0) < 150_000:
                    seen[item["full_name"]] = item
        except Exception as exc:
            print(f"[warn] query failed ({q}): {exc}")
        time.sleep(2.0)

    repos = list(seen.values())
    rng = random.Random(args.seed)
    rng.shuffle(repos)
    sample = repos[: args.n_repos]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(repos)} unique candidate repos; cloning {len(sample)} into {out_dir}/...")

    cloned = 0
    for item in sample:
        name = item["full_name"].replace("/", "__")
        dest = out_dir / name
        if dest.exists():
            cloned += 1
            continue
        res = subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", item["clone_url"], str(dest)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            cloned += 1
    print(f"Done. {cloned}/{len(sample)} repos ready in {out_dir}/.")


if __name__ == "__main__":
    main()
