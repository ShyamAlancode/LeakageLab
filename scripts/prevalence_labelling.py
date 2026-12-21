"""Two-rater blinded labelling sheet generator and agreement/accuracy scorer.

Usage
-----
1. Generate blinded labelling sheets from `scan_rows.json`:
   python scripts/prevalence_labelling.py prepare --scan-json scan_rows.json --out-dir outputs/labelling

2. Score completed sheets (`rater1.csv`, `rater2.csv`) against `scan_rows.json`:
   python scripts/prevalence_labelling.py score --scan-json scan_rows.json --rater1 outputs/labelling/rater1_sheet.csv --rater2 outputs/labelling/rater2_sheet.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

VALID_LABELS = ("clean", "test_leak", "cv_leak", "unclear")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for proportion k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _sample_id(repo: str, path: str) -> str:
    return hashlib.sha1(f"{repo}::{path}".encode("utf-8")).hexdigest()[:10]


def prepare_labelling_sheets(
    scan_rows: List[dict],
    out_dir: Path,
    n_flagged: int = 30,
    n_unflagged: int = 30,
    seed: int = 42,
) -> Tuple[Path, Path, Path]:
    """Create blinded rater sheets (without scanner verdicts) plus a private key CSV."""
    rng = np.random.default_rng(seed)
    flagged = [r for r in scan_rows if "RESAMPLE_BEFORE_SPLIT" in r.get("kinds", [])]
    unflagged = [r for r in scan_rows if "RESAMPLE_BEFORE_SPLIT" not in r.get("kinds", [])]

    def _pick(pool: List[dict], k: int) -> List[dict]:
        if len(pool) <= k:
            return list(pool)
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[int(i)] for i in idx]

    selected = _pick(flagged, n_flagged) + _pick(unflagged, n_unflagged)
    order = rng.permutation(len(selected))
    selected = [selected[int(i)] for i in order]

    blind_rows = []
    key_rows = []
    for item in selected:
        sid = _sample_id(item.get("repo", ""), item["path"])
        blind_rows.append({
            "sample_id": sid,
            "path": item["path"],
            "label": "",
            "notes": "",
        })
        key_rows.append({
            "sample_id": sid,
            "repo": item.get("repo", ""),
            "path": item["path"],
            "scanner_flagged": "RESAMPLE_BEFORE_SPLIT" in item.get("kinds", []),
            "scanner_kinds": ";".join(item.get("kinds", [])),
        })

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r1_path = out_dir / "rater1_sheet.csv"
    r2_path = out_dir / "rater2_sheet.csv"
    key_path = out_dir / "scanner_key_private.csv"

    pd.DataFrame(blind_rows).to_csv(r1_path, index=False)
    pd.DataFrame(blind_rows).to_csv(r2_path, index=False)
    pd.DataFrame(key_rows).to_csv(key_path, index=False)
    return r1_path, r2_path, key_path


def score_labelling(
    rater1_df: pd.DataFrame,
    rater2_df: pd.DataFrame,
    key_df: pd.DataFrame,
) -> Dict[str, object]:
    """Compute inter-rater Cohen's kappa and scanner precision/recall with 95% Wilson CIs."""
    merged = (
        key_df.merge(rater1_df[["sample_id", "label"]], on="sample_id", suffixes=("", "_r1"))
        .rename(columns={"label": "r1"})
        .merge(rater2_df[["sample_id", "label"]], on="sample_id")
        .rename(columns={"label": "r2"})
    )
    merged["r1"] = merged["r1"].astype(str).str.strip().str.lower()
    merged["r2"] = merged["r2"].astype(str).str.strip().str.lower()

    valid_mask = merged["r1"].isin(VALID_LABELS) & merged["r2"].isin(VALID_LABELS)
    scored = merged[valid_mask].copy()
    if scored.empty:
        raise ValueError("No rows with valid labels in both rater sheets.")

    kappa_4class = float(cohen_kappa_score(scored["r1"], scored["r2"]))
    r1_bin = scored["r1"].isin(["test_leak", "cv_leak"]).astype(int)
    r2_bin = scored["r2"].isin(["test_leak", "cv_leak"]).astype(int)
    kappa_binary = float(cohen_kappa_score(r1_bin, r2_bin))

    # Adjudicated truth on agreed non-unclear rows
    agreed = scored[(scored["r1"] == scored["r2"]) & (scored["r1"] != "unclear")].copy()
    y_true = agreed["r1"].isin(["test_leak", "cv_leak"]).to_numpy(dtype=int)
    y_pred = agreed["scanner_flagged"].astype(bool).to_numpy(dtype=int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "n_rated": int(len(scored)),
        "n_agreed_clear": int(len(agreed)),
        "kappa_4class": round(kappa_4class, 4),
        "kappa_binary": round(kappa_binary, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "precision_ci_95": [round(x, 4) for x in wilson_ci(tp, tp + fp)],
        "recall": round(rec, 4),
        "recall_ci_95": [round(x, 4) for x in wilson_ci(tp, tp + fn)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-rater labelling sheet generator & scorer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Create blinded rater sheets from scan_rows.json.")
    p_prep.add_argument("--scan-json", type=str, required=True)
    p_prep.add_argument("--out-dir", type=str, default="outputs/labelling")
    p_prep.add_argument("--n-flagged", type=int, default=30)
    p_prep.add_argument("--n-unflagged", type=int, default=30)
    p_prep.add_argument("--seed", type=int, default=42)

    p_score = sub.add_parser("score", help="Score completed rater sheets.")
    p_score.add_argument("--key-csv", type=str, required=True)
    p_score.add_argument("--rater1", type=str, required=True)
    p_score.add_argument("--rater2", type=str, required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        scan_rows = json.loads(Path(args.scan_json).read_text(encoding="utf-8"))
        r1, r2, key = prepare_labelling_sheets(
            scan_rows, Path(args.out_dir), n_flagged=args.n_flagged, n_unflagged=args.n_unflagged, seed=args.seed
        )
        print(f"Wrote {r1}, {r2}, and {key}")
    elif args.cmd == "score":
        res = score_labelling(
            pd.read_csv(args.rater1), pd.read_csv(args.rater2), pd.read_csv(args.key_csv)
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
