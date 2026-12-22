"""Two-rater blinded labelling sheet generator and agreement/accuracy scorer.

Usage
-----
1. Generate blinded labelling sheets from `scan_rows.json`:
   python scripts/prevalence_labelling.py prepare --scan-json scan_rows.json --out-dir outputs/labelling

2. Score completed sheets (`rater1.csv`, `rater2.csv`) against `scan_rows.json`:
   python scripts/prevalence_labelling.py score --key-csv outputs/labelling/scanner_key_private.csv --rater1 outputs/labelling/rater1_sheet.csv --rater2 outputs/labelling/rater2_sheet.csv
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

VALID_LABELS = ("clean", "test_leak", "cv_leak", "unclear", "no_eval")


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
    # Population of interest = files that actually call a resampler. Rows without the
    # `uses_resampling` field (older scan_rows.json) are kept for backward compatibility.
    pool = [r for r in scan_rows if r.get("uses_resampling", True)]
    flagged = [r for r in pool if "RESAMPLE_BEFORE_SPLIT" in r.get("kinds", [])]
    unflagged = [r for r in pool if "RESAMPLE_BEFORE_SPLIT" not in r.get("kinds", [])]
    pool_size = {"flagged": len(flagged), "unflagged": len(unflagged)}

    def _pick(pool: List[dict], k: int) -> List[dict]:
        if len(pool) <= k:
            return list(pool)
        idx = rng.choice(len(pool), size=k, replace=False)
        return [pool[int(i)] for i in idx]

    picked_f, picked_u = _pick(flagged, n_flagged), _pick(unflagged, n_unflagged)
    n_drawn = {"flagged": len(picked_f), "unflagged": len(picked_u)}
    selected = picked_f + picked_u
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
            "stratum": "flagged" if "RESAMPLE_BEFORE_SPLIT" in item.get("kinds", []) else "unflagged",
        })
    for kr in key_rows:  # needed to weight estimates back up to the population
        kr["stratum_pool_size"] = pool_size[kr["stratum"]]
        kr["stratum_sample_size"] = n_drawn[kr["stratum"]]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r1_path = out_dir / "rater1_sheet.csv"
    r2_path = out_dir / "rater2_sheet.csv"
    key_path = out_dir / "scanner_key_private.csv"

    pd.DataFrame(blind_rows).to_csv(r1_path, index=False)
    pd.DataFrame(blind_rows).to_csv(r2_path, index=False)
    pd.DataFrame(key_rows).to_csv(key_path, index=False)
    return r1_path, r2_path, key_path


def weighted_estimates(agreed: pd.DataFrame, n_draws: int = 20000, seed: int = 0) -> Dict[str, object]:
    """Population precision / recall / prevalence from the two-strata sample.

    Flagged and unflagged files are sampled at different rates, so raw TP/FN counts
    over-weight the sparsely sampled unflagged stratum's misses (biasing recall upward).
    Each stratum's leak rate is scaled by its pool size:
        recall = N_f*p_f / (N_f*p_f + N_u*p_u),  prevalence = (N_f*p_f + N_u*p_u) / (N_f + N_u).
    CIs: independent Jeffreys-Beta posteriors for p_f and p_u.
    """
    if not {"stratum", "stratum_pool_size"}.issubset(agreed.columns):
        return {}
    f = agreed[agreed["stratum"] == "flagged"]
    u = agreed[agreed["stratum"] == "unflagged"]
    if f.empty or u.empty:
        return {}
    leak = agreed["r1"].isin(["test_leak", "cv_leak"])
    no_eval = agreed["r1"] == "no_eval"
    n_f, n_u = int(f["stratum_pool_size"].iloc[0]), int(u["stratum_pool_size"].iloc[0])
    k_f, m_f = int(leak[f.index].sum()), len(f)
    k_u, m_u = int(leak[u.index].sum()), len(u)
    rng = np.random.default_rng(seed)
    pf = rng.beta(k_f + 0.5, m_f - k_f + 0.5, n_draws)
    pu = rng.beta(k_u + 0.5, m_u - k_u + 0.5, n_draws)
    tp_hat, fn_hat = n_f * k_f / m_f, n_u * k_u / m_u
    e_f, e_u = int(no_eval[f.index].sum()), int(no_eval[u.index].sum())
    qf = rng.beta(e_f + 0.5, m_f - e_f + 0.5, n_draws)
    qu = rng.beta(e_u + 0.5, m_u - e_u + 0.5, n_draws)
    ne_share = (n_f * e_f / m_f + n_u * e_u / m_u) / (n_f + n_u)

    def ci(x: np.ndarray) -> List[float]:
        return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]

    return {
        "pool_flagged": n_f,
        "pool_unflagged": n_u,
        "weighted_precision": round(k_f / m_f, 4),
        "weighted_precision_ci_95": ci(pf),
        "weighted_recall": round(tp_hat / (tp_hat + fn_hat), 4) if tp_hat + fn_hat > 0 else float("nan"),
        "weighted_recall_ci_95": ci((n_f * pf) / (n_f * pf + n_u * pu)),
        "prevalence_of_leakage": round((tp_hat + fn_hat) / (n_f + n_u), 4),
        "prevalence_ci_95": ci((n_f * pf + n_u * pu) / (n_f + n_u)),
        # Files that never evaluate on held-out data cannot leak; report prevalence among those that do.
        "no_eval_share": round(ne_share, 4),
        "no_eval_share_ci_95": ci((n_f * qf + n_u * qu) / (n_f + n_u)),
        "prevalence_among_evaluated": round(
            ((tp_hat + fn_hat) / (n_f + n_u)) / (1.0 - ne_share), 4) if ne_share < 1 else float("nan"),
        "prevalence_among_evaluated_ci_95": ci(
            ((n_f * pf + n_u * pu) / (n_f + n_u)) / (1.0 - (n_f * qf + n_u * qu) / (n_f + n_u))),
    }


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
    names = {str(x).strip().lower() for df_ in (rater1_df, rater2_df) if "rater" in df_.columns
             for x in df_["rater"].dropna().unique()}
    if "rater" in rater1_df.columns and "rater" in rater2_df.columns and len(names) < 2:
        raise ValueError("Both sheets were labelled by the same rater; inter-rater agreement needs two people.")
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
        **weighted_estimates(agreed),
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
        # Unweighted: only valid if both strata were sampled at the same rate. Prefer weighted_*.
        "recall_unweighted": round(rec, 4),
        "recall_unweighted_ci_95": [round(x, 4) for x in wilson_ci(tp, tp + fn)],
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
