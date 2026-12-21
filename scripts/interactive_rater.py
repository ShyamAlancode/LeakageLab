"""Fast terminal reviewer for filling a blinded rater sheet without opening files manually.

Usage
-----
python scripts/interactive_rater.py --sheet outputs/labelling/rater2_sheet.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
files_dir = repo_root / "files"
if str(files_dir) not in sys.path:
    sys.path.insert(0, str(files_dir))

from leakscan import load_code  # noqa: E402

KEYS = (
    "fit_resample",
    "fit_sample",
    "train_test_split",
    "cross_val",
    "GridSearch",
    "RandomizedSearch",
    ".split(",
    "Pipeline",
    "make_pipeline",
    "SMOTE",
    "RandomOverSampler",
    "RandomUnderSampler",
)
CHOICES = {"1": "clean", "2": "test_leak", "3": "cv_leak", "4": "unclear"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive terminal labeller for rater sheets.")
    parser.add_argument("--sheet", type=str, default="outputs/labelling/rater2_sheet.csv")
    args = parser.parse_args()

    sheet_path = Path(args.sheet)
    df = pd.read_csv(sheet_path)
    df["label"] = df["label"].fillna("").astype(object)
    total = len(df)

    for idx, row in df.iterrows():
        cur = str(row.get("label", "")).strip()
        if cur in CHOICES.values():
            continue
        p = Path(row["path"])
        code = load_code(p) or ""
        hits = [
            f"  L{i}: {line.strip()[:110]}"
            for i, line in enumerate(code.splitlines(), 1)
            if any(k in line for k in KEYS)
        ]
        print("\n" + "=" * 72)
        print(f"[{idx + 1}/{total}] {row['sample_id']} | {p}")
        print("-" * 72)
        for h in hits[:15]:
            print(h)
        if not hits:
            print("  (no split/resample lines matched)")
        print("-" * 72)
        while True:
            ans = input("1=clean  2=test_leak  3=cv_leak  4=unclear  q=save&quit > ").strip().lower()
            if ans == "q":
                df.to_csv(sheet_path, index=False)
                print(f"Saved progress to {sheet_path}")
                return
            if ans in CHOICES:
                df.at[idx, "label"] = CHOICES[ans]
                df.to_csv(sheet_path, index=False)
                break
            print("Enter 1, 2, 3, 4, or q.")

    df.to_csv(sheet_path, index=False)
    print(f"\nAll {total} rows labelled and saved to {sheet_path}!")


if __name__ == "__main__":
    main()
