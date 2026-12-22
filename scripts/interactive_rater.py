"""Fast terminal reviewer for filling a blinded rater sheet without opening files manually.

Usage
-----
python scripts/interactive_rater.py --sheet outputs/labelling/rater2_sheet.csv --rater alice

Labels
------
1 clean      resampling is only ever applied to training data (inside folds / a pipeline)
2 test_leak  resampling is applied to data that includes rows later used as the final test set
3 cv_leak    final test set is clean, but resampling happens before CV / a validation split
4 unclear    cannot tell without running the code
5 no_eval    the file never evaluates a model on held-out data (nothing to leak into)

Commands: b = back (undo previous), m = show ALL matching lines, c N = context around line N,
q = save & quit.  Two DIFFERENT people must label the two sheets, each working alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

repo_root = Path(__file__).resolve().parent.parent
files_dir = repo_root / "files"
if files_dir.is_dir() and str(files_dir) not in sys.path:
    sys.path.insert(0, str(files_dir))

try:
    from leakscan import load_code  # noqa: E402
except ModuleNotFoundError:
    def load_code(path: Path) -> Optional[str]:
        try:
            if path.suffix == ".ipynb":
                nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
                cells = nb.get("cells") or [c for ws in nb.get("worksheets", []) for c in ws.get("cells", [])]
                chunks = [
                    "".join(c.get("source") or c.get("input") or "")
                    if isinstance(c.get("source") or c.get("input") or "", list)
                    else (c.get("source") or c.get("input") or "")
                    for c in cells
                    if c.get("cell_type") == "code"
                ]
                raw = "\n\n".join(chunks)
            else:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            return "\n".join(
                "" if line.lstrip().startswith(("%", "!")) else line for line in raw.splitlines()
            )
        except Exception:
            return None

KEYS = (
    "fit_resample", "fit_sample", "train_test_split", "cross_val", "GridSearch",
    "RandomizedSearch", ".split(", "Pipeline", "make_pipeline", "SMOTE",
    "RandomOverSampler", "RandomUnderSampler",
)
CHOICES = {"1": "clean", "2": "test_leak", "3": "cv_leak", "4": "unclear", "5": "no_eval"}
DEFAULT_CAP = 40


def _is_import(line: str) -> bool:
    s = line.strip()
    return s.startswith(("import ", "from ")) and " import " in s or s.startswith("import ")


def matching_lines(code: str, include_imports: bool = False) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(code.splitlines(), 1):
        if any(k in line for k in KEYS) and (include_imports or not _is_import(line)):
            out.append((i, line.strip()[:110]))
    return out


def label_sheet(
    df: pd.DataFrame,
    sheet_path: Path,
    rater: str,
    input_fn: Callable[[str], str] = input,
    loader: Callable[[Path], Optional[str]] = load_code,
    root: Optional[Path] = None,
    out: Callable[..., None] = print,
) -> pd.DataFrame:
    df["label"] = df["label"].fillna("").astype(object)
    df["rater"] = rater
    total = len(df)
    done_before = [i for i in df.index if str(df.at[i, "label"]).strip() in CHOICES.values()]
    idx = 0
    while idx < total:
        row = df.iloc[idx]
        if str(row["label"]).strip() in CHOICES.values() and idx in done_before:
            idx += 1
            continue
        p = Path(row["path"])
        if root is not None and not p.is_absolute():
            p = root / p
        code = loader(p)
        if code is None:  # never let a missing file look like "nothing found -> clean"
            raise FileNotFoundError(
                f"Cannot read {p} (row {idx + 1}, {row['sample_id']}). Fix the path (--root) "
                f"before labelling; unreadable files must not be labelled."
            )
        hits = matching_lines(code)
        out("\n" + "=" * 72)
        out(f"[{idx + 1}/{total}] {row['sample_id']} | {p}")
        out("-" * 72)
        for i, line in hits[:DEFAULT_CAP]:
            out(f"  L{i}: {line}")
        if len(hits) > DEFAULT_CAP:
            out(f"  ... {len(hits) - DEFAULT_CAP} more matching lines hidden (type m to show all)")
        if not hits:
            out("  (no split/resample lines matched)")
        out("-" * 72)
        while True:
            ans = input_fn("1=clean 2=test_leak 3=cv_leak 4=unclear 5=no_eval | b m c<N> q > ").strip().lower()
            if ans == "q":
                df.to_csv(sheet_path, index=False)
                out(f"Saved progress to {sheet_path}")
                return df
            if ans == "m":
                for i, line in matching_lines(code, include_imports=True):
                    out(f"  L{i}: {line}")
                continue
            if ans.startswith("c"):
                try:
                    n = int(ans.replace("c", "").strip())
                except ValueError:
                    out("Usage: c 123")
                    continue
                lines = code.splitlines()
                for i in range(max(1, n - 8), min(len(lines), n + 8) + 1):
                    out(f"  L{i}: {lines[i - 1][:110]}")
                continue
            if ans == "b":
                if idx == 0:
                    out("Already at the first row.")
                    continue
                idx -= 1
                df.at[idx, "label"] = ""
                if idx in done_before:
                    done_before.remove(idx)
                df.to_csv(sheet_path, index=False)
                break
            if ans in CHOICES:
                df.at[idx, "label"] = CHOICES[ans]
                df.to_csv(sheet_path, index=False)
                idx += 1
                break
            out("Enter 1-5, b, m, c<N>, or q.")
    df.to_csv(sheet_path, index=False)
    out(f"\nAll {total} rows labelled and saved to {sheet_path}!")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive terminal labeller for rater sheets.")
    parser.add_argument("--sheet", type=str, default="outputs/labelling/rater2_sheet.csv")
    parser.add_argument("--rater", type=str, required=True, help="Your name; must differ between the two raters.")
    parser.add_argument("--root", type=str, default=None, help="Directory that relative sheet paths are relative to.")
    args = parser.parse_args()
    sheet_path = Path(args.sheet)
    print(__doc__)
    label_sheet(pd.read_csv(sheet_path), sheet_path, args.rater, root=Path(args.root) if args.root else None)


if __name__ == "__main__":
    main()
