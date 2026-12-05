"""Strict local raw dataset discovery and archival integrity audit.

GUARDRAIL #1:
- Recursively locate `Speed Dating Data.csv` (case-insensitive) across `.`, `data/`, `raw/`, and `datasets/`
  (plus parent workspace root if invoked inside a subfolder).
- Inspect and log any additional raw CSV/key files present in the workspace.
- NEVER attempt external network downloads and NEVER synthesize fake speed-dating rows.
- If `Speed Dating Data.csv` is absent, raise FileNotFoundError loudly listing the files found.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import (
    EXPECTED_RAW_COLS,
    EXPECTED_RAW_ROWS,
    EXPECTED_UNIQUE_IID,
    EXPECTED_WAVES,
    PROJECT_ROOT,
    RAW_ENCODING,
    REQUIRED_COLUMNS,
    TARGET_CSV_FILENAME,
    WORKSPACE_ROOT,
)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "env",
        ".git",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        "outputs",
    }
)


@dataclass(frozen=True)
class DatasetAudit:
    csv_path: Path
    sha256: str
    raw_rows: int
    raw_cols: int
    unique_iid: int
    unique_waves: int
    additional_raw_files: tuple[str, ...]
    matches_expected_archival_shape: bool


def _iter_workspace_files(roots: Sequence[Path]) -> list[Path]:
    """Return sorted unique non-excluded files across candidate search roots."""
    seen: set[Path] = set()
    discovered: list[Path] = []

    for root in roots:
        if not root.exists():
            continue
        resolved_root = root.resolve()
        for item in resolved_root.rglob("*"):
            if not item.is_file():
                continue
            rel_parts = item.relative_to(resolved_root).parts
            if any(part in EXCLUDED_DIRS for part in rel_parts):
                continue
            resolved_item = item.resolve()
            if resolved_item not in seen:
                seen.add(resolved_item)
                discovered.append(resolved_item)

    discovered.sort(key=lambda p: str(p).lower())
    return discovered


def discover_speed_dating_csv(
    search_roots: Sequence[Path] | None = None,
) -> tuple[Path, list[Path]]:
    """Locate `Speed Dating Data.csv` (case-insensitive) strictly from local disk.

    Priority search order within each root:
      1. `<root>/Speed Dating Data.csv`
      2. `<root>/data/`, `<root>/raw/`, `<root>/datasets/`
      3. Recursive scan across remaining subdirectories of `<root>`.

    Raises:
        FileNotFoundError: With complete inventory of discovered local files if absent.
    """
    if search_roots is None:
        roots: list[Path] = [PROJECT_ROOT]
        if WORKSPACE_ROOT != PROJECT_ROOT:
            roots.append(WORKSPACE_ROOT)
    else:
        roots = [Path(r) for r in search_roots]

    target_lower = TARGET_CSV_FILENAME.lower()
    priority_subdirs = (".", "data", "raw", "datasets")

    all_files = _iter_workspace_files(roots)
    raw_related_exts = {".csv", ".doc", ".docx", ".pdf", ".txt", ".arff", ".xls", ".xlsx"}
    aux_files = [
        p
        for p in all_files
        if p.suffix.lower() in raw_related_exts
        and p.name.lower() not in {
            target_lower,
            "requirements.txt",
            "readme.md",
            "readme_data.md",
            "results_obtained.md",
            "results_obtained.xlsx",
        }
    ]

    # Check priority folders first so canonical locations win deterministically
    for root in roots:
        if not root.exists():
            continue
        for sub in priority_subdirs:
            base = root if sub == "." else (root / sub)
            if not base.exists():
                continue
            for p in sorted(base.rglob("*"), key=lambda x: str(x).lower()):
                if not p.is_file():
                    continue
                if any(part in EXCLUDED_DIRS for part in p.relative_to(root).parts):
                    continue
                if p.name.lower() == target_lower:
                    return p.resolve(), aux_files

    # Fallback recursive match anywhere under roots
    for p in all_files:
        if p.name.lower() == target_lower:
            return p.resolve(), aux_files

    found_listing = (
        "\n".join(f"  - {p}" for p in all_files[:60])
        if all_files
        else "  (no files found in searched roots)"
    )
    searched_str = ", ".join(str(r.resolve()) for r in roots)
    raise FileNotFoundError(
        "\n"
        "========================================================================\n"
        "FATAL DATA INTEGRITY HALT — LOCAL `Speed Dating Data.csv` NOT FOUND\n"
        "========================================================================\n"
        f"Searched local roots (recursive across ., data/, raw/, datasets/):\n"
        f"  {searched_str}\n\n"
        "Per Scientific Integrity Guardrail #1:\n"
        "  - External network downloads are prohibited inside the pipeline.\n"
        "  - Synthetic/fake speed-dating rows are strictly forbidden.\n\n"
        "HOW TO RESOLVE:\n"
        "  Download Fisman & Iyengar's Columbia Speed Dating dataset (`Speed Dating Data.csv`,\n"
        "  8,378 rows x 195 columns, ISO-8859-1 encoding) from Kaggle:\n"
        "    https://www.kaggle.com/datasets/annavictoria/speed-dating-experiment\n"
        "  or Columbia University Statistics Archive:\n"
        "    http://www.stat.columbia.edu/~gelman/arm/examples/speed.dating/\n"
        f"  and place it at:\n"
        f"    {PROJECT_ROOT / 'data' / TARGET_CSV_FILENAME}\n\n"
        f"Files currently found in workspace ({len(all_files)} total):\n"
        f"{found_listing}\n"
        "========================================================================"
    )


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_speed_dating_data(
    search_roots: Sequence[Path] | None = None,
) -> tuple[pd.DataFrame, DatasetAudit]:
    """Discover, validate, and load `Speed Dating Data.csv` with ISO-8859-1 encoding."""
    csv_path, aux_files = discover_speed_dating_csv(search_roots=search_roots)
    sha256 = compute_sha256(csv_path)

    df = pd.read_csv(csv_path, encoding=RAW_ENCODING, low_memory=False)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Loaded `{csv_path}`, but required Columbia Speed Dating columns are missing: "
            f"{missing_cols}. Ensure the 195-column raw CSV (not renamed OpenML .arff) is used."
        )

    raw_rows, raw_cols = df.shape
    unique_iid = int(pd.to_numeric(df["iid"], errors="coerce").dropna().nunique())
    unique_waves = int(pd.to_numeric(df["wave"], errors="coerce").dropna().nunique())

    matches_expected = (
        raw_rows == EXPECTED_RAW_ROWS
        and raw_cols == EXPECTED_RAW_COLS
        and unique_iid == EXPECTED_UNIQUE_IID
        and unique_waves == EXPECTED_WAVES
    )

    audit = DatasetAudit(
        csv_path=csv_path,
        sha256=sha256,
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        unique_iid=unique_iid,
        unique_waves=unique_waves,
        additional_raw_files=tuple(str(p) for p in aux_files),
        matches_expected_archival_shape=matches_expected,
    )
    return df, audit
