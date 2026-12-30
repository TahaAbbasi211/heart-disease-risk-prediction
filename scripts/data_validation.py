"""UCI Heart Disease raw-data validation, Cleveland reproduction, and coverage audit.

This module is strictly for offline evaluation and data-audit scripts.
Production runtime modules (`heart_risk/` and `app.py`) must NEVER import it.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

from common import CAT_COLS_NON_INVASIVE, NUM_COLS  # noqa: E402
from heart_risk.presets import CATEGORICAL_CODES, INTEGER_NUMERIC_COLS, NUMERIC_BOUNDS  # noqa: E402
from scripts.ml_common import (  # noqa: E402
    normalize_text_newlines,
    sha256_file,
    sha256_text_bytes_normalized,
    sha256_text_file_normalized,
)

RAW_COLS: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]
CORE_11_COLS: list[str] = list(NUM_COLS) + list(CAT_COLS_NON_INVASIVE)
VALID_NUM_VALUES: frozenset[int] = frozenset({0, 1, 2, 3, 4})

UCI_PRIMARY_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease"
UCI_DATASET_45_ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/45/heart+disease"
UCI_DATASET_DOI = "10.24432/C52P4X"
UCI_MANIFEST_VERSION = 1

UCI_OFFICIAL_MANIFEST: dict[str, dict[str, Any]] = {
    "processed.cleveland.data": {
        "cohort_key": "cleveland",
        "center": "Cleveland Clinic Foundation",
        "source": UCI_DATASET_URL,
        "doi": UCI_DATASET_DOI,
        "n_rows": 303,
        "normalized_sha256": "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8",
    },
    "processed.hungarian.data": {
        "cohort_key": "hungarian",
        "center": "Hungarian Institute of Cardiology, Budapest",
        "source": UCI_DATASET_URL,
        "doi": UCI_DATASET_DOI,
        "n_rows": 294,
        "normalized_sha256": "d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796",
    },
    "processed.switzerland.data": {
        "cohort_key": "switzerland",
        "center": "University Hospital, Zurich, Switzerland",
        "source": UCI_DATASET_URL,
        "doi": UCI_DATASET_DOI,
        "n_rows": 123,
        "normalized_sha256": "834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314",
    },
    "processed.va.data": {
        "cohort_key": "va",
        "center": "V.A. Medical Center, Long Beach, CA",
        "source": UCI_DATASET_URL,
        "doi": UCI_DATASET_DOI,
        "n_rows": 200,
        "normalized_sha256": "e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f",
    },
}

_HTML_MARKERS = ("<!doctype", "<html", "<head", "<body", "<script", "<title")


class DataValidationError(ValueError):
    """Raised when a UCI Heart Disease payload or local file fails integrity checks."""


def official_external_cohorts_provenance() -> dict[str, dict[str, Any]]:
    """Return canonical expected provenance entries for the 3 external UCI cohorts."""
    out: dict[str, dict[str, Any]] = {}
    for fname, entry in UCI_OFFICIAL_MANIFEST.items():
        ck = str(entry["cohort_key"])
        if ck == "cleveland":
            continue
        out[ck] = {
            "filename": fname,
            "n_rows": int(entry["n_rows"]),
            "normalized_sha256": str(entry["normalized_sha256"]),
        }
    return out


def verify_official_uci_identity(
    filename: str,
    data_bytes: bytes,
    n_rows: int,
) -> dict[str, Any]:
    """Verify exact official UCI Heart Disease (#45) filename, row count & LF-normalized SHA-256."""
    entry = UCI_OFFICIAL_MANIFEST.get(filename)
    if entry is None:
        raise DataValidationError(
            f"{filename}: unrecognized dataset filename; expected one of "
            f"{sorted(UCI_OFFICIAL_MANIFEST.keys())} (manifest v{UCI_MANIFEST_VERSION})."
        )
    expected_rows = int(entry["n_rows"])
    expected_sha = str(entry["normalized_sha256"])
    actual_sha = sha256_text_bytes_normalized(data_bytes)
    if int(n_rows) != expected_rows:
        raise DataValidationError(
            f"{filename}: row count {n_rows} != expected {expected_rows} for official "
            f"UCI {entry['center']} cohort (normalized_sha256={actual_sha})."
        )
    if actual_sha != expected_sha:
        raise DataValidationError(
            f"{filename}: normalized SHA-256 mismatch ({actual_sha} != expected {expected_sha}) "
            f"against official UCI Dataset #45 manifest v{UCI_MANIFEST_VERSION}."
        )
    return {
        "manifest_version": UCI_MANIFEST_VERSION,
        "cohort_key": entry["cohort_key"],
        "center": entry["center"],
        "source": entry["source"],
        "doi": entry["doi"],
        "expected_n_rows": expected_rows,
        "expected_normalized_sha256": expected_sha,
        "actual_normalized_sha256": actual_sha,
        "verified_official_identity": True,
    }


def _is_integer_value(val: float) -> bool:
    return math.isfinite(val) and abs(val - round(val)) < 1e-12


def validate_raw_uci_bytes(data_bytes: bytes, source_name: str) -> list[list[str]]:
    """Validate raw UCI processed CSV bytes before target creation or caching."""
    if not data_bytes or not data_bytes.strip():
        raise DataValidationError(f"{source_name}: empty payload.")

    try:
        text = data_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = data_bytes.decode("latin-1")

    head_lower = text[:4096].lower()
    for marker in _HTML_MARKERS:
        if marker in head_lower:
            raise DataValidationError(
                f"{source_name}: HTML/error markup detected ({marker!r}); expected raw UCI CSV rows."
            )

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise DataValidationError(f"{source_name}: zero non-empty data lines.")

    parsed_rows = list(csv.reader(lines))
    for row_idx, row in enumerate(parsed_rows, start=1):
        if len(row) != len(RAW_COLS):
            raise DataValidationError(
                f"{source_name}: line {row_idx} has {len(row)} columns, expected {len(RAW_COLS)}."
            )
        for col_idx, cell_raw in enumerate(row):
            cell = cell_raw.strip()
            col_name = RAW_COLS[col_idx]
            if cell == "?":
                if col_name == "num":
                    raise DataValidationError(
                        f"{source_name}: line {row_idx} has missing '?' in required target column 'num'."
                    )
                continue
            if not cell:
                raise DataValidationError(
                    f"{source_name}: line {row_idx} column '{col_name}' is empty."
                )
            try:
                num_val = float(cell)
            except ValueError as exc:
                raise DataValidationError(
                    f"{source_name}: line {row_idx} column '{col_name}' has invalid token {cell!r}."
                ) from exc
            if not math.isfinite(num_val):
                raise DataValidationError(
                    f"{source_name}: line {row_idx} column '{col_name}' is non-finite ({cell!r})."
                )
            if col_name == "num":
                if not _is_integer_value(num_val) or int(round(num_val)) not in VALID_NUM_VALUES:
                    raise DataValidationError(
                        f"{source_name}: line {row_idx} target 'num'={cell!r} is outside valid integer domain {{0,1,2,3,4}}."
                    )

    return parsed_rows


def load_and_audit_uci_raw(
    source: Path | bytes,
    source_name: str,
    *,
    origin: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate raw UCI bytes or file, construct binary target safely, and audit schema."""
    if isinstance(source, Path):
        if not source.exists():
            raise DataValidationError(f"{source_name}: file not found at {source}.")
        data_bytes = source.read_bytes()
    else:
        data_bytes = bytes(source)

    raw_sha256 = hashlib.sha256(data_bytes).hexdigest()
    normalized_sha256 = sha256_text_bytes_normalized(data_bytes)
    parsed_rows = validate_raw_uci_bytes(data_bytes, source_name)
    normalized_text = "\n".join(",".join(c.strip() for c in r) for r in parsed_rows)
    df = pd.read_csv(
        io.StringIO(normalized_text),
        header=None,
        names=RAW_COLS,
        na_values="?",
    )

    if list(df.columns) != RAW_COLS:
        raise DataValidationError(f"{source_name}: column mismatch {list(df.columns)} != {RAW_COLS}.")
    if df["num"].isna().any():
        raise DataValidationError(f"{source_name}: null 'num' entries detected after parsing.")
    for col in RAW_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")

    num_int = df["num"].round().astype("int64")
    if not np.all(np.isin(num_int.to_numpy(), sorted(VALID_NUM_VALUES))):
        raise DataValidationError(f"{source_name}: 'num' contains out-of-range labels.")
    df["target"] = (num_int > 0).astype("int64")

    df_cleaned = df.copy()
    df_cleaned.loc[df_cleaned["chol"] == 0, "chol"] = np.nan
    df_cleaned.loc[df_cleaned["trestbps"] == 0, "trestbps"] = np.nan

    oob_counts: dict[str, int] = {}
    for col in NUM_COLS:
        lo, hi = NUMERIC_BOUNDS[col]
        obs = df_cleaned[col].dropna()
        cnt = int(((obs < lo) | (obs > hi)).sum())
        if cnt > 0:
            oob_counts[col] = cnt

    bad_cat_counts: dict[str, int] = {}
    for col, allowed in CATEGORICAL_CODES.items():
        obs = df_cleaned[col].dropna()
        cnt = int((~obs.isin(allowed)).sum())
        if cnt > 0:
            bad_cat_counts[col] = cnt

    num_vc = {str(k): int(v) for k, v in sorted(num_int.value_counts().items())}
    audit: dict[str, Any] = {
        "source_name": source_name,
        "origin": origin,
        "sha256": normalized_sha256,
        "normalized_sha256": normalized_sha256,
        "raw_sha256": raw_sha256,
        "n_rows": int(len(df)),
        "n_raw_cols": int(len(RAW_COLS)),
        "columns": list(RAW_COLS),
        "dtypes": {col: str(df[col].dtype) for col in RAW_COLS},
        "duplicate_row_count": int(df[RAW_COLS].duplicated().sum()),
        "num_missing_count": int(df["num"].isna().sum()),
        "num_value_counts": num_vc,
        "missing_counts": {col: int(df[col].isna().sum()) for col in RAW_COLS},
        "missing_pct": {col: float(df[col].isna().mean() * 100.0) for col in RAW_COLS},
        "impossible_zero_counts": {
            "chol": int((df["chol"] == 0).sum()),
            "trestbps": int((df["trestbps"] == 0).sum()),
        },
        "out_of_bounds_after_zero_clean": oob_counts,
        "invalid_categorical_codes": bad_cat_counts,
    }
    return df, audit


def build_cleveland_heart_df(
    raw_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Cleveland binary dataset matching notebooks/00_get_data.ipynb from raw UCI file."""
    df_raw, audit = load_and_audit_uci_raw(
        raw_path, "processed.cleveland.data", origin="local_cleveland_raw"
    )
    df_heart = df_raw.drop(columns=["num"]).copy()
    return df_heart, audit


def verify_cleveland_reproduction(
    raw_path: Path,
    heart_csv_path: Path,
    *,
    verify_official: bool = True,
) -> dict[str, Any]:
    """Verify data/heart.csv matches validated reproduction of processed.cleveland.data."""
    raw_bytes = raw_path.read_bytes()
    repro_df, raw_audit = build_cleveland_heart_df(raw_path)
    if verify_official:
        official_info = verify_official_uci_identity(
            "processed.cleveland.data", raw_bytes, int(raw_audit["n_rows"])
        )
    else:
        official_info = {"verified_official_identity": False, "custom_or_fixture_mode": True}

    csv_df = pd.read_csv(heart_csv_path)

    exact_columns = list(repro_df.columns) == list(csv_df.columns)
    exact_shape = repro_df.shape == csv_df.shape
    max_abs_diff = 0.0
    if exact_columns and exact_shape:
        for col in repro_df.columns:
            repro_na = repro_df[col].isna().to_numpy()
            csv_na = csv_df[col].isna().to_numpy()
            if not np.array_equal(repro_na, csv_na):
                raise DataValidationError(
                    f"Cleveland reproduction NaN pattern mismatch in column '{col}'."
                )
            valid = ~repro_na
            if valid.any():
                diff = float(
                    np.max(
                        np.abs(
                            repro_df.loc[valid, col].to_numpy(dtype=float)
                            - csv_df.loc[valid, col].to_numpy(dtype=float)
                        )
                    )
                )
                max_abs_diff = max(max_abs_diff, diff)
    else:
        raise DataValidationError(
            f"Cleveland CSV shape/column mismatch: reproduced={repro_df.shape}, disk={csv_df.shape}."
        )

    if max_abs_diff > 1e-12:
        raise DataValidationError(
            f"Cleveland reproduction value drift max_abs_diff={max_abs_diff} > 1e-12."
        )

    return {
        **raw_audit,
        "official_identity": official_info,
        "heart_csv_sha256": sha256_text_file_normalized(heart_csv_path),
        "heart_csv_raw_sha256": sha256_file(heart_csv_path),
        "reproduces_heart_csv_exact": True,
        "max_abs_diff_vs_heart_csv": max_abs_diff,
    }


def _extract_member_from_uci_zip(zip_bytes: bytes, target_filename: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for member in zf.namelist():
            if Path(member).name == target_filename:
                return zf.read(member)
    raise DataValidationError(
        f"Member '{target_filename}' was not found inside official UCI dataset #45 archive."
    )


def _atomic_write_text_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_text_newlines(data)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(normalized)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def fetch_or_load_uci_cohort(
    filename: str,
    cache_dir: Path,
    *,
    offline: bool = False,
    verify_official: bool = True,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, Path, dict[str, Any]]:
    """Load cached UCI file or download via primary/zip fallback with structure & official identity verification."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / filename

    if not force_refresh and cache_path.exists() and cache_path.stat().st_size > 0:
        data_bytes = cache_path.read_bytes()
        df, audit = load_and_audit_uci_raw(
            data_bytes, filename, origin="cached_local"
        )
        if verify_official:
            audit["official_identity"] = verify_official_uci_identity(
                filename, data_bytes, int(audit["n_rows"])
            )
        else:
            audit["official_identity"] = {
                "verified_official_identity": False,
                "custom_or_fixture_mode": True,
            }
        return df, cache_path, audit

    if offline:
        raise FileNotFoundError(
            f"Offline mode requested, but cached UCI dataset is missing: {cache_path}"
        )

    primary_url = f"{UCI_PRIMARY_BASE}/{filename}"
    raw_bytes: bytes | None = None
    origin = ""
    primary_error: Exception | None = None
    try:
        with urllib.request.urlopen(primary_url, timeout=20) as resp:
            candidate = resp.read()
        parsed = validate_raw_uci_bytes(candidate, f"{filename} (primary)")
        if verify_official:
            verify_official_uci_identity(filename, candidate, len(parsed))
        raw_bytes = candidate
        origin = "downloaded_uci_ml"
    except Exception as exc:  # noqa: BLE001
        primary_error = exc

    if raw_bytes is None:
        try:
            with urllib.request.urlopen(UCI_DATASET_45_ZIP_URL, timeout=30) as resp:
                zip_bytes = resp.read()
            candidate = _extract_member_from_uci_zip(zip_bytes, filename)
            parsed = validate_raw_uci_bytes(candidate, f"{filename} (dataset45_zip)")
            if verify_official:
                verify_official_uci_identity(filename, candidate, len(parsed))
            raw_bytes = candidate
            origin = "downloaded_uci_zip_45"
        except Exception as zip_exc:
            raise RuntimeError(
                f"Failed to download & validate '{filename}' from primary ({primary_error}) "
                f"and UCI #45 zip fallback ({zip_exc})."
            ) from zip_exc

    df, audit = load_and_audit_uci_raw(raw_bytes, filename, origin=origin)
    if verify_official:
        audit["official_identity"] = verify_official_uci_identity(
            filename, raw_bytes, int(audit["n_rows"])
        )
    else:
        audit["official_identity"] = {
            "verified_official_identity": False,
            "custom_or_fixture_mode": True,
        }
    _atomic_write_text_bytes(cache_path, raw_bytes)
    return df, cache_path, audit


def compute_form_coverage_audit(
    df_raw: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, dict[str, Any]]:
    """Measure pre-imputation form-eligible coverage across all 11 core inputs.

    Applies impossible-zero cleaning (``chol == 0 -> NaN``, ``trestbps == 0 -> NaN``)
    before checking completeness, ``NUMERIC_BOUNDS``, and ``CATEGORICAL_CODES``.
    Returns ``(eligible_mask, X_cleaned, summary_dict)`` with mutually exclusive
    exclusion counts so no row is double-counted across overlapping reasons.
    """
    X_raw = df_raw[CORE_11_COLS].copy()
    X_clean = X_raw.copy()
    X_clean.loc[X_clean["chol"] == 0, "chol"] = np.nan
    X_clean.loc[X_clean["trestbps"] == 0, "trestbps"] = np.nan

    y = df_raw["target"].to_numpy(dtype=int)
    n_total = int(len(df_raw))
    n_pos = int(y.sum())
    n_neg = n_total - n_pos

    complete_11_mask = X_clean.notna().all(axis=1)
    has_missing_11 = ~complete_11_mask

    bounds_ok = pd.Series(True, index=df_raw.index)
    oob_by_col: dict[str, int] = {}
    non_int_by_col: dict[str, int] = {}
    for col in NUM_COLS:
        lo, hi = NUMERIC_BOUNDS[col]
        bad = X_clean[col].notna() & ((X_clean[col] < lo) | (X_clean[col] > hi))
        if bad.any():
            oob_by_col[col] = int(bad.sum())
        bounds_ok &= ~bad
        if col in INTEGER_NUMERIC_COLS:
            bad_int = X_clean[col].notna() & ((X_clean[col] - X_clean[col].round()).abs() > 1e-12)
            if bad_int.any():
                non_int_by_col[col] = int(bad_int.sum())
            bounds_ok &= ~bad_int

    cat_ok = pd.Series(True, index=df_raw.index)
    bad_cat_by_col: dict[str, int] = {}
    for col in CAT_COLS_NON_INVASIVE:
        allowed = set(CATEGORICAL_CODES[col])
        bad = X_clean[col].notna() & (~X_clean[col].isin(allowed))
        if bad.any():
            bad_cat_by_col[col] = int(bad.sum())
        cat_ok &= ~bad

    has_invalid_11 = (~bounds_ok) | (~cat_ok)
    eligible_mask = complete_11_mask & (~has_invalid_11)

    excl_missing_only = int((has_missing_11 & (~has_invalid_11)).sum())
    excl_invalid_only = int(((~has_missing_11) & has_invalid_11).sum())
    excl_both = int((has_missing_11 & has_invalid_11).sum())
    n_excluded = int((~eligible_mask).sum())
    assert excl_missing_only + excl_invalid_only + excl_both == n_excluded

    elig_y = y[eligible_mask.to_numpy()]
    n_elig = int(eligible_mask.sum())
    elig_pos = int(elig_y.sum()) if n_elig > 0 else 0
    elig_neg = n_elig - elig_pos

    imputation_rates = {
        "raw": {
            col: float(X_raw[col].isna().mean()) if n_total > 0 else None
            for col in CORE_11_COLS
        },
        "impossible_zeros_as_nan": {
            col: float(X_clean[col].isna().mean()) if n_total > 0 else None
            for col in CORE_11_COLS
        },
        "form_eligible_11": {
            col: 0.0 if n_elig > 0 else None for col in CORE_11_COLS
        },
    }

    summary = {
        "n_total": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": float(n_pos / n_total) if n_total > 0 else None,
        "n_complete_11": int(complete_11_mask.sum()),
        "pct_complete_11": float(complete_11_mask.mean() * 100.0) if n_total > 0 else None,
        "n_eligible_11": n_elig,
        "pct_eligible_11": float(eligible_mask.mean() * 100.0) if n_total > 0 else None,
        "eligible_n_pos": elig_pos,
        "eligible_n_neg": elig_neg,
        "eligible_prevalence": float(elig_pos / n_elig) if n_elig > 0 else None,
        "n_excluded": n_excluded,
        "mutually_exclusive_exclusions": {
            "missing_core_11_only": excl_missing_only,
            "bounds_or_cat_only": excl_invalid_only,
            "both_missing_and_bounds_or_cat": excl_both,
        },
        "non_exclusive_exclusion_reasons": {
            "any_missing_core_11_after_zero_clean": int(has_missing_11.sum()),
            "any_out_of_bounds_or_invalid_cat": int(has_invalid_11.sum()),
            "out_of_bounds_by_col": oob_by_col,
            "non_integer_by_col": non_int_by_col,
            "invalid_cat_by_col": bad_cat_by_col,
            "missing_by_col_after_zero_clean": {
                col: int(X_clean[col].isna().sum()) for col in CORE_11_COLS
            },
        },
        "imputation_rate_by_feature": imputation_rates,
    }
    return eligible_mask, X_clean, summary
