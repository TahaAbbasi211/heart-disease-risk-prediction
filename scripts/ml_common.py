"""Shared ML training, calibration, extraction, and provenance helpers for dev scripts.

This module is strictly for offline training, evaluation, export, and verification
scripts. Production runtime modules (`heart_risk/` and `app.py`) must NEVER
import `scripts.ml_common` or any ML/scientific library.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT / "notebooks"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

from common import (  # noqa: E402
    CAT_COLS_FULL,
    CAT_COLS_NON_INVASIVE,
    NUM_COLS,
)
from heart_risk.presets import DEFAULT_LOW_MAX, DEFAULT_MODERATE_MAX  # noqa: E402

C_GRID: list[float] = [0.01, 0.1, 1.0, 10.0]
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_ECE_BINS: int = 10
LOGREG_MAX_ITER: int = 1000
BOOTSTRAP_RESAMPLES: int = 2000
BOOTSTRAP_SEED: int = 42
CLEANING_COVERAGE_PROTOCOL: str = "v2_chol_trestbps_zero_to_nan_int4_bounds"

PIPELINE_SPEC_CONFIG: dict[str, Any] = {
    "c_grid": list(C_GRID),
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "n_ece_bins": N_ECE_BINS,
    "logreg_max_iter": LOGREG_MAX_ITER,
    "num_cols": list(NUM_COLS),
    "cat_cols_full": list(CAT_COLS_FULL),
    "cat_cols_non_invasive": list(CAT_COLS_NON_INVASIVE),
    "num_imputer_strategy": "median",
    "cat_imputer_strategy": "most_frequent",
    "onehot_handle_unknown": "ignore",
    "cleaning_coverage_protocol": CLEANING_COVERAGE_PROTOCOL,
    "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "risk_bands": {
        "low_max": float(DEFAULT_LOW_MAX),
        "moderate_max": float(DEFAULT_MODERATE_MAX),
    },
}


def make_logreg_pipeline(cat_cols: list[str], c: float) -> Pipeline:
    """Build the canonical preprocessing + LogisticRegression pipeline from PIPELINE_SPEC_CONFIG."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy=str(PIPELINE_SPEC_CONFIG["num_imputer_strategy"]))),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy=str(PIPELINE_SPEC_CONFIG["cat_imputer_strategy"]))),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown=str(PIPELINE_SPEC_CONFIG["onehot_handle_unknown"]),
                    sparse_output=False,
                ),
            ),
        ]
    )
    prep = ColumnTransformer(
        [
            ("num", numeric, list(PIPELINE_SPEC_CONFIG["num_cols"])),
            ("cat", categorical, list(cat_cols)),
        ]
    )
    return Pipeline(
        [
            ("prep", prep),
            (
                "model",
                LogisticRegression(
                    max_iter=int(PIPELINE_SPEC_CONFIG["logreg_max_iter"]),
                    C=float(c),
                ),
            ),
        ]
    )


def compute_ece_with_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_ECE_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute equal-width ECE and reliability rows ([0.0, 0.1], then (lo, hi])."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y_true_arr)
    ece = 0.0
    rows: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == 0:
            mask = (y_prob_arr >= lo) & (y_prob_arr <= hi)
        else:
            mask = (y_prob_arr > lo) & (y_prob_arr <= hi)
        count = int(mask.sum())
        if count > 0 and n_total > 0:
            mean_pred = float(y_prob_arr[mask].mean())
            obs_freq = float(y_true_arr[mask].mean())
            gap = abs(obs_freq - mean_pred)
            ece += (count / n_total) * gap
        else:
            mean_pred = None
            obs_freq = None
            gap = None
        rows.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "bin_lower": round(lo, 2),
                "bin_upper": round(hi, 2),
                "count": count,
                "mean_pred_prob": mean_pred,
                "observed_freq": obs_freq,
                "abs_gap": gap,
            }
        )

    return float(ece), rows


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_ECE_BINS,
) -> float:
    """Compute scalar equal-width Expected Calibration Error."""
    ece, _ = compute_ece_with_bins(y_true, y_prob, n_bins=n_bins)
    return ece


def extract_mode_spec(
    mode: str,
    cat_cols: list[str],
    pipe: Pipeline,
) -> dict[str, Any]:
    """Unwrap a freshly fit sklearn Pipeline into the core model.json v2 mode schema."""
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    num_pipe = prep.named_transformers_["num"]
    cat_pipe = prep.named_transformers_["cat"]
    num_imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    onehot = cat_pipe.named_steps["onehot"]

    output_features = [str(n) for n in prep.get_feature_names_out()]
    coef = [float(w) for w in np.ravel(model.coef_)]
    intercept = float(np.ravel(model.intercept_)[0])
    if len(coef) != len(output_features):
        raise ValueError(
            f"{mode}: coef length {len(coef)} != output_features length {len(output_features)}"
        )

    return {
        "name": mode,
        "numeric_cols": list(NUM_COLS),
        "categorical_cols": list(cat_cols),
        "numeric": {
            col: {
                "median": float(num_imputer.statistics_[i]),
                "mean": float(scaler.mean_[i]),
                "scale": float(scaler.scale_[i]),
            }
            for i, col in enumerate(NUM_COLS)
        },
        "categorical": {
            col: {
                "mode": float(cat_imputer.statistics_[i]),
                "categories": [float(c) for c in onehot.categories_[i]],
            }
            for i, col in enumerate(cat_cols)
        },
        "output_features": output_features,
        "coef": coef,
        "intercept": intercept,
    }


def normalize_text_newlines(data: bytes) -> bytes:
    """Canonicalize CRLF/CR line endings to LF so text checksums are OS-portable."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def sha256_text_bytes_normalized(data: bytes) -> str:
    """Return lowercase hex SHA-256 of LF-normalized UTF-8/ASCII text bytes."""
    return hashlib.sha256(normalize_text_newlines(data)).hexdigest()


def sha256_text_file_normalized(path: Path) -> str:
    """Return lowercase hex SHA-256 of a text file after normalizing line endings to LF."""
    return sha256_text_bytes_normalized(path.read_bytes())


def write_text_lf(path: Path, text: str) -> None:
    """Write UTF-8 text deterministically with canonical LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n").replace("\r", "\n"), encoding="utf-8", newline="\n")


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a raw file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_training_config_fingerprint() -> str:
    """Compute a stable SHA-256 fingerprint of shared PIPELINE_SPEC_CONFIG settings."""
    return _canonical_sha256(PIPELINE_SPEC_CONFIG)


def _normalize_external_cohorts_spec(
    external_cohorts: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    if external_cohorts is None:
        return None
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(external_cohorts.keys()):
        entry = external_cohorts[key]
        out[str(key)] = {
            "filename": str(entry["filename"]),
            "n_rows": int(entry["n_rows"]),
            "normalized_sha256": str(entry["normalized_sha256"]),
        }
    return out


def build_provenance_record(
    heart_csv_path: Path,
    *,
    best_c_map: dict[str, float],
    sklearn_version: str,
    model_evaluated: str = "non_invasive_11",
    external_cohorts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build reproducible provenance metadata binding metrics reports to exported models.

    Uses LF-normalized SHA-256 digests for text datasets so provenance is invariant
    across Windows CRLF and Linux LF checkouts (and independent of cache path/origin).
    """
    core: dict[str, Any] = {
        "heart_csv_sha256": sha256_text_file_normalized(heart_csv_path),
        "config_fingerprint": build_training_config_fingerprint(),
        "sklearn_version": str(sklearn_version),
        "best_c_map": {str(k): float(v) for k, v in sorted(best_c_map.items())},
        "model_evaluated": str(model_evaluated),
    }
    norm_ext = _normalize_external_cohorts_spec(external_cohorts)
    if norm_ext is not None:
        core["external_cohorts"] = norm_ext
    return {
        **core,
        "heart_csv_raw_sha256": sha256_file(heart_csv_path),
        "fingerprint": _canonical_sha256(core),
    }


def verify_provenance_match(
    found: Any,
    expected: dict[str, Any],
) -> None:
    """Raise ValueError unless evaluation provenance exists and matches the current build."""
    if not isinstance(found, dict):
        raise ValueError(
            "Evaluation report is missing a valid 'provenance' block. "
            "Re-run 'python scripts/evaluate_heart.py' to regenerate compatible metrics."
        )
    core_keys: list[str] = [
        "heart_csv_sha256",
        "config_fingerprint",
        "sklearn_version",
        "best_c_map",
        "model_evaluated",
    ]
    if "external_cohorts" in expected:
        core_keys.append("external_cohorts")

    required_keys = tuple([*core_keys, "fingerprint"])
    missing = [k for k in required_keys if k not in found]
    if missing:
        raise ValueError(
            f"Evaluation provenance is incomplete (missing keys: {missing}). "
            "Re-run 'python scripts/evaluate_heart.py'."
        )
    for key in required_keys:
        if found[key] != expected[key]:
            raise ValueError(
                f"Evaluation provenance mismatch on '{key}': "
                f"report has {found[key]!r}, expected {expected[key]!r}. "
                "Re-run 'python scripts/evaluate_heart.py' before exporting."
            )
    recomputed_fp = _canonical_sha256({k: found[k] for k in core_keys})
    if found["fingerprint"] != recomputed_fp:
        raise ValueError(
            "Evaluation provenance fingerprint is internally inconsistent "
            f"(found={found['fingerprint']!r}, expected={recomputed_fp!r})."
        )


def compute_report_content_sha256(report: dict[str, Any]) -> str:
    """Compute a canonical SHA-256 checksum over report scientific contents.

    Detects accidental edits or drift across report fields/numbers (excluding
    ``content_sha256`` itself). This check is NOT a cryptographic authenticity
    guarantee or tamper-proof signature against intentional modification.
    """
    payload = {k: v for k, v in report.items() if k != "content_sha256"}
    return _canonical_sha256(payload)


def verify_report_content_sha256(report: Any) -> None:
    """Raise ValueError if a report lacks a valid matching content_sha256 digest."""
    if not isinstance(report, dict):
        raise ValueError("Evaluation report must be a JSON object.")
    checksum = report.get("content_sha256")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError(
            "Evaluation report is missing a valid 'content_sha256' integrity checksum. "
            "Re-run 'python scripts/evaluate_heart.py'."
        )
    try:
        expected = compute_report_content_sha256(report)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Evaluation report contains non-JSON/non-finite values: {exc}") from exc
    if checksum != expected:
        raise ValueError(
            f"Evaluation report 'content_sha256' mismatch ({checksum!r} != {expected!r}); "
            "report numbers were altered without regenerating via 'python scripts/evaluate_heart.py'."
        )
