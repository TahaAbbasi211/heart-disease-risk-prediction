"""Scientific validation, calibration, collinearity, and external cohort evaluation.

Run from the project root:
    python scripts/evaluate_heart.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

from common import (  # noqa: E402
    CAT_COLS_FULL,
    CAT_COLS_NON_INVASIVE,
    NUM_COLS,
    build_preprocess,
    load_split,
)
from heart_risk.engine import HeartRiskEngine  # noqa: E402
from heart_risk.presets import (  # noqa: E402
    CLINICAL_PRESETS,
    DEFAULT_INPUTS,
    DEFAULT_LOW_MAX,
    DEFAULT_MODERATE_MAX,
)
from scripts.data_validation import (  # noqa: E402
    CORE_11_COLS,
    compute_form_coverage_audit,
    fetch_or_load_uci_cohort,
    official_external_cohorts_provenance,
    verify_cleveland_reproduction,
)
from scripts.ml_common import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    C_GRID,
    N_ECE_BINS,
    RANDOM_STATE,
    build_provenance_record,
    compute_ece_with_bins,
    compute_report_content_sha256,
    extract_mode_spec,
    make_logreg_pipeline,
    write_text_lf,
)

DATA_CSV = ROOT / "data" / "heart.csv"
RAW_CLEVELAND = ROOT / "data" / "processed.cleveland.data"
EXTERNAL_DIR = ROOT / "data" / "external"
DOCS_DIR = ROOT / "docs"
METRICS_JSON = DOCS_DIR / "evaluation_metrics.json"
REPORT_MD = DOCS_DIR / "heart_v2_evaluation_report.md"

EXTERNAL_COHORTS = [
    ("hungarian", "UCI Hungarian", "processed.hungarian.data"),
    ("switzerland", "UCI Switzerland", "processed.switzerland.data"),
    ("va", "UCI VA Long Beach", "processed.va.data"),
]
def make_rf_pipeline(cat_cols: list[str]) -> Pipeline:
    """Exact tuned RandomForest configuration from notebooks/03_modeling.ipynb."""
    return Pipeline(
        [
            ("prep", build_preprocess(cat_cols)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=5,
                    min_samples_leaf=3,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


ECE_DEFINITION = (
    "10 equal-width bins over [0.0, 1.0]: bin 0 is [0.0, 0.1] inclusive; "
    "bins 1..9 are (lo, hi]; weighted average of |observed_freq - mean_pred_prob| by bin_count / N."
)
DCA_CUTOFFS: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65)


def evaluate_test61_auto_route(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pipe_lr_full: Pipeline,
    pipe_lr_ni: Pipeline,
) -> dict[str, Any]:
    """Evaluate the real interactive mode='auto' path on held-out test_61 without silent core-11 imputation."""
    all_cols = list(NUM_COLS) + list(CAT_COLS_FULL)
    in_memory_engine = HeartRiskEngine(
        {
            "schema_version": 2,
            "format": "heart-risk-linear-formula/2",
            "positive_class": 1,
            "positive_class_label": "disease",
            "default_mode": "full_13",
            "risk_bands": {
                "low_max": float(DEFAULT_LOW_MAX),
                "moderate_max": float(DEFAULT_MODERATE_MAX),
            },
            "models": {
                "full_13": extract_mode_spec("full_13", CAT_COLS_FULL, pipe_lr_full),
                "non_invasive_11": extract_mode_spec("non_invasive_11", CAT_COLS_NON_INVASIVE, pipe_lr_ni),
            },
        }
    )

    routed_positions: list[int] = []
    routed_modes: list[str] = []
    auto_probs: list[float] = []
    y_routed: list[int] = []
    reason_counts = {
        "both_ca_and_thal_observed": 0,
        "ca_missing_only": 0,
        "thal_missing_only": 0,
        "both_ca_and_thal_missing": 0,
    }
    excluded_rows: list[int] = []
    missing_core_by_col: dict[str, int] = {c: 0 for c in CORE_11_COLS}

    for pos, (row_idx, row) in enumerate(X_test.iterrows()):
        payload: dict[str, float | None] = {
            col: (None if pd.isna(row[col]) else float(row[col])) for col in all_cols
        }
        missing_core = [c for c in CORE_11_COLS if payload.get(c) is None]
        if missing_core:
            excluded_rows.append(int(row_idx))
            for col in missing_core:
                missing_core_by_col[col] += 1
            continue

        pred = in_memory_engine.predict(payload, mode="auto", validate=True)
        routed_positions.append(pos)
        routed_modes.append(pred.mode)
        auto_probs.append(float(pred.probability))
        y_routed.append(int(y_test.iloc[pos]))

        ca_miss = payload["ca"] is None
        thal_miss = payload["thal"] is None
        if not ca_miss and not thal_miss:
            reason_counts["both_ca_and_thal_observed"] += 1
        elif ca_miss and thal_miss:
            reason_counts["both_ca_and_thal_missing"] += 1
        elif ca_miss:
            reason_counts["ca_missing_only"] += 1
        else:
            reason_counts["thal_missing_only"] += 1

    n_total = int(len(X_test))
    n_routed = int(len(routed_positions))
    n_excluded = int(len(excluded_rows))
    y_routed_arr = np.asarray(y_routed, dtype=int)
    p_auto_arr = np.asarray(auto_probs, dtype=float)
    eval_auto = evaluate_predictions(y_routed_arr, p_auto_arr, run_bootstrap=n_routed >= 10)

    stratified_comparison: dict[str, Any] = {}
    if n_routed > 0:
        X_routed = X_test.iloc[routed_positions]
        p_full_all = pipe_lr_full.predict_proba(X_routed)[:, 1]
        p_ni_all = pipe_lr_ni.predict_proba(X_routed)[:, 1]
        modes_arr = np.asarray(routed_modes)
        subsets = [
            ("invasive_observed", modes_arr == "full_13"),
            ("invasive_missing", modes_arr == "non_invasive_11"),
            ("all_routed", np.ones(n_routed, dtype=bool)),
        ]
        for sname, mask in subsets:
            n_sub = int(mask.sum())
            y_sub = y_routed_arr[mask]
            run_boot = n_sub >= 10
            stratified_comparison[sname] = {
                "n": n_sub,
                "auto_route": evaluate_predictions(y_sub, p_auto_arr[mask], run_bootstrap=run_boot),
                "standalone_full_13_pipeline": evaluate_predictions(
                    y_sub, p_full_all[mask], run_bootstrap=run_boot
                ),
                "standalone_non_invasive_11_pipeline": evaluate_predictions(
                    y_sub, p_ni_all[mask], run_bootstrap=run_boot
                ),
            }

    return {
        "n_total": n_total,
        "n_routed": n_routed,
        "n_excluded_missing_core_11": n_excluded,
        "coverage_pct": float(100.0 * n_routed / n_total) if n_total > 0 else None,
        "excluded_row_indices": excluded_rows,
        "missing_core_11_by_col": missing_core_by_col,
        "route_counts": {
            "full_13": int(sum(1 for m in routed_modes if m == "full_13")),
            "non_invasive_11": int(sum(1 for m in routed_modes if m == "non_invasive_11")),
        },
        "route_reasons": reason_counts,
        "evaluation": eval_auto,
        "stratified_comparison": stratified_comparison,
        "interpretation_note": (
            "Interactive mode='auto' routing sanity check on held-out records using pipelines fit strictly on X_train (N=242), "
            "excluding any row missing core-11 fields rather than silently imputing them. Only a tiny minority lacks ca/thal "
            "(4/61 in test_61), so small differences vs standalone full_13 are sanity checks, not evidence of significant superiority."
        ),
    }


def wilson_ci(
    k: int,
    n: int,
    z: float = 1.959963984540054,
) -> dict[str, Any]:
    """Compute exact Wilson 95% score interval for k successes out of n trials."""
    k_i = int(k)
    n_i = int(n)
    if n_i <= 0:
        return {
            "numerator": k_i,
            "denominator": 0,
            "estimate": None,
            "ci_95": None,
            "undefined_reason": "Zero denominator (n == 0).",
        }
    p_hat = k_i / n_i
    z2 = z * z
    denom = 1.0 + z2 / n_i
    center = (p_hat + z2 / (2.0 * n_i)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n_i)) / n_i)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {
        "numerator": k_i,
        "denominator": n_i,
        "estimate": float(p_hat),
        "ci_95": [float(lo), float(hi)],
    }


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Record-level percentile bootstrap (seed=42) for ROC-AUC, AP, and Brier."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n_total = int(len(y_arr))
    base: dict[str, Any] = {
        "method": "record_level_percentile_bootstrap",
        "ci_level": 0.95,
        "seed": int(seed),
        "n_bootstrap_requested": int(n_resamples),
    }
    if n_total == 0:
        return {
            **base,
            "n_bootstrap_valid_roc_auc": 0,
            "n_bootstrap_valid_average_precision": 0,
            "n_bootstrap_valid_brier": 0,
            "roc_auc": None,
            "average_precision": None,
            "brier": None,
            "undefined_reason": "Empty cohort (n == 0).",
        }

    rng = np.random.default_rng(seed)
    source_two_class = len(np.unique(y_arr)) == 2
    auc_vals: list[float] = []
    ap_vals: list[float] = []
    brier_vals: list[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n_total, size=n_total)
        y_b = y_arr[idx]
        p_b = p_arr[idx]
        brier_vals.append(float(brier_score_loss(y_b, p_b)))
        if source_two_class and len(np.unique(y_b)) == 2:
            auc_vals.append(float(roc_auc_score(y_b, p_b)))
            ap_vals.append(float(average_precision_score(y_b, p_b)))

    def _summarize(vals: list[float], label: str) -> dict[str, Any] | None:
        if len(vals) < 100 or (label != "brier" and not source_two_class):
            return None
        arr = np.asarray(vals, dtype=float)
        return {
            "ci_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "std": float(arr.std()),
            "n_valid": int(len(arr)),
        }

    out: dict[str, Any] = {
        **base,
        "n_bootstrap_valid_roc_auc": int(len(auc_vals)),
        "n_bootstrap_valid_average_precision": int(len(ap_vals)),
        "n_bootstrap_valid_brier": int(len(brier_vals)),
        "roc_auc": _summarize(auc_vals, "roc_auc"),
        "average_precision": _summarize(ap_vals, "average_precision"),
        "brier": _summarize(brier_vals, "brier"),
    }
    if not source_two_class:
        out["undefined_reason"] = "Single-class cohort (ROC-AUC and AP bootstrap undefined)."
    elif len(auc_vals) < 100:
        out["undefined_reason"] = f"Too few two-class bootstrap resamples ({len(auc_vals)}/{n_resamples})."
    return out


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute discrimination, calibration, @0.5 Wilson intervals, and bootstrap CIs."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n_total = int(len(y_true_arr))
    if n_total == 0:
        empty_ratio = wilson_ci(0, 0)
        return {
            "n": 0,
            "n_pos": 0,
            "n_neg": 0,
            "prevalence": None,
            "mean_pred_prob": None,
            "roc_auc": None,
            "average_precision": None,
            "pr_auc": None,
            "brier": None,
            "ece_10bin": None,
            "ece_definition": ECE_DEFINITION,
            "log_loss": None,
            "recall": None,
            "precision": None,
            "f1": None,
            "accuracy": None,
            "confusion_matrix": None,
            "threshold_0_5": {
                "cutoff": 0.5,
                "sensitivity": empty_ratio,
                "specificity": empty_ratio,
                "ppv": empty_ratio,
                "npv": empty_ratio,
            },
            "bootstrap_ci": bootstrap_metric_cis(y_true_arr, y_prob_arr) if run_bootstrap else None,
            "reliability_10bin": None,
            "undefined_reasons": {
                "all": "Zero form-eligible observations after applying 11-feature completeness and input rules."
            },
        }

    n_pos = int(y_true_arr.sum())
    n_neg = n_total - n_pos
    y_pred = (y_prob_arr >= 0.5).astype(int)
    ece, reliability = compute_ece_with_bins(y_true_arr, y_prob_arr, n_bins=N_ECE_BINS)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()]

    undefined_reasons: dict[str, str] = {}
    has_two_classes = len(np.unique(y_true_arr)) == 2
    if has_two_classes:
        roc_auc: float | None = float(roc_auc_score(y_true_arr, y_prob_arr))
        avg_prec: float | None = float(average_precision_score(y_true_arr, y_prob_arr))
    else:
        reason = "Undefined on single-class subset (requires both positive and negative outcomes)."
        roc_auc = None
        avg_prec = None
        undefined_reasons["roc_auc"] = reason
        undefined_reasons["average_precision"] = reason
        undefined_reasons["pr_auc"] = f"{reason} (legacy alias for average_precision_score)."

    sens = wilson_ci(tp, tp + fn)
    spec = wilson_ci(tn, tn + fp)
    ppv = wilson_ci(tp, tp + fp)
    npv = wilson_ci(tn, tn + fn)

    recall: float | None = sens["estimate"]
    if recall is None:
        undefined_reasons["recall"] = "No positive cases (tp + fn == 0)."
    precision: float | None = ppv["estimate"]
    if precision is None:
        undefined_reasons["precision"] = "No positive predictions at 0.5 threshold (tp + fp == 0)."
    f1: float | None = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None

    out: dict[str, Any] = {
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": float(y_true_arr.mean()),
        "mean_pred_prob": float(y_prob_arr.mean()),
        "roc_auc": roc_auc,
        "average_precision": avg_prec,
        "pr_auc": avg_prec,
        "brier": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "ece_10bin": ece,
        "ece_definition": ECE_DEFINITION,
        "log_loss": float(log_loss(y_true_arr, y_prob_arr, labels=[0, 1])),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "threshold_0_5": {
            "cutoff": 0.5,
            "sensitivity": sens,
            "specificity": spec,
            "ppv": ppv,
            "npv": npv,
        },
        "bootstrap_ci": bootstrap_metric_cis(y_true_arr, y_prob_arr) if run_bootstrap else None,
        "reliability_10bin": reliability,
    }
    if undefined_reasons:
        out["undefined_reasons"] = undefined_reasons
    return out


def summarize_repeated_cv(
    pipe_factory,
    X: pd.DataFrame,
    y: pd.Series,
    cv: RepeatedStratifiedKFold,
) -> dict[str, Any]:
    """Run 10x5 Repeated Stratified CV refitting inside each fold (leakage-free)."""
    scores: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "brier": [],
        "ece_10bin": [],
        "log_loss": [],
    }
    for train_idx, val_idx in cv.split(X, y):
        pipe = pipe_factory()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        p_val = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        y_val = y.iloc[val_idx].to_numpy()
        ece_val, _ = compute_ece_with_bins(y_val, p_val, n_bins=N_ECE_BINS)
        scores["roc_auc"].append(float(roc_auc_score(y_val, p_val)))
        scores["pr_auc"].append(float(average_precision_score(y_val, p_val)))
        scores["brier"].append(float(brier_score_loss(y_val, p_val)))
        scores["ece_10bin"].append(ece_val)
        scores["log_loss"].append(float(log_loss(y_val, p_val, labels=[0, 1])))

    summary: dict[str, Any] = {
        "n_folds_total": int(len(scores["roc_auc"])),
        "fold_range_note": (
            "Empirical 2.5-97.5% dispersion across 50 overlapping CV splits; "
            "NOT an independent confidence interval for unseen populations."
        ),
    }
    for metric, vals in scores.items():
        arr = np.asarray(vals, dtype=float)
        summary[metric] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "fold_range_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    summary["average_precision"] = dict(summary["pr_auc"])
    return summary


def summarize_nested_repeated_cv(
    cat_cols: list[str],
    X: pd.DataFrame,
    y: pd.Series,
    outer_cv: RepeatedStratifiedKFold,
) -> dict[str, Any]:
    """Run nested 10x5 CV tuning C inside every outer training fold (zero leakage)."""
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "brier": [],
        "ece_10bin": [],
        "log_loss": [],
    }
    c_counts: dict[str, int] = {str(c): 0 for c in C_GRID}

    for train_idx, val_idx in outer_cv.split(X, y):
        gs = GridSearchCV(
            make_logreg_pipeline(cat_cols, 1.0),
            {"model__C": C_GRID},
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=1,
        )
        gs.fit(X.iloc[train_idx], y.iloc[train_idx])
        chosen_c = str(float(gs.best_params_["model__C"]))
        c_counts[chosen_c] = c_counts.get(chosen_c, 0) + 1

        p_val = gs.best_estimator_.predict_proba(X.iloc[val_idx])[:, 1]
        y_val = y.iloc[val_idx].to_numpy()
        ece_val, _ = compute_ece_with_bins(y_val, p_val, n_bins=N_ECE_BINS)
        scores["roc_auc"].append(float(roc_auc_score(y_val, p_val)))
        scores["pr_auc"].append(float(average_precision_score(y_val, p_val)))
        scores["brier"].append(float(brier_score_loss(y_val, p_val)))
        scores["ece_10bin"].append(ece_val)
        scores["log_loss"].append(float(log_loss(y_val, p_val, labels=[0, 1])))

    summary: dict[str, Any] = {
        "n_folds_total": int(len(scores["roc_auc"])),
        "c_grid": list(C_GRID),
        "selected_c_counts": c_counts,
        "fold_range_note": (
            "Empirical 2.5-97.5% dispersion across 50 overlapping outer CV splits; "
            "NOT an independent confidence interval for unseen populations."
        ),
    }
    for metric, vals in scores.items():
        arr = np.asarray(vals, dtype=float)
        summary[metric] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "fold_range_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    summary["average_precision"] = dict(summary["pr_auc"])
    return summary


def risk_band(p: float) -> str:
    if p < DEFAULT_LOW_MAX:
        return "low"
    if p < DEFAULT_MODERATE_MAX:
        return "moderate"
    return "high"


def _eval_custom_outer_fold(
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    X: pd.DataFrame,
    y: pd.Series,
    builder_fn,
    builder_kwargs: dict[str, Any],
    param_grid: dict[str, list[Any]],
) -> tuple[int, str, float, float, float, float, float]:
    """Run one outer fold single-process, fitting inner prep once per inner fold."""
    base_pipe = builder_fn(**builder_kwargs)
    base_prep = base_pipe.named_steps["prep"]
    base_model = base_pipe.named_steps["model"]
    candidates = list(ParameterGrid(param_grid))
    if not candidates:
        raise ValueError("param_grid must yield at least one candidate.")
    for params in candidates:
        for key in params:
            if not key.startswith("model__"):
                raise ValueError(
                    f"Pre-transformed inner CV only supports 'model__*' keys; got {key!r}."
                )

    X_outer_tr = X.iloc[train_idx]
    y_outer_tr = y.iloc[train_idx]
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    inner_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for itr, iva in inner_cv.split(X_outer_tr, y_outer_tr):
        prep_fold = clone(base_prep)
        Xt_tr = prep_fold.fit_transform(X_outer_tr.iloc[itr], y_outer_tr.iloc[itr])
        Xt_va = prep_fold.transform(X_outer_tr.iloc[iva])
        inner_folds.append(
            (
                Xt_tr,
                y_outer_tr.iloc[itr].to_numpy(),
                Xt_va,
                y_outer_tr.iloc[iva].to_numpy(),
            )
        )

    best_score = -math.inf
    best_params: dict[str, Any] = candidates[0]
    for params in candidates:
        model_params = {k[len("model__") :]: v for k, v in params.items()}
        fold_aucs: list[float] = []
        for Xt_tr, yt_tr, Xt_va, yt_va in inner_folds:
            est = clone(base_model).set_params(**model_params)
            est.fit(Xt_tr, yt_tr)
            fold_aucs.append(float(roc_auc_score(yt_va, est.predict_proba(Xt_va)[:, 1])))
        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_score:
            best_score = mean_auc
            best_params = dict(params)

    best_key = json.dumps(best_params, sort_keys=True)
    final_pipe = clone(base_pipe).set_params(**best_params)
    final_pipe.fit(X_outer_tr, y_outer_tr)
    p_val = final_pipe.predict_proba(X.iloc[val_idx])[:, 1]
    y_val = y.iloc[val_idx].to_numpy()
    ece_val, _ = compute_ece_with_bins(y_val, p_val, n_bins=N_ECE_BINS)
    return (
        fold_idx,
        best_key,
        float(roc_auc_score(y_val, p_val)),
        float(average_precision_score(y_val, p_val)),
        float(brier_score_loss(y_val, p_val)),
        float(ece_val),
        float(log_loss(y_val, p_val, labels=[0, 1])),
    )


def summarize_custom_nested_cv(
    builder_fn,
    builder_kwargs: dict[str, Any],
    param_grid: dict[str, list[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    outer_cv: RepeatedStratifiedKFold,
    *,
    method_label: str,
) -> dict[str, Any]:
    """Run leakage-free single-process pre-transformed Nested 10x5 CV (no loky)."""
    splits = list(outer_cv.split(X, y))
    with warnings.catch_warnings(record=True) as caught_warn:
        warnings.simplefilter("always", ConvergenceWarning)
        fold_results = [
            _eval_custom_outer_fold(idx, tr, va, X, y, builder_fn, builder_kwargs, param_grid)
            for idx, (tr, va) in enumerate(splits)
        ]
    n_conv_warn = int(
        sum(1 for w in caught_warn if issubclass(w.category, ConvergenceWarning))
    )

    scores: dict[str, list[float]] = {
        "roc_auc": [r[2] for r in fold_results],
        "pr_auc": [r[3] for r in fold_results],
        "brier": [r[4] for r in fold_results],
        "ece_10bin": [r[5] for r in fold_results],
        "log_loss": [r[6] for r in fold_results],
    }
    param_counts: dict[str, int] = {}
    for _, best_key, *_ in fold_results:
        param_counts[best_key] = param_counts.get(best_key, 0) + 1

    summary: dict[str, Any] = {
        "method": method_label,
        "n_folds_total": int(len(scores["roc_auc"])),
        "n_convergence_warnings": n_conv_warn,
        "param_grid": param_grid,
        "selected_param_counts": param_counts,
        "fold_range_note": (
            "Empirical 2.5-97.5% dispersion across 50 overlapping outer CV splits; "
            "NOT an independent confidence interval for unseen populations."
        ),
    }
    for metric, vals in scores.items():
        arr = np.asarray(vals, dtype=float)
        summary[metric] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "fold_range_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    summary["average_precision"] = dict(summary["pr_auc"])
    return summary


def compute_calibration_slope_and_citl(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute logistic calibration slope and Calibration-in-the-Large (CITL, slope=1) with edge guards."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n_total = int(len(y_arr))
    if n_total == 0:
        return {
            "n": 0,
            "n_pos": 0,
            "n_neg": 0,
            "observed_prevalence": None,
            "mean_pred_prob": None,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": None,
            "n_clipped_extreme_probs": 0,
            "undefined_reason": "Empty cohort (n == 0).",
        }

    if len(p_arr) != n_total:
        raise ValueError(f"y_true length ({n_total}) != y_prob length ({len(p_arr)}).")
    if not (np.all(np.isfinite(p_arr)) and np.all((p_arr >= 0.0) & (p_arr <= 1.0))):
        return {
            "n": n_total,
            "n_pos": int(y_arr.sum()),
            "n_neg": int(n_total - y_arr.sum()),
            "observed_prevalence": float(y_arr.mean()),
            "mean_pred_prob": None,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": None,
            "n_clipped_extreme_probs": 0,
            "undefined_reason": "Non-finite or out-of-[0,1] predicted probabilities.",
        }

    n_pos = int(y_arr.sum())
    n_neg = n_total - n_pos
    obs_prev = float(y_arr.mean())
    mean_pred = float(p_arr.mean())
    n_clipped = int(((p_arr <= 0.0) | (p_arr >= 1.0)).sum())
    if len(np.unique(y_arr)) < 2:
        return {
            "n": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "observed_prevalence": obs_prev,
            "mean_pred_prob": mean_pred,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": None,
            "n_clipped_extreme_probs": n_clipped,
            "undefined_reason": "Single-class cohort (calibration slope and CITL logit undefined).",
        }

    p_clip = np.clip(p_arr, 1e-12, 1.0 - 1e-12)
    z = np.log(p_clip / (1.0 - p_clip))

    def _citl_obj(alpha: float) -> float:
        return float(expit(z + alpha).mean() - obs_prev)

    lo_val, hi_val = _citl_obj(-30.0), _citl_obj(30.0)
    if math.isfinite(lo_val) and math.isfinite(hi_val) and lo_val * hi_val <= 0.0:
        citl_alpha: float | None = float(optimize.brentq(_citl_obj, -30.0, 30.0, xtol=1e-12))
    else:
        citl_alpha = None

    if float(np.ptp(p_arr)) < 1e-12 or float(np.std(z)) < 1e-12:
        return {
            "n": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "observed_prevalence": obs_prev,
            "mean_pred_prob": mean_pred,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": citl_alpha,
            "n_clipped_extreme_probs": n_clipped,
            "undefined_reason": "Constant predicted probabilities (zero logit variance; logistic calibration slope is unidentifiable).",
        }

    z_neg = z[y_arr == 0]
    z_pos = z[y_arr == 1]
    if float(z_neg.max()) < float(z_pos.min()) or float(z_pos.max()) < float(z_neg.min()):
        return {
            "n": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "observed_prevalence": obs_prev,
            "mean_pred_prob": mean_pred,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": citl_alpha,
            "n_clipped_extreme_probs": n_clipped,
            "undefined_reason": "Unidentifiable logistic calibration fit (complete separation of classes along predicted logits).",
        }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        cal_lr = LogisticRegression(penalty=None, max_iter=1000).fit(z.reshape(-1, 1), y_arr)
    has_conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    slope = float(cal_lr.coef_[0, 0])
    log_int = float(cal_lr.intercept_[0])
    if (
        has_conv_warn
        or not (math.isfinite(slope) and math.isfinite(log_int))
        or abs(slope) > 50.0
        or abs(log_int) > 50.0
    ):
        return {
            "n": n_total,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "observed_prevalence": obs_prev,
            "mean_pred_prob": mean_pred,
            "calibration_slope": None,
            "logistic_intercept": None,
            "citl_alpha_given_slope_1": citl_alpha,
            "n_clipped_extreme_probs": n_clipped,
            "undefined_reason": "Unidentifiable logistic calibration fit (complete/quasi-complete separation or non-convergence).",
        }

    return {
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "observed_prevalence": obs_prev,
        "mean_pred_prob": mean_pred,
        "calibration_slope": slope,
        "logistic_intercept": log_int,
        "citl_alpha_given_slope_1": citl_alpha,
        "n_clipped_extreme_probs": n_clipped,
    }


def evaluate_prior_odds_recalibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    train_prevalence: float,
) -> dict[str, Any]:
    """In-sample descriptive decomposition of uncalibrated vs. prior-odds vs. CITL recalibration."""
    cal = compute_calibration_slope_and_citl(y_true, y_prob)
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    meta_tags = {
        "evaluation_type": "in_sample_descriptive",
        "parameter_estimation_source": "same_cohort_target_labels_in_sample",
        "evaluation_subset": "same_cohort_in_sample",
        "is_independent_out_of_sample_validation": False,
        "exported_to_app_model": False,
        "methodology_note": (
            "Descriptive in-sample analysis only: prior-odds and CITL parameters use this same cohort's "
            "outcome labels. Reduced ECE (e.g. Switzerland 0.3044 -> 0.0286) is NOT independent validation "
            "and invariant ROC-AUC does not prove a causal explanation of between-center calibration shift."
        ),
    }
    if not (math.isfinite(float(train_prevalence)) and 0.0 < float(train_prevalence) < 1.0):
        return {
            **cal,
            **meta_tags,
            "train_prevalence": float(train_prevalence),
            "delta_logit_prior_odds": None,
            "uncalibrated": None,
            "prior_odds_recalibrated": None,
            "citl_recalibrated": None,
            "ece_reduction_by_prior_odds": None,
            "residual_citl_after_prior_shift": None,
            "undefined_reason": cal.get("undefined_reason") or "train_prevalence must be strictly in (0, 1).",
        }
    if cal["citl_alpha_given_slope_1"] is None or cal["calibration_slope"] is None:
        return {
            **cal,
            **meta_tags,
            "train_prevalence": float(train_prevalence),
            "delta_logit_prior_odds": None,
            "uncalibrated": None,
            "prior_odds_recalibrated": None,
            "citl_recalibrated": None,
            "ece_reduction_by_prior_odds": None,
            "residual_citl_after_prior_shift": None,
        }

    p_clip = np.clip(p_arr, 1e-12, 1.0 - 1e-12)
    z = np.log(p_clip / (1.0 - p_clip))
    target_prev = float(cal["observed_prevalence"])
    train_odds = float(train_prevalence) / (1.0 - float(train_prevalence))
    target_odds = target_prev / (1.0 - target_prev)
    delta_prior = float(math.log(target_odds / train_odds))
    citl_alpha = float(cal["citl_alpha_given_slope_1"])

    def _prob_summary(probs: np.ndarray) -> dict[str, float]:
        ece_val, _ = compute_ece_with_bins(y_arr, probs, n_bins=N_ECE_BINS)
        return {
            "mean_pred_prob": float(probs.mean()),
            "brier": float(brier_score_loss(y_arr, probs)),
            "ece_10bin": ece_val,
            "log_loss": float(log_loss(y_arr, probs, labels=[0, 1])),
        }

    uncal = _prob_summary(p_arr)
    prior_adj = _prob_summary(expit(z + delta_prior))
    citl_adj = _prob_summary(expit(z + citl_alpha))

    return {
        **cal,
        **meta_tags,
        "train_prevalence": float(train_prevalence),
        "delta_logit_prior_odds": delta_prior,
        "uncalibrated": uncal,
        "prior_odds_recalibrated": prior_adj,
        "citl_recalibrated": citl_adj,
        "ece_reduction_by_prior_odds": float(uncal["ece_10bin"] - prior_adj["ece_10bin"]),
        "residual_citl_after_prior_shift": float(citl_alpha - delta_prior),
    }


def evaluate_split_recalibration(
    y_calib: np.ndarray,
    p_calib: np.ndarray,
    y_eval: np.ndarray,
    p_eval: np.ndarray,
    *,
    train_prevalence: float,
) -> dict[str, Any]:
    """Fit prior-odds & CITL intercept shifts strictly on (y_calib, p_calib) and evaluate on (y_eval, p_eval)."""
    y_cal = np.asarray(y_calib, dtype=int)
    p_cal = np.asarray(p_calib, dtype=float)
    y_ev = np.asarray(y_eval, dtype=int)
    p_ev = np.asarray(p_eval, dtype=float)

    if len(y_cal) == 0 or len(y_ev) == 0:
        return {"ok": False, "undefined_reason": "Empty calibration or evaluation split."}
    if not (np.all(np.isfinite(p_cal)) and np.all((p_cal >= 0.0) & (p_cal <= 1.0))):
        return {"ok": False, "undefined_reason": "Non-finite or invalid calibration probabilities."}
    if not (np.all(np.isfinite(p_ev)) and np.all((p_ev >= 0.0) & (p_ev <= 1.0))):
        return {"ok": False, "undefined_reason": "Non-finite or invalid evaluation probabilities."}
    if len(np.unique(y_cal)) < 2:
        return {"ok": False, "undefined_reason": "Single-class calibration split (cannot estimate prevalence/CITL)."}
    if not (math.isfinite(float(train_prevalence)) and 0.0 < float(train_prevalence) < 1.0):
        return {"ok": False, "undefined_reason": "train_prevalence must be strictly in (0, 1)."}

    cal_info = compute_calibration_slope_and_citl(y_cal, p_cal)
    citl_alpha = cal_info.get("citl_alpha_given_slope_1")
    if citl_alpha is None or not math.isfinite(float(citl_alpha)):
        return {
            "ok": False,
            "undefined_reason": cal_info.get("undefined_reason") or "CITL intercept could not be solved on calibration split.",
        }

    cal_prev = float(y_cal.mean())
    train_odds = float(train_prevalence) / (1.0 - float(train_prevalence))
    cal_odds = cal_prev / (1.0 - cal_prev)
    delta_prior = float(math.log(cal_odds / train_odds))

    p_ev_clip = np.clip(p_ev, 1e-12, 1.0 - 1e-12)
    z_ev = np.log(p_ev_clip / (1.0 - p_ev_clip))
    p_prior = expit(z_ev + delta_prior)
    p_citl = expit(z_ev + float(citl_alpha))

    def _summ(probs: np.ndarray) -> dict[str, float]:
        ece_v, _ = compute_ece_with_bins(y_ev, probs, n_bins=N_ECE_BINS)
        return {
            "mean_pred_prob": float(probs.mean()),
            "brier": float(brier_score_loss(y_ev, probs)),
            "ece_10bin": ece_v,
            "log_loss": float(log_loss(y_ev, probs, labels=[0, 1])),
        }

    return {
        "ok": True,
        "n_calib": int(len(y_cal)),
        "n_eval": int(len(y_ev)),
        "calib_prevalence": cal_prev,
        "delta_logit_prior_odds": delta_prior,
        "citl_alpha_given_slope_1": float(citl_alpha),
        "eval_probs_prior_odds": p_prior.tolist(),
        "eval_probs_citl": p_citl.tolist(),
        "uncalibrated": _summ(p_ev),
        "prior_odds_recalibrated": _summ(p_prior),
        "citl_recalibrated": _summ(p_citl),
    }


def evaluate_cross_fitted_recalibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    train_prevalence: float,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Within-cohort stratified cross-fitted intercept recalibration keeping the base linear model fixed."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n_total = int(len(y_arr))
    n_pos = int(y_arr.sum()) if n_total > 0 else 0
    n_neg = n_total - n_pos
    base_meta = {
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "observed_prevalence": float(y_arr.mean()) if n_total > 0 else None,
        "train_prevalence": float(train_prevalence),
        "evaluation_type": "within_center_cross_fitted",
        "parameter_estimation_source": "target_center_training_folds_only",
        "evaluation_subset": "target_center_held_out_folds",
        "is_independent_new_center_validation": False,
        "exported_to_app_model": False,
        "methodology_note": (
            "Stratified within-center cross-fitting holds the Cleveland base model fixed and estimates "
            "prior-odds / CITL shifts strictly on each fold's calibration subset before evaluating on the "
            "held-out subset. Still NOT independent validation on a brand-new unseen center, and NEVER exported to model.json."
        ),
    }

    if n_total == 0:
        return {**base_meta, "n_folds": 0, "uncalibrated": None, "prior_odds_cross_fitted": None, "citl_cross_fitted": None, "undefined_reason": "Empty cohort (n == 0)."}
    if not (np.all(np.isfinite(p_arr)) and np.all((p_arr >= 0.0) & (p_arr <= 1.0))):
        return {**base_meta, "n_folds": 0, "uncalibrated": None, "prior_odds_cross_fitted": None, "citl_cross_fitted": None, "undefined_reason": "Non-finite or out-of-[0,1] predicted probabilities."}
    if len(np.unique(y_arr)) < 2:
        return {**base_meta, "n_folds": 0, "uncalibrated": None, "prior_odds_cross_fitted": None, "citl_cross_fitted": None, "undefined_reason": "Single-class cohort (cross-fitted recalibration undefined)."}

    k = min(int(n_splits), n_pos, n_neg)
    if k < 2:
        return {
            **base_meta,
            "n_folds": int(k),
            "uncalibrated": None,
            "prior_odds_cross_fitted": None,
            "citl_cross_fitted": None,
            "undefined_reason": f"Too few minority-class cases for >=2-fold stratified cross-fitting (n_pos={n_pos}, n_neg={n_neg}).",
        }

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(random_state))
    oof_prior = np.empty(n_total, dtype=float)
    oof_citl = np.empty(n_total, dtype=float)
    deltas_prior: list[float] = []
    alphas_citl: list[float] = []

    for tr_idx, va_idx in skf.split(np.zeros((n_total, 1)), y_arr):
        split_res = evaluate_split_recalibration(
            y_arr[tr_idx],
            p_arr[tr_idx],
            y_arr[va_idx],
            p_arr[va_idx],
            train_prevalence=train_prevalence,
        )
        if not split_res["ok"]:
            return {
                **base_meta,
                "n_folds": int(k),
                "uncalibrated": None,
                "prior_odds_cross_fitted": None,
                "citl_cross_fitted": None,
                "undefined_reason": split_res["undefined_reason"],
            }
        oof_prior[va_idx] = np.asarray(split_res["eval_probs_prior_odds"], dtype=float)
        oof_citl[va_idx] = np.asarray(split_res["eval_probs_citl"], dtype=float)
        deltas_prior.append(float(split_res["delta_logit_prior_odds"]))
        alphas_citl.append(float(split_res["citl_alpha_given_slope_1"]))

    def _prob_summary(probs: np.ndarray) -> dict[str, float]:
        ece_val, _ = compute_ece_with_bins(y_arr, probs, n_bins=N_ECE_BINS)
        return {
            "mean_pred_prob": float(probs.mean()),
            "brier": float(brier_score_loss(y_arr, probs)),
            "ece_10bin": ece_val,
            "log_loss": float(log_loss(y_arr, probs, labels=[0, 1])),
        }

    uncal = _prob_summary(p_arr)
    prior_cf = _prob_summary(oof_prior)
    citl_cf = _prob_summary(oof_citl)
    return {
        **base_meta,
        "n_folds": int(k),
        "delta_logit_prior_odds_mean": float(np.mean(deltas_prior)),
        "delta_logit_prior_odds_std": float(np.std(deltas_prior)),
        "citl_alpha_mean": float(np.mean(alphas_citl)),
        "citl_alpha_std": float(np.std(alphas_citl)),
        "uncalibrated": uncal,
        "prior_odds_cross_fitted": prior_cf,
        "citl_cross_fitted": citl_cf,
    }


def compute_threshold_dca_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cutoffs: tuple[float, ...] = DCA_CUTOFFS,
) -> dict[str, Any]:
    """Evaluate classification ratios (Wilson 95% CIs) & DCA Net Benefit across strict (0, 1) cutoffs."""
    for t in cutoffs:
        if isinstance(t, bool) or not math.isfinite(float(t)) or not (0.0 < float(t) < 1.0):
            raise ValueError(
                f"DCA threshold cutoff {t!r} must be finite and strictly inside (0.0, 1.0)."
            )

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n_total = int(len(y_arr))
    if n_total == 0:
        return {
            "n": 0,
            "n_pos": 0,
            "n_neg": 0,
            "prevalence": None,
            "single_class": None,
            "cutoffs": [],
            "undefined_reason": "Empty slice (n == 0).",
        }

    n_pos = int(y_arr.sum())
    n_neg = n_total - n_pos
    prev = float(y_arr.mean())
    single_class = len(np.unique(y_arr)) < 2
    rows: list[dict[str, Any]] = []
    for t in cutoffs:
        tf = float(t)
        y_hat = (p_arr >= tf).astype(int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_arr, y_hat, labels=[0, 1]).ravel()]
        odds = tf / (1.0 - tf)
        nb_model = float((tp / n_total) - (fp / n_total) * odds)
        nb_all = float(prev - (1.0 - prev) * odds)
        nb_none = 0.0
        nb_best_default = max(nb_all, nb_none)
        rows.append(
            {
                "threshold": tf,
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "sensitivity": wilson_ci(tp, tp + fn),
                "specificity": wilson_ci(tn, tn + fp),
                "ppv": wilson_ci(tp, tp + fp),
                "npv": wilson_ci(tn, tn + fn),
                "net_benefit_model": nb_model,
                "net_benefit_treat_all": nb_all,
                "net_benefit_treat_none": nb_none,
                "net_benefit_over_best_default": float(nb_model - nb_best_default),
            }
        )
    out: dict[str, Any] = {
        "n": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": prev,
        "single_class": single_class,
        "cutoffs": rows,
    }
    if single_class:
        out["note"] = "Single-class slice; zero-denominator classification ratios reported as N/A."
    return out


def _clean_core11_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[CORE_11_COLS].copy()
    X.loc[X["chol"] == 0, "chol"] = np.nan
    X.loc[X["trestbps"] == 0, "trestbps"] = np.nan
    y = df["target"].astype("int64")
    return X, y


def run_loco_cv_4_centers(center_frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Leave-One-Center-Out (LOCO-CV) across all 4 cleaned UCI cohorts (non_invasive_11)."""
    center_keys = ("cleveland", "hungarian", "switzerland", "va")
    if set(center_frames.keys()) != set(center_keys):
        raise ValueError(f"Expected 4 center frames {center_keys}, got {sorted(center_frames.keys())}.")

    cleaned: dict[str, tuple[pd.DataFrame, pd.Series]] = {
        k: _clean_core11_frame(df) for k, df in center_frames.items()
    }
    total_rows = sum(len(cleaned[k][0]) for k in center_keys)
    centers_out: dict[str, Any] = {}
    aucs: list[float] = []
    briers: list[float] = []
    eces: list[float] = []

    for held_key in center_keys:
        train_keys = [k for k in center_keys if k != held_key]
        assert held_key not in train_keys
        X_tr = pd.concat([cleaned[k][0] for k in train_keys], ignore_index=True)
        y_tr = pd.concat([cleaned[k][1] for k in train_keys], ignore_index=True)
        X_te, y_te = cleaned[held_key]
        assert len(X_tr) + len(X_te) == total_rows

        min_tr_class = min(int((y_tr == 0).sum()), int((y_tr == 1).sum()))
        n_cv = max(2, min(5, min_tr_class))
        inner_cv = StratifiedKFold(n_splits=n_cv, shuffle=True, random_state=RANDOM_STATE)

        gs = GridSearchCV(
            make_logreg_pipeline(CAT_COLS_NON_INVASIVE, 1.0),
            {"model__C": C_GRID},
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=1,
        ).fit(X_tr, y_tr)
        best_c = float(gs.best_params_["model__C"])
        p_te = gs.best_estimator_.predict_proba(X_te)[:, 1]
        y_te_arr = y_te.to_numpy(dtype=int)

        eval_res = evaluate_predictions(y_te_arr, p_te, run_bootstrap=True)
        recal = evaluate_prior_odds_recalibration(
            y_te_arr, p_te, train_prevalence=float(y_tr.mean())
        )
        centers_out[held_key] = {
            "held_out_center": held_key,
            "train_centers": train_keys,
            "n_train": int(len(X_tr)),
            "zero_overlap_verified": True,
            "train_prevalence": float(y_tr.mean()),
            "selected_c": best_c,
            "evaluation": eval_res,
            "recalibration": recal,
        }
        if eval_res["roc_auc"] is not None:
            aucs.append(float(eval_res["roc_auc"]))
        if eval_res["brier"] is not None:
            briers.append(float(eval_res["brier"]))
        if eval_res["ece_10bin"] is not None:
            eces.append(float(eval_res["ece_10bin"]))

    return {
        "model_spec": "non_invasive_11 (cleaned: chol/trestbps == 0 -> NaN)",
        "c_grid": list(C_GRID),
        "centers": centers_out,
        "summary_across_4_centers": {
            "mean_roc_auc": float(np.mean(aucs)) if aucs else None,
            "std_roc_auc": float(np.std(aucs)) if aucs else None,
            "min_roc_auc": float(np.min(aucs)) if aucs else None,
            "max_roc_auc": float(np.max(aucs)) if aucs else None,
            "mean_brier": float(np.mean(briers)) if briers else None,
            "mean_ece_10bin": float(np.mean(eces)) if eces else None,
            "switzerland_n_neg": int(centers_out["switzerland"]["evaluation"]["n_neg"]),
            "heterogeneity_note": (
                "Held-out centers span wide baseline prevalence and small minority counts (e.g. Switzerland has only "
                f"{centers_out['switzerland']['evaluation']['n_neg']} negative patients); "
                "cross-center averages summarize dispersion rather than a homogeneous population."
            ),
        },
    }


def _make_imputation_pipeline(cat_cols: list[str], strategy: str, c: float = 1.0) -> Pipeline:
    if strategy == "simple_median_mode":
        return make_logreg_pipeline(cat_cols, c)
    if strategy == "simple_with_missing_indicator":
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        prep = ColumnTransformer(
            [("num", num_pipe, list(NUM_COLS)), ("cat", cat_pipe, list(cat_cols))]
        )
        return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000, C=float(c)))])
    if strategy == "iterative_numeric":
        num_pipe = Pipeline(
            [
                (
                    "imputer",
                    IterativeImputer(
                        random_state=RANDOM_STATE,
                        max_iter=15,
                        initial_strategy="median",
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        prep = ColumnTransformer(
            [("num", num_pipe, list(NUM_COLS)), ("cat", cat_pipe, list(cat_cols))]
        )
        return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000, C=float(c)))])
    raise ValueError(f"Unknown imputation strategy: {strategy!r}")


def evaluate_imputation_sensitivity(
    X_all: pd.DataFrame,
    y_all: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    all_4_centers: dict[str, pd.DataFrame],
    cohort_frames: dict[str, pd.DataFrame],
    outer_cv: RepeatedStratifiedKFold,
    nested_l2_baseline: dict[str, Any],
) -> dict[str, Any]:
    """Compare simple, indicator-augmented, and IterativeImputer across internal, external & LOCO."""
    strategies = (
        ("simple_median_mode", "Simple Median/Mode (production baseline)"),
        ("simple_with_missing_indicator", "Simple Median/Mode + Missingness Indicator"),
        ("iterative_numeric", "IterativeImputer (numeric vitals) + Mode Categorical"),
    )
    # 1. Cleveland Nested 10x5 CV (only full_13 has ca/thal missingness: 6/303 rows)
    full13_simple = {**nested_l2_baseline["logreg_full_13"], "method": strategies[0][1]}
    full13_ind = summarize_custom_nested_cv(
        _make_imputation_pipeline,
        {"cat_cols": CAT_COLS_FULL, "strategy": "simple_with_missing_indicator"},
        {"model__C": C_GRID},
        X_all,
        y_all,
        outer_cv,
        method_label=strategies[1][1],
    )
    ni11_simple = {**nested_l2_baseline["logreg_non_invasive_11"], "method": strategies[0][1]}

    internal_nested = {
        "full_13": {
            "simple_median_mode": full13_simple,
            "simple_with_missing_indicator": full13_ind,
            "note": (
                "Cleveland numeric columns have 0/303 missing values (only ca has 4 and thal has 2 missing); "
                "thus iterative_numeric on Cleveland full_13 produces zero imputation difference vs. simple_median_mode."
            ),
        },
        "non_invasive_11": {
            "simple_median_mode": ni11_simple,
            "note": "Cleveland has 0/303 missing entries across all 11 non-invasive features; all 3 strategies coincide on Cleveland.",
        },
    }

    # 2. Cleveland X_train (242) fitted -> external cleaned cohorts (genuine numeric/cat missingness)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pooled_ext = pd.concat(
        [cohort_frames[k] for k in ("hungarian", "switzerland", "va")],
        ignore_index=True,
    )
    ext_eval_frames = {**cohort_frames, "pooled_external": pooled_ext}
    external_cleaned: dict[str, dict[str, Any]] = {}
    for strat_key, strat_label in strategies:
        gs = GridSearchCV(
            _make_imputation_pipeline(CAT_COLS_NON_INVASIVE, strat_key, 1.0),
            {"model__C": C_GRID},
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=1,
        ).fit(X_train[CORE_11_COLS], y_train)
        fitted = gs.best_estimator_
        cohorts_out: dict[str, Any] = {"selected_c": float(gs.best_params_["model__C"]), "method": strat_label}
        for ckey, cframe in ext_eval_frames.items():
            X_cln, y_cln = _clean_core11_frame(cframe)
            p_ext = fitted.predict_proba(X_cln)[:, 1]
            ev = evaluate_predictions(y_cln.to_numpy(dtype=int), p_ext, run_bootstrap=False)
            cohorts_out[ckey] = {
                "n": ev["n"],
                "roc_auc": ev["roc_auc"],
                "brier": ev["brier"],
                "ece_10bin": ev["ece_10bin"],
                "mean_pred_prob": ev["mean_pred_prob"],
            }
        external_cleaned[strat_key] = cohorts_out

    # 3. 4-center LOCO-CV imputation comparison (multi-center train sets have genuine missingness)
    cleaned_4 = {k: _clean_core11_frame(df) for k, df in all_4_centers.items()}
    loco_imputation: dict[str, Any] = {}
    for strat_key, strat_label in strategies:
        per_center: dict[str, Any] = {}
        aucs: list[float] = []
        briers: list[float] = []
        eces: list[float] = []
        for held_key in ("cleveland", "hungarian", "switzerland", "va"):
            train_keys = [k for k in ("cleveland", "hungarian", "switzerland", "va") if k != held_key]
            X_tr = pd.concat([cleaned_4[k][0] for k in train_keys], ignore_index=True)
            y_tr = pd.concat([cleaned_4[k][1] for k in train_keys], ignore_index=True)
            X_te, y_te = cleaned_4[held_key]
            gs = GridSearchCV(
                _make_imputation_pipeline(CAT_COLS_NON_INVASIVE, strat_key, 1.0),
                {"model__C": C_GRID},
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=1,
            ).fit(X_tr, y_tr)
            p_te = gs.best_estimator_.predict_proba(X_te)[:, 1]
            ev = evaluate_predictions(y_te.to_numpy(dtype=int), p_te, run_bootstrap=False)
            per_center[held_key] = {
                "selected_c": float(gs.best_params_["model__C"]),
                "roc_auc": ev["roc_auc"],
                "brier": ev["brier"],
                "ece_10bin": ev["ece_10bin"],
            }
            if ev["roc_auc"] is not None:
                aucs.append(float(ev["roc_auc"]))
            if ev["brier"] is not None:
                briers.append(float(ev["brier"]))
            if ev["ece_10bin"] is not None:
                eces.append(float(ev["ece_10bin"]))
        loco_imputation[strat_key] = {
            "method": strat_label,
            "centers": per_center,
            "mean_roc_auc": float(np.mean(aucs)) if aucs else None,
            "mean_brier": float(np.mean(briers)) if briers else None,
            "mean_ece_10bin": float(np.mean(eces)) if eces else None,
        }

    return {
        "note": (
            "Cleveland has missingness only in ca/thal (4 and 2 rows); numeric vitals/labs are complete in Cleveland "
            "but heavily missing after zero-cleaning in external hospitals (chol=0: 100% Switzerland, 24.5% VA) and in multi-center LOCO-CV."
        ),
        "internal_nested_10x5_cleveland": internal_nested,
        "external_cleaned_fit_cleveland_train_242": external_cleaned,
        "loco_4_centers": loco_imputation,
    }


def _make_spline_logreg_pipeline(cat_cols: list[str], c: float = 1.0) -> Pipeline:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    prep = ColumnTransformer(
        [("num", num_pipe, list(NUM_COLS)), ("cat", cat_pipe, list(cat_cols))]
    )
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000, C=float(c)))])


def _make_elasticnet_logreg_pipeline(
    cat_cols: list[str], c: float = 1.0, l1_ratio: float = 0.5
) -> Pipeline:
    return Pipeline(
        [
            ("prep", build_preprocess(cat_cols)),
            (
                "model",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=2500,
                    tol=2e-3,
                    C=float(c),
                    l1_ratio=float(l1_ratio),
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def run_model_complexity_benchmark(
    X_all: pd.DataFrame,
    y_all: pd.Series,
    outer_cv: RepeatedStratifiedKFold,
    nested_l2_baseline: dict[str, Any],
) -> dict[str, Any]:
    """Compare L2 linear LogReg vs quadratic spline LogReg vs ElasticNet LogReg inside Nested 10x5 CV."""
    results: dict[str, Any] = {}
    for mode_key, eval_key, cat_cols in (
        ("full_13", "logreg_full_13", CAT_COLS_FULL),
        ("non_invasive_11", "logreg_non_invasive_11", CAT_COLS_NON_INVASIVE),
    ):
        spline_res = summarize_custom_nested_cv(
            _make_spline_logreg_pipeline,
            {"cat_cols": cat_cols},
            {"model__C": C_GRID},
            X_all,
            y_all,
            outer_cv,
            method_label="SplineTransformer(n_knots=4, degree=2) + LogisticRegression(L2)",
        )
        enet_res = summarize_custom_nested_cv(
            _make_elasticnet_logreg_pipeline,
            {"cat_cols": cat_cols},
            {"model__C": [0.1, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
            X_all,
            y_all,
            outer_cv,
            method_label="LogisticRegression(penalty='elasticnet', solver='saga')",
        )
        results[mode_key] = {
            "logreg_l2_linear": nested_l2_baseline[eval_key],
            "spline_logreg": spline_res,
            "elasticnet_logreg": enet_res,
        }
    return results


def evaluate_external_cohort_frame(
    pipe_lr_ni: Pipeline,
    df_ext: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all three Stage 5 external reports (raw, cleaned, form_eligible_11) on one cohort."""
    eligible_mask, X_clean_11, coverage = compute_form_coverage_audit(df_ext)
    y_ext = df_ext["target"].to_numpy(dtype=int)

    X_raw_11 = df_ext[CORE_11_COLS]
    p_raw = pipe_lr_ni.predict_proba(X_raw_11)[:, 1]
    p_clean = pipe_lr_ni.predict_proba(X_clean_11)[:, 1]
    if bool(eligible_mask.any()):
        p_elig = pipe_lr_ni.predict_proba(X_clean_11.loc[eligible_mask])[:, 1]
        y_elig = y_ext[eligible_mask.to_numpy()]
    else:
        p_elig = np.array([], dtype=float)
        y_elig = np.array([], dtype=int)

    results = {
        "raw": evaluate_predictions(y_ext, p_raw),
        "impossible_zeros_as_nan": evaluate_predictions(y_ext, p_clean),
        "form_eligible_11": evaluate_predictions(y_elig, p_elig),
    }
    return coverage, results


def analyze_collinearity(
    df_full: pd.DataFrame,
    pipe_full: Pipeline,
    pipe_ni: Pipeline,
) -> dict[str, Any]:
    """Explain negative partial coefficients (age, fbs) and referral bias (cp=4)."""
    prep_full = pipe_full.named_steps["prep"]
    lr_full = pipe_full.named_steps["model"]
    feat_full = [str(f) for f in prep_full.get_feature_names_out()]
    coef_full = {name: float(val) for name, val in zip(feat_full, np.ravel(lr_full.coef_))}

    prep_ni = pipe_ni.named_steps["prep"]
    lr_ni = pipe_ni.named_steps["model"]
    feat_ni = [str(f) for f in prep_ni.get_feature_names_out()]
    coef_ni = {name: float(val) for name, val in zip(feat_ni, np.ravel(lr_ni.coef_))}

    # Univariate standardized logistic regression for age on training split
    X_train, _, y_train, _ = load_split(str(DATA_CSV))
    age_mean = float(X_train["age"].mean())
    age_std = float(X_train["age"].std(ddof=0))
    age_z_train = ((X_train["age"] - age_mean) / age_std).to_numpy().reshape(-1, 1)
    uni_age_lr = LogisticRegression(max_iter=1000, C=1.0).fit(age_z_train, y_train)
    uni_age_coef = float(uni_age_lr.coef_[0, 0])

    r_age_target, p_age_target = stats.pearsonr(df_full["age"], df_full["target"])
    rho_age_target, _ = stats.spearmanr(df_full["age"], df_full["target"])
    corr_with_age = {}
    for col in ["ca", "thalach", "trestbps", "oldpeak", "chol"]:
        sub = df_full[["age", col]].dropna()
        r_val, p_val = stats.pearsonr(sub["age"], sub[col])
        corr_with_age[col] = {"pearson_r": float(r_val), "p_value": float(p_val), "n": int(len(sub))}

    # Age correlation with thal defect (thal in {6,7})
    sub_thal = df_full[["age", "thal"]].dropna()
    thal_abnormal = (sub_thal["thal"] != 3.0).astype(int)
    r_age_thal, p_age_thal = stats.pearsonr(sub_thal["age"], thal_abnormal)
    corr_with_age["thal_abnormal"] = {
        "pearson_r": float(r_age_thal),
        "p_value": float(p_age_thal),
        "n": int(len(sub_thal)),
    }

    # fbs breakdown across Cleveland N=303
    fbs_groups = {}
    for val, grp in df_full.groupby("fbs"):
        fbs_groups[str(int(val))] = {
            "n": int(len(grp)),
            "n_pos": int(grp["target"].sum()),
            "prevalence": float(grp["target"].mean()),
        }
    ct_fbs = pd.crosstab(df_full["fbs"], df_full["target"])
    fbs_or, fbs_fisher_p = stats.fisher_exact(ct_fbs.to_numpy())

    # cp breakdown across Cleveland N=303
    cp_labels = {
        1: "Typical angina",
        2: "Atypical angina",
        3: "Non-anginal pain",
        4: "Asymptomatic",
    }
    cp_groups = []
    for val, grp in df_full.groupby("cp"):
        iv = int(val)
        cp_groups.append(
            {
                "cp_code": iv,
                "label": cp_labels[iv],
                "n": int(len(grp)),
                "n_pos": int(grp["target"].sum()),
                "prevalence": float(grp["target"].mean()),
                "coef_full_13": coef_full[f"cat__cp_{float(iv)}"],
                "coef_non_invasive_11": coef_ni[f"cat__cp_{float(iv)}"],
            }
        )

    return {
        "coefficients_full_13": coef_full,
        "intercept_full_13": float(lr_full.intercept_[0]),
        "coefficients_non_invasive_11": coef_ni,
        "intercept_non_invasive_11": float(lr_ni.intercept_[0]),
        "age_analysis": {
            "full_13_multivariable_coef": coef_full["num__age"],
            "non_invasive_11_multivariable_coef": coef_ni["num__age"],
            "univariate_standardized_coef_train": uni_age_coef,
            "pearson_r_with_target_all": float(r_age_target),
            "pearson_p_with_target_all": float(p_age_target),
            "spearman_rho_with_target_all": float(rho_age_target),
            "age_covariate_correlations": corr_with_age,
        },
        "fbs_analysis": {
            "full_13_coef_fbs_0": coef_full["cat__fbs_0.0"],
            "full_13_coef_fbs_1": coef_full["cat__fbs_1.0"],
            "non_invasive_11_coef_fbs_1": coef_ni["cat__fbs_1.0"],
            "groups_all": fbs_groups,
            "univariate_odds_ratio_all": float(fbs_or),
            "fisher_exact_p_all": float(fbs_fisher_p),
        },
        "cp_referral_bias": cp_groups,
    }


def analyze_split_brain_and_imputation(
    df_full: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pipe_lr_full: Pipeline,
    pipe_lr_ni: Pipeline,
    pipe_rf: Pipeline,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Quantify RF vs LogReg split-brain and ca/thal mode-imputation trap."""
    X_all = df_full.drop(columns="target")

    # --- 1. Split-Brain (RF vs LogReg full_13) ---
    p_lr_test = pipe_lr_full.predict_proba(X_test)[:, 1]
    p_rf_test = pipe_rf.predict_proba(X_test)[:, 1]
    diff_test = np.abs(p_rf_test - p_lr_test)

    p_lr_all = pipe_lr_full.predict_proba(X_all)[:, 1]
    p_rf_all = pipe_rf.predict_proba(X_all)[:, 1]
    diff_all = np.abs(p_rf_all - p_lr_all)

    band_flips_test = int(sum(risk_band(float(a)) != risk_band(float(b)) for a, b in zip(p_lr_test, p_rf_test)))
    class_flips_test = int(((p_lr_test >= 0.5) != (p_rf_test >= 0.5)).sum())
    band_flips_all = int(sum(risk_band(float(a)) != risk_band(float(b)) for a, b in zip(p_lr_all, p_rf_all)))
    class_flips_all = int(((p_lr_all >= 0.5) != (p_rf_all >= 0.5)).sum())

    top_idx = np.argsort(-diff_test)[:5]
    top_examples = []
    for pos in top_idx:
        row_idx = int(X_test.index[pos])
        top_examples.append(
            {
                "row_index": row_idx,
                "y_true": int(y_test.iloc[pos]),
                "p_logreg": float(p_lr_test[pos]),
                "p_rf": float(p_rf_test[pos]),
                "abs_diff": float(diff_test[pos]),
                "band_logreg": risk_band(float(p_lr_test[pos])),
                "band_rf": risk_band(float(p_rf_test[pos])),
            }
        )

    default_df = pd.DataFrame([DEFAULT_INPUTS]).astype(float)
    split_brain = {
        "test_61": {
            "mean_abs_diff": float(diff_test.mean()),
            "median_abs_diff": float(np.median(diff_test)),
            "max_abs_diff": float(diff_test.max()),
            "class_flips_at_0_5": class_flips_test,
            "risk_band_flips": band_flips_test,
            "top_discrepancy_patients": top_examples,
        },
        "all_303": {
            "mean_abs_diff": float(diff_all.mean()),
            "median_abs_diff": float(np.median(diff_all)),
            "max_abs_diff": float(diff_all.max()),
            "class_flips_at_0_5": class_flips_all,
            "risk_band_flips": band_flips_all,
        },
        "default_patient_male_55": {
            "p_logreg_full_13": float(pipe_lr_full.predict_proba(default_df)[0, 1]),
            "p_rf_full_13": float(pipe_rf.predict_proba(default_df)[0, 1]),
        },
    }

    # --- 2. Mode-imputation false-reassurance trap ---
    prep = pipe_lr_full.named_steps["prep"]
    lr = pipe_lr_full.named_steps["model"]
    feat_names = [str(f) for f in prep.get_feature_names_out()]
    coefs = {n: float(w) for n, w in zip(feat_names, np.ravel(lr.coef_))}

    ca_mode_coef = coefs["cat__ca_0.0"]
    thal_mode_coef = coefs["cat__thal_3.0"]
    combined_shift = ca_mode_coef + thal_mode_coef

    X_test_masked = X_test.copy()
    X_test_masked["ca"] = np.nan
    X_test_masked["thal"] = np.nan

    pos_mask = y_test.to_numpy() == 1
    p_true_full = pipe_lr_full.predict_proba(X_test)[:, 1]
    p_naive_imputed = pipe_lr_full.predict_proba(X_test_masked)[:, 1]
    p_safe_ni = pipe_lr_ni.predict_proba(X_test_masked)[:, 1]

    # Compare full_13 with ca/thal=None vs non_invasive_11 on symptomatic preset
    hi_ni = pd.DataFrame(
        [{k: (np.nan if v is None else float(v)) for k, v in CLINICAL_PRESETS["high_risk_non_invasive"]["inputs"].items()}]
    )
    hi_full = pd.DataFrame(
        [{k: (np.nan if v is None else float(v)) for k, v in CLINICAL_PRESETS["high_risk_full"]["inputs"].items()}]
    )

    imputation_trap = {
        "coef_cat__ca_0_0": ca_mode_coef,
        "coef_cat__thal_3_0": thal_mode_coef,
        "combined_healthy_mode_log_odds_shift": combined_shift,
        "combined_odds_multiplier": float(math.exp(combined_shift)),
        "test_61_positives_with_ca_thal_masked": {
            "n_positives": int(pos_mask.sum()),
            "true_full_13_recall": float((p_true_full[pos_mask] >= 0.5).mean()),
            "true_full_13_fn": int((p_true_full[pos_mask] < 0.5).sum()),
            "true_full_13_mean_prob": float(p_true_full[pos_mask].mean()),
            "naive_mode_imputed_full_13_recall": float((p_naive_imputed[pos_mask] >= 0.5).mean()),
            "naive_mode_imputed_full_13_fn": int((p_naive_imputed[pos_mask] < 0.5).sum()),
            "naive_mode_imputed_full_13_mean_prob": float(p_naive_imputed[pos_mask].mean()),
            "safe_non_invasive_11_recall": float((p_safe_ni[pos_mask] >= 0.5).mean()),
            "safe_non_invasive_11_fn": int((p_safe_ni[pos_mask] < 0.5).sum()),
            "safe_non_invasive_11_mean_prob": float(p_safe_ni[pos_mask].mean()),
        },
        "symptomatic_patient_example": {
            "p_naive_mode_imputed_full_13": float(pipe_lr_full.predict_proba(hi_ni)[0, 1]),
            "p_safe_non_invasive_11": float(pipe_lr_ni.predict_proba(hi_ni)[0, 1]),
            "p_full_13_with_ca2_thal7": float(pipe_lr_full.predict_proba(hi_full)[0, 1]),
        },
    }

    return split_brain, imputation_trap


def render_markdown_report(metrics: dict[str, Any]) -> str:
    """Format docs/heart_v2_evaluation_report.md directly from computed metrics."""
    lines: list[str] = []
    add = lines.append

    def _f4(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.4f}"

    def _f3(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.3f}"

    def _fpct1(val: float | None) -> str:
        return "N/A" if val is None else f"{val:.1%}"

    def _fmt_boot(val: float | None, boot_block: dict[str, Any] | None) -> str:
        if val is None:
            return "N/A"
        if not boot_block or not boot_block.get("ci_95"):
            return f"{val:.4f} (CI N/A)"
        lo, hi = boot_block["ci_95"]
        return f"{val:.4f} `[{lo:.3f}, {hi:.3f}]`"

    def _fmt_wilson(ratio: dict[str, Any]) -> str:
        if ratio["estimate"] is None or ratio["ci_95"] is None:
            return f"N/A (`{ratio['numerator']}/{ratio['denominator']}`)"
        lo, hi = ratio["ci_95"]
        return (
            f"{ratio['estimate']:.3f} (`{ratio['numerator']}/{ratio['denominator']}`) "
            f"`[{lo:.3f}, {hi:.3f}]`"
        )

    add("# Heart Disease Risk Prediction v2 — Scientific Evaluation & External Validation Report")
    add("")
    add(
        "> **Educational / Research Scope:** This model estimates the probability of a **concurrent UCI angiographic heart-disease label (`num > 0`) at evaluation time** in referred clinical cohorts. "
        "It contains **no follow-up time horizon** for predicting incident disease years in the future, provides **no treatment recommendations**, and carries **no clinical safety or accuracy guarantee**."
    )
    add("")
    ds = metrics["dataset"]
    add("## 0. Scope, Feature Availability & Evaluation Design")
    add("")
    add(
        "- **Outcome definition (cross-sectional):** Both `full_13` and `non_invasive_11` model the concurrent Cleveland binary label (`num > 0` on cardiac catheterization at workup), not prospective longitudinal incidence.\n"
        "- **Predictor availability (`non_invasive_11` still uses exercise stress testing):** `non_invasive_11` omits only coronary fluoroscopy (`ca`) and thallium scintigraphy (`thal`). "
        "It **still requires exercise-stress & ECG measurements** (`thalach`, `exang`, `oldpeak`, `slope`, `restecg`), so its availability outside a stress-testing clinic depends on whether stress/ECG workup has already been performed.\n"
        "- **Fit vs. Resampling vs. Hold-Out Separation:** Exported production model weights are fitted **strictly on `X_train` (`N=242`)** using hyperparameters tuned inside `X_train` (`5`-fold CV). "
        "Repeated & Nested `10×5` CV resampling protocols evaluate stability across all **`N=303`** Cleveland rows, whereas `test_61` (`N=61`) and the three external UCI cohorts are strictly evaluation-only (never used to choose `C`, thresholds, or calibrators).\n"
        f"- **Exact Metric Definitions:** `AP` denotes `sklearn.metrics.average_precision_score` (retained as JSON key `average_precision`, with legacy alias `pr_auc`). "
        f"`10-Bin ECE` uses `{ECE_DEFINITION}`"
    )
    cle_a = ds.get("cleveland_raw_audit")
    if cle_a:
        add(
            f"- **`processed.cleveland.data` -> `data/heart.csv` Integrity:** `{cle_a['n_rows']}` rows, `{cle_a['n_raw_cols']}` raw columns, "
            f"`{cle_a['duplicate_row_count']}` duplicate rows, `num` missing = `{cle_a['num_missing_count']}`, "
            f"`num` counts = `{cle_a['num_value_counts']}`, exact CSV reproduction diff = `{cle_a['max_abs_diff_vs_heart_csv']:.1e}` "
            f"(`SHA-256: {cle_a['heart_csv_sha256'][:12]}...`)."
        )
    add("")

    add("## 1. Training Hyperparameter Selection (Cleveland `X_train`, N=242)")
    add("")
    add("Regularization strength `C` for final exported weights was selected strictly inside the stratified 80% training split (`N=242`, `random_state=42`) using 5-fold stratified CV (`ROC-AUC`) over `C in [0.01, 0.1, 1.0, 10.0]` before touching `test_61` (`N=61`):")
    add("")
    add("| Mode | Input Features | Output Features | Selected `C` | 5-Fold Train CV ROC-AUC |")
    add("|---|---|---|---|---|")
    for mode_key, label in [("full_13", "Full Clinical (`full_13`)"), ("non_invasive_11", "Non-Invasive (`non_invasive_11`)")]:
        g = metrics["grid_search_train_242"][mode_key]
        add(
            f"| {label} | {g['n_input_features']} | {g['n_output_features']} | "
            f"`{g['best_c']}` | `{g['best_cv_auc_mean']:.4f} ± {g['best_cv_auc_std']:.4f}` |"
        )
    add("")

    add("## 2. Internal Cleveland Validation (`N=303`): Primary Nested `10×5` CV vs Fixed-`C` `10×5` CV")
    add("")
    add(
        "**Primary Internal Generalization Benchmark — Nested `10×5` Repeated Stratified CV:** Inside every one of the `50` outer training splits (`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`), "
        "preprocessing (`median`/`mode` imputation, scaling, one-hot encoding) and inner 5-fold `GridSearchCV` selection of `C` were refitted independently without touching the outer held-out fold.\n\n"
        "> **Interpretation Note on 50-Fold Intervals:** Brackets `[2.5%, 97.5%]` report empirical **fold dispersion** across 50 overlapping splits on `N=303`, **not** an independent confidence interval around population performance."
    )
    add("")
    ncv = metrics["nested_cv_10x5_all_303"]
    cv_rep = metrics["repeated_cv_10x5_all_303"]

    def _fmt_cv(block: dict[str, Any], metric_name: str) -> str:
        d = block.get(metric_name)
        if not isinstance(d, dict) or d.get("mean") is None:
            return "N/A"
        rng = d.get("fold_range_95") or [None, None]
        return f"{_f3(d['mean'])} ± {_f3(d['std'])} [{_f3(rng[0])}, {_f3(rng[1])}]"

    add("### 2a. Nested `10×5` CV (Primary Internal Comparison)")
    add("")
    add("| Model (Inner `C` Tuned) | Selected `C` Counts | ROC-AUC (Mean ± SD [50-fold range]) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |")
    add("|---|---|---|---|---|---|---|")
    for key, label in [
        ("logreg_full_13", "Logistic Regression (`full_13`)"),
        ("logreg_non_invasive_11", "Logistic Regression (`non_invasive_11`)"),
    ]:
        m = ncv[key]
        add(
            f"| {label} | `{m['selected_c_counts']}` | {_fmt_cv(m, 'roc_auc')} | {_fmt_cv(m, 'average_precision')} | "
            f"{_fmt_cv(m, 'brier')} | {_fmt_cv(m, 'ece_10bin')} | {_fmt_cv(m, 'log_loss')} |"
        )
    add("")

    add("### 2b. Fixed-`C` `10×5` CV Comparison (`C` Selected on `X_train` 242, Benchmark Including RF)")
    add("")
    add("| Model | ROC-AUC (Mean ± SD [50-fold range]) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |")
    add("|---|---|---|---|---|---|")
    for key, label in [
        ("logreg_full_13", "Logistic Regression (`full_13`, C=1.0)"),
        ("rf_full_13", "Random Forest (`full_13`, tuned benchmark)"),
        ("logreg_non_invasive_11", "Logistic Regression (`non_invasive_11`, C=0.1)"),
    ]:
        m = cv_rep[key]
        add(
            f"| {label} | {_fmt_cv(m, 'roc_auc')} | {_fmt_cv(m, 'average_precision')} | "
            f"{_fmt_cv(m, 'brier')} | {_fmt_cv(m, 'ece_10bin')} | {_fmt_cv(m, 'log_loss')} |"
        )
    add("")

    add("## 3. Held-Out Cleveland Test Set (`test_61`, N=61) — Uncertainty & Calibration")
    add("")
    add(
        "Evaluated once using the final models fitted strictly on `X_train` (`N=242`). Record-level percentile bootstrap "
        f"(`B={BOOTSTRAP_RESAMPLES}`, `seed={BOOTSTRAP_SEED}`) quantifies finite-sample uncertainty on `N=61` alongside exact Wilson 95% score CIs at the `0.50` binary cutoff."
    )
    add("")
    t61 = metrics["test_61"]
    add("### 3a. Discrimination & Calibration (`B=2000`, `seed=42` Bootstrap 95% CI)")
    add("")
    add("| Model | Valid Resamples (AUC / Brier) | ROC-AUC [95% Boot CI] | AP (`average_precision`) [95% Boot CI] | Brier [95% Boot CI] | 10-Bin ECE | Log-Loss |")
    add("|---|---|---|---|---|---|---|")
    for key, label in [
        ("logreg_full_13", "Logistic Regression (`full_13`)"),
        ("rf_full_13", "Random Forest (`full_13`)"),
        ("logreg_non_invasive_11", "Logistic Regression (`non_invasive_11`)"),
    ]:
        r = t61[key]
        b = r.get("bootstrap_ci") or {}
        valid_s = (
            f"`{b.get('n_bootstrap_valid_roc_auc', 0)}` / `{b.get('n_bootstrap_valid_brier', 0)}`"
            if b
            else "N/A"
        )
        add(
            f"| {label} | {valid_s} | {_fmt_boot(r['roc_auc'], b.get('roc_auc'))} | "
            f"{_fmt_boot(r['average_precision'], b.get('average_precision'))} | "
            f"{_fmt_boot(r['brier'], b.get('brier'))} | {_f4(r['ece_10bin'])} | {_f4(r['log_loss'])} |"
        )
    add("")

    add("### 3b. Held-Out `test_61` Binary Threshold (`0.50`) Confusion Matrix & Wilson 95% CIs")
    add("")
    add("| Model | Confusion Matrix (`TN / FP / FN / TP`) | Sensitivity (`TP/(TP+FN)`) [Wilson 95% CI] | Specificity (`TN/(TN+FP)`) [Wilson 95% CI] | PPV (`TP/(TP+FP)`) [Wilson 95% CI] | NPV (`TN/(TN+FN)`) [Wilson 95% CI] |")
    add("|---|---|---|---|---|---|")
    for key, label in [
        ("logreg_full_13", "Logistic Regression (`full_13`)"),
        ("rf_full_13", "Random Forest (`full_13`)"),
        ("logreg_non_invasive_11", "Logistic Regression (`non_invasive_11`)"),
    ]:
        r = t61[key]
        cm = r["confusion_matrix"]
        th = r["threshold_0_5"]
        cm_s = "N/A" if cm is None else f"`{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']}`"
        add(
            f"| {label} | {cm_s} | "
            f"{_fmt_wilson(th['sensitivity'])} | {_fmt_wilson(th['specificity'])} | "
            f"{_fmt_wilson(th['ppv'])} | {_fmt_wilson(th['npv'])} |"
        )
    add("")

    add("### 3c. Held-Out `test_61` 10-Bin Reliability Table (`logreg_full_13` & `logreg_non_invasive_11`)")
    add("")
    add(f"Bin definition: `{ECE_DEFINITION}`")
    add("")
    add("| Prob Bin | Full-13 Count | Full-13 Mean Pred | Full-13 Obs Freq | Non-Inv Count | Non-Inv Mean Pred | Non-Inv Obs Freq |")
    add("|---|---|---|---|---|---|---|")
    rel_f = t61["logreg_full_13"]["reliability_10bin"] or []
    rel_n = t61["logreg_non_invasive_11"]["reliability_10bin"] or []
    for rf_row, rn_row in zip(rel_f, rel_n):
        fp_s = "-" if rf_row["mean_pred_prob"] is None else f"{rf_row['mean_pred_prob']:.3f}"
        fo_s = "-" if rf_row["observed_freq"] is None else f"{rf_row['observed_freq']:.3f}"
        np_s = "-" if rn_row["mean_pred_prob"] is None else f"{rn_row['mean_pred_prob']:.3f}"
        no_s = "-" if rn_row["observed_freq"] is None else f"{rn_row['observed_freq']:.3f}"
        add(
            f"| `{rf_row['bin']}` | {rf_row['count']} | {fp_s} | {fo_s} | "
            f"{rn_row['count']} | {np_s} | {no_s} |"
        )
    add("")

    auto_r = metrics.get("test_61_auto_route")
    if auto_r:
        ar_ev = auto_r["evaluation"]
        ar_b = ar_ev.get("bootstrap_ci") or {}
        ar_cm = ar_ev.get("confusion_matrix")
        ar_th = ar_ev.get("threshold_0_5") or {}
        rc = auto_r["route_counts"]
        rr = auto_r["route_reasons"]
        add("### 3d. Held-Out `test_61` Interactive `mode=\"auto\"` Routing Sanity Check")
        add("")
        add(
            f"- **Routing Coverage & Counts:** `{auto_r['n_routed']}/{auto_r['n_total']}` rows complete across core-11 fields "
            f"(`{auto_r['n_excluded_missing_core_11']}` excluded for missing core-11 — zero silent core-11 imputation). "
            f"Routed paths: **`{rc['full_13']}`** -> `full_13` (`both observed: {rr['both_ca_and_thal_observed']}`), "
            f"**`{rc['non_invasive_11']}`** -> `non_invasive_11` "
            f"(`ca missing only: {rr['ca_missing_only']}`, `thal missing only: {rr['thal_missing_only']}`, `both missing: {rr['both_ca_and_thal_missing']}`)."
        )
        ar_cm_s = "N/A" if ar_cm is None else f"`{ar_cm['tn']} / {ar_cm['fp']} / {ar_cm['fn']} / {ar_cm['tp']}`"
        add(
            f"- **Overall Routed Metrics (`N={ar_ev['n']}`):** "
            f"ROC-AUC = {_fmt_boot(ar_ev['roc_auc'], ar_b.get('roc_auc'))}, "
            f"AP = {_fmt_boot(ar_ev['average_precision'], ar_b.get('average_precision'))}, "
            f"Brier = {_fmt_boot(ar_ev['brier'], ar_b.get('brier'))}, "
            f"10-Bin ECE = `{_f4(ar_ev['ece_10bin'])}`, Log-Loss = `{_f4(ar_ev['log_loss'])}`, "
            f"CM (`TN/FP/FN/TP`) = {ar_cm_s}."
        )
        if ar_th:
            add(
                f"- **Threshold `@0.50` Wilson Ratios:** "
                f"Sensitivity = {_fmt_wilson(ar_th['sensitivity'])}, "
                f"Specificity = {_fmt_wilson(ar_th['specificity'])}, "
                f"PPV = {_fmt_wilson(ar_th['ppv'])}, NPV = {_fmt_wilson(ar_th['npv'])}."
            )
        sc = auto_r.get("stratified_comparison") or {}
        if sc:
            add("")
            add("| Subset | N | Auto ROC-AUC / Brier | Standalone `full_13` ROC-AUC / Brier | Standalone `non_invasive_11` ROC-AUC / Brier |")
            add("|---|---|---|---|---|")
            for sk, sl in (
                ("invasive_observed", "Both `ca` & `thal` observed"),
                ("invasive_missing", "`ca` or `thal` missing (redirected slice)"),
                ("all_routed", "All core-11-complete rows"),
            ):
                blk = sc.get(sk)
                if not blk:
                    continue
                ea = blk["auto_route"]
                ef = blk["standalone_full_13_pipeline"]
                en = blk["standalone_non_invasive_11_pipeline"]
                add(
                    f"| {sl} | {blk['n']} | `{_f4(ea['roc_auc'])}` / `{_f4(ea['brier'])}` | "
                    f"`{_f4(ef['roc_auc'])}` / `{_f4(ef['brier'])}` | `{_f4(en['roc_auc'])}` / `{_f4(en['brier'])}` |"
                )
        add("")
        add(f"> {auto_r['interpretation_note']}")
        add("")

    sb = metrics["split_brain_rf_vs_logreg"]
    add("## 4. Split-Brain Discrepancy Analysis (`RandomForest` vs `LogisticRegression`)")
    add("")
    add(
        f"- On `test_61`: mean `|p_RF - p_LR| = {sb['test_61']['mean_abs_diff']:.4f}`, "
        f"max `|p_RF - p_LR| = {sb['test_61']['max_abs_diff']:.4f}`, "
        f"class flips (`@0.5`) = `{sb['test_61']['class_flips_at_0_5']}/61`, "
        f"risk-band flips = `{sb['test_61']['risk_band_flips']}/61`."
    )
    add(
        f"- Across all `N=303` Cleveland patients: mean `|p_RF - p_LR| = {sb['all_303']['mean_abs_diff']:.4f}`, "
        f"max `|p_RF - p_LR| = {sb['all_303']['max_abs_diff']:.4f}`, "
        f"class flips (`@0.5`) = `{sb['all_303']['class_flips_at_0_5']}/303`, "
        f"risk-band flips = `{sb['all_303']['risk_band_flips']}/303`."
    )
    add(
        f"- Canonical default patient (male, 55): `LogReg full_13 = {sb['default_patient_male_55']['p_logreg_full_13']:.4f}` vs "
        f"`Random Forest = {sb['default_patient_male_55']['p_rf_full_13']:.4f}`. "
        "Retiring `model.pkl` and routing all runtimes through `model.json` v2 eliminates this cross-platform divergence."
    )
    add("")

    imp = metrics["mode_imputation_false_reassurance_trap"]
    tp_pos = imp["test_61_positives_with_ca_thal_masked"]
    sym = imp["symptomatic_patient_example"]
    add("## 5. Mode-Imputation False-Reassurance Trap (`ca`/`thal` Missing)")
    add("")
    add(
        f"In `full_13`, mode imputation fills missing `ca` with `0.0` (`coef = {imp['coef_cat__ca_0_0']:+.4f}`) and "
        f"missing `thal` with `3.0` (`coef = {imp['coef_cat__thal_3_0']:+.4f}`). Their sum inside `full_13` is "
        f"**`{imp['combined_healthy_mode_log_odds_shift']:+.4f}`** (multiplying implied odds by `{imp['combined_odds_multiplier']:.3f}x` when `ca=0` & `thal=3` are silently assumed; note this is the sum of category weights inside `full_13`, not a fixed constant offset between `full_13` and `non_invasive_11`)."
    )
    add("")
    add(f"- On the `{tp_pos['n_positives']}` positive patients in `test_61` when `ca` and `thal` are masked (`NaN`):")
    add(
        f"  - True `full_13` (observed `ca`/`thal`): recall = `{tp_pos['true_full_13_recall']:.4f}` "
        f"(FN = `{tp_pos['true_full_13_fn']}`), mean prob = `{tp_pos['true_full_13_mean_prob']:.4f}`"
    )
    add(
        f"  - Naive `full_13` (mode-imputing missing `ca=0, thal=3`): recall = `{tp_pos['naive_mode_imputed_full_13_recall']:.4f}` "
        f"(FN = `{tp_pos['naive_mode_imputed_full_13_fn']}`), mean prob = `{tp_pos['naive_mode_imputed_full_13_mean_prob']:.4f}`"
    )
    add(
        f"  - Safe `non_invasive_11` (auto-routed when `ca`/`thal` missing): recall = `{tp_pos['safe_non_invasive_11_recall']:.4f}` "
        f"(FN = `{tp_pos['safe_non_invasive_11_fn']}`), mean prob = `{tp_pos['safe_non_invasive_11_mean_prob']:.4f}`"
    )
    add(
        f"- Symptomatic high-risk profile (`high_risk_non_invasive` preset): naive mode-imputed `full_13` drops to "
        f"**`{sym['p_naive_mode_imputed_full_13']:.1%}`**, whereas auto-routed `non_invasive_11` retains "
        f"**`{sym['p_safe_non_invasive_11']:.1%}`** (and with confirmed `ca=2, thal=7`, `full_13` gives `{sym['p_full_13_with_ca2_thal7']:.1%}`)."
    )
    add("")

    col = metrics["collinearity_and_referral_bias"]
    age_a = col["age_analysis"]
    fbs_a = col["fbs_analysis"]
    add("## 6. Descriptive Associations, Collinearity & Referral Bias (Non-Causal)")
    add("")
    add(
        "> **Descriptive Non-Causal Interpretation:** Coefficients, `Δz` breakdowns, and What-If sliders describe statistical associations inside Cleveland's referred catheterization sample; "
        "changing a feature in What-If moves the **model's statistical output**, **not** a clinical intervention outcome or causal risk reduction."
    )
    add("")
    add(
        f"- **Conditional association of `num__age` (`{age_a['full_13_multivariable_coef']:+.4f}` in `full_13`):** "
        f"Univariately, older age correlates positively with the disease label in Cleveland (`Pearson r = {age_a['pearson_r_with_target_all']:+.4f}`, "
        f"`p = {age_a['pearson_p_with_target_all']:.2e}`, univariate standardized `LogReg` coef = `{age_a['univariate_standardized_coef_train']:+.4f}`). "
        f"However, age also correlates positively with `ca` (`r = {age_a['age_covariate_correlations']['ca']['pearson_r']:+.3f}`), "
        f"`trestbps` (`r = {age_a['age_covariate_correlations']['trestbps']['pearson_r']:+.3f}`), and `oldpeak` (`r = {age_a['age_covariate_correlations']['oldpeak']['pearson_r']:+.3f}`), "
        f"and negatively with `thalach` (`r = {age_a['age_covariate_correlations']['thalach']['pearson_r']:+.3f}`). "
        "When fluoroscopy (`ca`), thallium scan (`thal`), resting BP, and exercise stress markers are held constant in `N=242` training rows, "
        f"the residual partial slope on age is `{age_a['full_13_multivariable_coef']:+.4f}` (`{age_a['non_invasive_11_multivariable_coef']:+.4f}` in `non_invasive_11`) — purely an artifact of multivariable conditioning, never evidence that aging is protective."
    )
    add(
        f"- **Descriptive slope on `cat__fbs_1.0` (`{fbs_a['full_13_coef_fbs_1']:+.4f}`):** "
        f"Only `{fbs_a['groups_all']['1']['n']}/{metrics['dataset']['cleveland_n']}` Cleveland patients had `fbs > 120 mg/dl`, "
        f"with nearly equal disease prevalence (`fbs=0`: `{fbs_a['groups_all']['0']['prevalence']:.3f}`, "
        f"`fbs=1`: `{fbs_a['groups_all']['1']['prevalence']:.3f}`, Fisher `p = {fbs_a['fisher_exact_p_all']:.3f}`), "
        "reflecting sampling noise rather than any clinical effect of blood glucose."
    )
    add("- **Referral-cohort chest pain (`cp=4`) association:**")
    add("")
    add("| `cp` Code | Description | Cleveland N | Disease Cases | Prevalence | `full_13` coef | `non_invasive_11` coef |")
    add("|---|---|---|---|---|---|---|")
    for cp_row in col["cp_referral_bias"]:
        add(
            f"| `{cp_row['cp_code']}` | {cp_row['label']} | {cp_row['n']} | {cp_row['n_pos']} | "
            f"{cp_row['prevalence']:.3f} | `{cp_row['coef_full_13']:+.4f}` | `{cp_row['coef_non_invasive_11']:+.4f}` |"
        )
    add("")
    add(
        "Asymptomatic patients (`cp=4`) in this angiography cohort were selected for catheterization via abnormal non-pain findings "
        "(silent ischemia / positive stress test), elevating sample disease prevalence and model weight — an institutional ascertainment property."
    )
    add("")

    ext = metrics["external_validation"]
    add("## 7. Zero-Retraining External Validation (UCI Hungarian, Switzerland, VA Long Beach)")
    add("")
    add(
        "Cleveland-trained `non_invasive_11` (`C=0.1`) was applied **with zero retraining** to three external UCI hospitals "
        "across three distinct protocols: (1) **Raw** (`? -> NaN`, Cleveland median/mode imputed), "
        "(2) **Cleaned** (`chol/trestbps == 0 -> NaN`, imputed), and "
        "(3) **Form-Eligible 11/11** (all 11 required features observed & within form bounds pre-imputation, `0%` imputation)."
    )
    add("")
    add("### 7a. Cohort Profiles, Missingness & Pre-Imputation Form-Eligible Coverage")
    add("")
    add(
        "| Cohort | Total N (Pos / Neg / Prev) | Complete 11/11 | Form-Eligible 11/11 (Pos / Neg / Prev) | "
        "Excl: Missing-11 Only | Excl: Bounds/Cat Only | Excl: Both | `chol == 0` | `trestbps == 0` |"
    )
    add("|---|---|---|---|---|---|---|---|---|")
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        c = ext["cohorts"][key]
        cov = c["coverage"]
        ex = cov["mutually_exclusive_exclusions"]
        elig_prev = _f3(cov["eligible_prevalence"])
        prev_s = _f3(cov["prevalence"])
        pct_comp = "N/A" if cov["pct_complete_11"] is None else f"{cov['pct_complete_11']:.1f}%"
        pct_elig = "N/A" if cov["pct_eligible_11"] is None else f"{cov['pct_eligible_11']:.1f}%"
        add(
            f"| {c['label']} | {cov['n_total']} ({cov['n_pos']}+ / {cov['n_neg']}- / {prev_s}) | "
            f"{cov['n_complete_11']} ({pct_comp}) | "
            f"{cov['n_eligible_11']}/{cov['n_total']} ({pct_elig} · {cov['eligible_n_pos']}+ / {cov['eligible_n_neg']}- · {elig_prev}) | "
            f"{ex['missing_core_11_only']} | {ex['bounds_or_cat_only']} | {ex['both_missing_and_bounds_or_cat']} | "
            f"{c['chol_zero_count']} ({c['chol_zero_pct']:.1f}%) | {c['trestbps_zero_count']} ({c['trestbps_zero_pct']:.1f}%) |"
        )
    add("")

    add("### 7b. Feature Imputation Rates Under Each External Evaluation Variant")
    add("")
    add("| Cohort | Variant | `trestbps` imp | `chol` imp | `fbs` imp | `restecg` imp | `thalach` imp | `exang` imp | `oldpeak` imp | `slope` imp |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        c = ext["cohorts"][key]
        rates = c["coverage"]["imputation_rate_by_feature"]
        for vkey, vlabel in [
            ("raw", "Raw"),
            ("impossible_zeros_as_nan", "Cleaned (`0->NaN`)"),
            ("form_eligible_11", "Form-Eligible (11/11)"),
        ]:
            rmap = rates[vkey]

            def _fpct(col_name: str) -> str:
                val = rmap.get(col_name)
                return "N/A (empty)" if val is None else f"{val * 100.0:.1f}%"

            add(
                f"| {c['label']} | {vlabel} | {_fpct('trestbps')} | {_fpct('chol')} | {_fpct('fbs')} | "
                f"{_fpct('restecg')} | {_fpct('thalach')} | {_fpct('exang')} | {_fpct('oldpeak')} | {_fpct('slope')} |"
            )
    add("")

    add("### 7c. Zero-Retraining Discrimination & Calibration (`non_invasive_11`, `B=2000`, `seed=42`)")
    add("")
    add("| Cohort | Variant | N (Pos/Neg) | Valid Boot (AUC / Brier) | ROC-AUC [95% Boot CI] | AP [95% Boot CI] | Brier [95% Boot CI] | 10-Bin ECE | Log-Loss | Mean Pred vs True Prev |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        label = ext["cohorts"][key]["label"]
        for variant, vlabel in [
            ("raw", "Raw (`?` -> NaN)"),
            ("impossible_zeros_as_nan", "Cleaned (`chol/trestbps=0` -> NaN)"),
            ("form_eligible_11", "Form-Eligible (11/11 valid)"),
        ]:
            r = ext["results"][key][variant]
            b = r.get("bootstrap_ci") or {}
            valid_s = (
                f"`{b.get('n_bootstrap_valid_roc_auc', 0)}` / `{b.get('n_bootstrap_valid_brier', 0)}`"
                if b
                else "N/A"
            )
            pred_obs = (
                "N/A (empty subset)"
                if r["mean_pred_prob"] is None or r["prevalence"] is None
                else f"{_f3(r['mean_pred_prob'])} vs {_f3(r['prevalence'])}"
            )
            add(
                f"| {label} | {vlabel} | {r['n']} ({r['n_pos']}+ / {r['n_neg']}-) | {valid_s} | "
                f"{_fmt_boot(r['roc_auc'], b.get('roc_auc'))} | {_fmt_boot(r['average_precision'], b.get('average_precision'))} | "
                f"{_fmt_boot(r['brier'], b.get('brier'))} | {_f4(r['ece_10bin'])} | {_f4(r['log_loss'])} | {pred_obs} |"
            )
    add("")

    add("### 7d. External `@0.50` Classification Ratios & Wilson 95% CIs")
    add("")
    add("| Cohort | Variant | TN / FP / FN / TP | Sensitivity (`TP/(TP+FN)`) [Wilson CI] | Specificity (`TN/(TN+FP)`) [Wilson CI] | PPV [Wilson CI] | NPV [Wilson CI] |")
    add("|---|---|---|---|---|---|---|")
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        label = ext["cohorts"][key]["label"]
        for variant, vlabel in [
            ("raw", "Raw"),
            ("impossible_zeros_as_nan", "Cleaned"),
            ("form_eligible_11", "Form-Eligible (11/11)"),
        ]:
            r = ext["results"][key][variant]
            cm = r["confusion_matrix"]
            th = r["threshold_0_5"]
            cm_str = "N/A" if cm is None else f"`{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']}`"
            add(
                f"| {label} | {vlabel} | {cm_str} | "
                f"{_fmt_wilson(th['sensitivity'])} | {_fmt_wilson(th['specificity'])} | "
                f"{_fmt_wilson(th['ppv'])} | {_fmt_wilson(th['npv'])} |"
            )
    add("")

    hun_auc = ext["results"]["hungarian"]["impossible_zeros_as_nan"]["roc_auc"]
    swz_auc = ext["results"]["switzerland"]["impossible_zeros_as_nan"]["roc_auc"]
    swz_prev = ext["cohorts"]["switzerland"]["prevalence"]
    swz_neg = ext["results"]["switzerland"]["impossible_zeros_as_nan"]["n_neg"]
    swz_pos = ext["results"]["switzerland"]["impossible_zeros_as_nan"]["n_pos"]
    cle_prev = metrics["dataset"]["cleveland_prevalence"]
    swz_mean_p = ext["results"]["switzerland"]["impossible_zeros_as_nan"]["mean_pred_prob"]
    pool_cln_auc = ext["results"]["pooled_external"]["impossible_zeros_as_nan"]["roc_auc"]
    pool_elig_auc = ext["results"]["pooled_external"]["form_eligible_11"]["roc_auc"]
    pool_elig_n = ext["cohorts"]["pooled_external"]["coverage"]["n_eligible_11"]
    pool_n = ext["cohorts"]["pooled_external"]["coverage"]["n_total"]
    add("### 7e. Interpretation of Switzerland Gap, Data Scarcity, Pooling Limits & Selection Bias")
    add("")
    add(
        f"- **Calibration vs. Ranking Discrimination in Switzerland (`N={swz_pos + swz_neg}`, `{swz_pos}+ / {swz_neg}-`):** "
        f"In Switzerland, ranking discrimination (`ROC-AUC = {_f4(swz_auc)}`, wide bootstrap CI due to having only **`{swz_neg}` negative patients**) is distinct from probability calibration: "
        f"the uncalibrated mean model output is **`{_fpct1(swz_mean_p)}`** whereas the observed positive label share is **`{_fpct1(swz_prev)}`** (a gap exceeding 30 percentage points). "
        f"Zero rows (`0/123`) qualify under `form_eligible_11` because `100%` record `chol = 0` (`-> NaN`), and `11` rows also carry negative `oldpeak`. Candidate contributors include severe referral base-rate shift (`{_fpct1(swz_prev)}` vs Cleveland `{_fpct1(cle_prev)}`), `100%` cholesterol missingness/imputation, potential site-specific measurement/coding differences, and applying Cleveland's prior intercept without local recalibration — **these observational findings do not isolate a single causal factor without targeted sensitivity experiments**.\n"
        f"- **Small Negative-Class Sizes & Scarcity:** Small negative counts (`{swz_neg}` in Switzerland, `10` in VA `form_eligible_11`, `27` in Hungarian `form_eligible_11`, and empty `0/123` in Switzerland eligible) inflate confidence-interval widths on Specificity, NPV, and bootstrap ROC-AUC. Undefined cells (`0/0` or single-class/empty slices) are reported explicitly as `N/A`.\n"
        f"- **Non-Causality of Coverage/Variant Differences & Pooling Limits:** Pooling three heterogeneous referral centers (`36.1%` Hungarian, `93.5%` Switzerland, `74.5%` VA) can artificially raise pooled ROC-AUC (`{_f4(pool_cln_auc)}` cleaned vs `{_f4(hun_auc)}` / `{_f4(swz_auc)}` / `{_f4(ext['results']['va']['impossible_zeros_as_nan']['roc_auc'])}`) via between-hospital prevalence separation. "
        f"Likewise, restricting to `{pool_elig_n}/{pool_n}` form-eligible rows shifts pooled ROC-AUC from `{_f4(pool_cln_auc)}` to `{_f4(pool_elig_auc)}` due to **differential hospital dropout and case-mix selection** (Switzerland drops out `0/123`; Hungarian loses mostly lower-risk missing-`slope` rows), **not** as a causal measure of imputation efficacy."
    )
    add("")

    cal = metrics.get("calibration_diagnostics")
    cal_cf = metrics.get("calibration_diagnostics_cross_fitted")
    if cal or cal_cf:
        add("## 8. Calibration Slope, CITL & Intercept Recalibration Diagnostics")
        add("")
        add(
            "Decomposes probability miscalibration into **calibration slope**, **Calibration-in-the-Large (`CITL`, slope=1 intercept shift)**, "
            "and **analytic prior-odds intercept adjustment** (`delta_logit = log((p_target/(1-p_target)) / (p_train/(1-p_train)))`). "
            "Intercept shifts preserve rank-ordering (`ROC-AUC` unchanged); unchanged ranking never proves a single causal mechanism behind calibration drift."
        )
        add("")
    if cal:
        add("### 8a. In-Sample Descriptive Decomposition (Labels Used In-Sample; NOT Independent Validation)")
        add("")
        add(
            "> **In-Sample Descriptive Warning:** Parameters below (`delta_logit_prior_odds`, `CITL alpha`) use target outcome labels from the **same cohort** and evaluate on that same sample. "
            "For example, Switzerland's descriptive ECE drop (`0.3044 -> 0.0286`) under prior-odds shift is **not** independent out-of-sample recalibration validation."
        )
        add("")
        add("| Slice | Type | N (Prev) | Mean Pred | Slope | CITL alpha | Uncal ECE -> Prior-Odds ECE -> CITL ECE | Uncal Brier -> Prior-Odds Brier | Residual CITL after Prior Shift |")
        add("|---|---|---|---|---|---|---|---|---|")
        ordered_cal = [
            ("test_61_full_13", "Cleveland `test_61` (`full_13`)"),
            ("test_61_non_invasive_11", "Cleveland `test_61` (`non_invasive_11`)"),
            ("hungarian_cleaned", "Hungarian (Cleaned)"),
            ("hungarian_form_eligible_11", "Hungarian (Eligible 11/11)"),
            ("switzerland_cleaned", "Switzerland (Cleaned)"),
            ("switzerland_form_eligible_11", "Switzerland (Eligible 11/11)"),
            ("va_cleaned", "VA Long Beach (Cleaned)"),
            ("va_form_eligible_11", "VA Long Beach (Eligible 11/11)"),
            ("pooled_external_cleaned", "Pooled External (Cleaned)"),
            ("pooled_external_form_eligible_11", "Pooled External (Eligible 11/11)"),
        ]
        for key, label in ordered_cal:
            row = cal.get(key)
            if not row:
                continue
            eval_tag = row.get("evaluation_type", "in_sample_descriptive")
            if row.get("uncalibrated") is None:
                add(f"| {label} | `{eval_tag}` | {row['n']} (`N/A`) | N/A | N/A | N/A | N/A ({row.get('undefined_reason', 'N/A')}) | N/A | N/A |")
                continue
            u = row["uncalibrated"]
            pr = row["prior_odds_recalibrated"]
            ci = row["citl_recalibrated"]
            citl_s = "N/A" if row["citl_alpha_given_slope_1"] is None else f"{row['citl_alpha_given_slope_1']:+.3f}"
            res_s = "N/A" if row["residual_citl_after_prior_shift"] is None else f"{row['residual_citl_after_prior_shift']:+.3f}"
            add(
                f"| {label} | `{eval_tag}` | {row['n']} (`{_fpct1(row['observed_prevalence'])}`) | `{_f3(row['mean_pred_prob'])}` | "
                f"`{_f3(row['calibration_slope'])}` | `{citl_s}` | "
                f"`{_f4(u['ece_10bin'])}` -> `{_f4(pr['ece_10bin'])}` -> `{_f4(ci['ece_10bin'])}` | "
                f"`{_f4(u['brier'])}` -> `{_f4(pr['brier'])}` | `{res_s}` |"
            )
        add("")

    if cal_cf:
        add("### 8b. Within-Center Stratified Cross-Fitted Recalibration (Base Model Fixed; Never Exported to `model.json`)")
        add("")
        add(
            "> **Within-Center Out-of-Fold Protocol:** Holding Cleveland's fitted weights completely fixed, each center is split via stratified `k`-fold CV (`k = min(5, n_pos, n_neg)`). "
            "Prior-odds and CITL intercepts are estimated strictly inside training folds and evaluated out-of-fold on the held-out subset. "
            "This measures overfitting of the intercept shift within a cohort, **is not independent validation on an unseen hospital**, and **zero recalibration parameters are transferred to app models**."
        )
        add("")
        add("| Slice | Type (Folds) | N (Prev) | Mean Prior Shift | Uncal ECE -> CV Prior ECE -> CV CITL ECE | Uncal Brier -> CV Prior Brier -> CV CITL Brier |")
        add("|---|---|---|---|---|---|")
        ordered_cf = [
            ("test_61_full_13", "Cleveland `test_61` (`full_13`)"),
            ("test_61_non_invasive_11", "Cleveland `test_61` (`non_invasive_11`)"),
            ("hungarian_cleaned", "Hungarian (Cleaned)"),
            ("switzerland_cleaned", "Switzerland (Cleaned)"),
            ("va_cleaned", "VA Long Beach (Cleaned)"),
            ("pooled_external_cleaned", "Pooled External (Cleaned)"),
        ]
        for key, label in ordered_cf:
            row = cal_cf.get(key)
            if not row:
                continue
            etype = f"`{row.get('evaluation_type', 'within_center_cross_fitted')}` (`k={row.get('n_folds', 0)}`)"
            if row.get("uncalibrated") is None:
                add(f"| {label} | {etype} | {row['n']} (`{_fpct1(row.get('observed_prevalence'))}`) | N/A | N/A ({row.get('undefined_reason', 'N/A')}) | N/A |")
                continue
            u = row["uncalibrated"]
            pr = row["prior_odds_cross_fitted"]
            ci = row["citl_cross_fitted"]
            d_mean = row.get("delta_logit_prior_odds_mean")
            d_s = "N/A" if d_mean is None else f"{d_mean:+.3f}"
            add(
                f"| {label} | {etype} | {row['n']} (`{_fpct1(row.get('observed_prevalence'))}`) | `{d_s}` | "
                f"`{_f4(u['ece_10bin'])}` -> `{_f4(pr['ece_10bin'])}` -> `{_f4(ci['ece_10bin'])}` | "
                f"`{_f4(u['brier'])}` -> `{_f4(pr['brier'])}` -> `{_f4(ci['brier'])}` |"
            )
        add("")

    dca = metrics.get("threshold_dca_analysis")
    if dca:
        add("## 9. Multi-Threshold Operating Ratios & Decision Curve Net Benefit")
        add("")
        add(
            "Reports operating characteristics with Wilson 95% score CIs and Decision Curve Analysis **Net Benefit** "
            "(`TP/N - (FP/N) * (p_t / (1 - p_t))`) across exploratory cutoffs `{0.20, 0.35, 0.50, 0.65}` (educational benchmarking only; **none of these cutoffs is a clinical treatment recommendation**)."
        )
        add("")
        add("| Cohort / Model | Cutoff | Sens (k/n) | Spec (k/n) | PPV | NPV | NB Model | NB Treat-All | NB vs Best Default |")
        add("|---|---|---|---|---|---|---|---|---|")
        dca_items = [
            ("test_61_full_13", "Cleveland `test_61` (`full_13`)"),
            ("test_61_non_invasive_11", "Cleveland `test_61` (`non_invasive_11`)"),
            ("hungarian_cleaned", "Hungarian (Cleaned)"),
            ("switzerland_cleaned", "Switzerland (Cleaned)"),
            ("va_cleaned", "VA Long Beach (Cleaned)"),
        ]
        for key, label in dca_items:
            block = dca.get(key)
            if not block:
                continue
            cutoffs_list = block.get("cutoffs") or []
            if not cutoffs_list:
                add(f"| {label} | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A ({block.get('undefined_reason', 'empty')}) |")
                continue
            for r in cutoffs_list:
                add(
                    f"| {label} | `{r['threshold']:.2f}` | "
                    f"{_f3(r['sensitivity']['estimate'])} (`{r['sensitivity']['numerator']}/{r['sensitivity']['denominator']}`) | "
                    f"{_f3(r['specificity']['estimate'])} (`{r['specificity']['numerator']}/{r['specificity']['denominator']}`) | "
                    f"{_f3(r['ppv']['estimate'])} | {_f3(r['npv']['estimate'])} | "
                    f"`{r['net_benefit_model']:+.3f}` | `{r['net_benefit_treat_all']:+.3f}` | "
                    f"`{r['net_benefit_over_best_default']:+.3f}` |"
                )
        swz_dca = dca.get("switzerland_cleaned")
        if swz_dca and swz_dca.get("cutoffs"):
            neg_nb = [f"{r['threshold']:.2f}: {r['net_benefit_over_best_default']:+.4f}" for r in swz_dca["cutoffs"]]
            add("")
            add(
                f"> **High-Prevalence Utility Failure in Switzerland (Cleaned, `93.5%` positive):** "
                f"Across all four exploratory cutoffs, uncalibrated `non_invasive_11` scores **below Treat-All** "
                f"(`NB vs Best Default`: {', '.join(f'`{x}`' for x in neg_nb)}). At this extreme base-rate shift, the uncalibrated model harms net clinical utility compared with treating all patients."
            )
        add("")

    loco = metrics.get("loco_cv_4_centers")
    if loco:
        add("## 10. Leave-One-Center-Out Cross-Validation (`LOCO-CV`, 4 UCI Hospitals)")
        add("")
        add(
            "Each iteration trains `non_invasive_11` (cleaned `chol/trestbps=0 -> NaN`, inner 5-fold CV `C` selection on 3 training hospitals with zero target leakage) and evaluates on the held-out 4th center:"
        )
        add("")
        add("| Held-Out Center | Train N (Prev) | Selected `C` | Held-Out N (Prev) | ROC-AUC `[95% Boot CI]` | Brier | 10-Bin ECE | Slope / CITL |")
        add("|---|---|---|---|---|---|---|---|")
        for ckey in ("cleveland", "hungarian", "switzerland", "va"):
            c = loco["centers"][ckey]
            ev = c["evaluation"]
            rc = c["recalibration"]
            boot = ev.get("bootstrap_ci") or {}
            auc_s = _fmt_boot(ev["roc_auc"], boot.get("roc_auc"))
            slope_s = (
                "N/A"
                if rc.get("calibration_slope") is None or rc.get("citl_alpha_given_slope_1") is None
                else f"{rc['calibration_slope']:.3f} / {rc['citl_alpha_given_slope_1']:+.3f}"
            )
            add(
                f"| `{ckey}` | {c['n_train']} (`{_fpct1(c.get('train_prevalence'))}`) | `{c['selected_c']}` | "
                f"{ev['n']} (`{_fpct1(ev.get('prevalence'))}`) | {auc_s} | {_f4(ev['brier'])} | {_f4(ev['ece_10bin'])} | `{slope_s}` |"
            )
        add("")
        s4 = loco["summary_across_4_centers"]
        add(
            f"Summary across 4 held-out centers: mean `ROC-AUC = {_f4(s4['mean_roc_auc'])} ± {_f4(s4['std_roc_auc'])}` "
            f"(range `[{_f4(s4.get('min_roc_auc'))}, {_f4(s4.get('max_roc_auc'))}]`), "
            f"mean `Brier = {_f4(s4['mean_brier'])}`, mean `ECE = {_f4(s4['mean_ece_10bin'])}` ({s4['heterogeneity_note']})."
        )
        add("")

    imp_sens = metrics.get("imputation_sensitivity")
    if imp_sens:
        add("## 11. Imputation Strategy Sensitivity (Offline Benchmark Only)")
        add("")
        add(f"{imp_sens['note']} These offline experiments do not replace the deployed linear model in `model.json`.")
        add("")
        add("| Context | Strategy | ROC-AUC | Brier | ECE |")
        add("|---|---|---|---|---|")
        for skey in ("simple_median_mode", "simple_with_missing_indicator"):
            sres = imp_sens["internal_nested_10x5_cleveland"]["full_13"][skey]
            add(
                f"| Cleveland Nested `10×5` (`full_13`) | {sres['method']} | "
                f"`{_f4(sres['roc_auc']['mean'])} ± {_f4(sres['roc_auc']['std'])}` | "
                f"`{_f4(sres['brier']['mean'])}` | `{_f4(sres['ece_10bin']['mean'])}` |"
            )
        ni_base = imp_sens["internal_nested_10x5_cleveland"]["non_invasive_11"]["simple_median_mode"]
        add(
            f"| Cleveland Nested `10×5` (`non_invasive_11`) | {ni_base['method']} (0/303 missing) | "
            f"`{_f4(ni_base['roc_auc']['mean'])} ± {_f4(ni_base['roc_auc']['std'])}` | "
            f"`{_f4(ni_base['brier']['mean'])}` | `{_f4(ni_base['ece_10bin']['mean'])}` |"
        )
        for skey, eres in imp_sens["external_cleaned_fit_cleveland_train_242"].items():
            for ckey in ("hungarian", "switzerland", "va", "pooled_external"):
                cr = eres[ckey]
                add(
                    f"| External `{ckey}` (fit Cleveland 242) | {eres['method']} (`C={eres['selected_c']}`) | "
                    f"`{_f4(cr['roc_auc'])}` | `{_f4(cr['brier'])}` | `{_f4(cr['ece_10bin'])}` |"
                )
        for skey, lres in imp_sens["loco_4_centers"].items():
            add(
                f"| 4-Center `LOCO-CV` Mean | {lres['method']} | "
                f"`{_f4(lres['mean_roc_auc'])}` | `{_f4(lres['mean_brier'])}` | `{_f4(lres['mean_ece_10bin'])}` |"
            )
        add("")

    comp = metrics.get("model_complexity_benchmark")
    if comp:
        add("## 12. Interpretable Model Complexity Benchmark (Nested `10×5` CV, N=303; Offline Research Only)")
        add("")
        add(
            "Compares exported linear `LogisticRegression` (L2) against smooth quadratic splines (`SplineTransformer`) and sparse/elastic-net (`ElasticNet` via `saga`) inside the identical 50 outer splits (separate from the production linear `model.json` deployment):"
        )
        add("")
        add("| Mode | Model | Conv Warnings | ROC-AUC (Mean ± SD [50-fold range]) | AP | Brier | 10-Bin ECE |")
        add("|---|---|---|---|---|---|---|")
        for mode_key in ("full_13", "non_invasive_11"):
            mb = comp[mode_key]
            for mlabel, mdata in (
                ("Exported L2 Linear LogReg", mb["logreg_l2_linear"]),
                ("Quadratic Spline LogReg", mb["spline_logreg"]),
                ("ElasticNet LogReg (`saga`)", mb["elasticnet_logreg"]),
            ):
                add(
                    f"| `{mode_key}` | {mlabel} | `{mdata.get('n_convergence_warnings', 0)}` | {_fmt_cv(mdata, 'roc_auc')} | "
                    f"{_fmt_cv(mdata, 'average_precision')} | {_fmt_cv(mdata, 'brier')} | {_fmt_cv(mdata, 'ece_10bin')} |"
                )
        add("")
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run internal CV, held-out test, collateral analyses, and UCI external validation."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Do not access network; require pre-cached valid external UCI files.",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=EXTERNAL_DIR,
        help="Cache directory for processed.{hungarian,switzerland,va}.data.",
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help="Output directory for evaluation_metrics.json and heart_v2_evaluation_report.md.",
    )
    args = parser.parse_args(argv)

    docs_dir = args.docs_dir.resolve()
    ext_dir = args.external_dir.resolve()
    docs_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = docs_dir / "evaluation_metrics.json"
    report_md_path = docs_dir / "heart_v2_evaluation_report.md"

    cleveland_audit = verify_cleveland_reproduction(RAW_CLEVELAND, DATA_CSV)
    df_full = pd.read_csv(DATA_CSV)
    X_all = df_full.drop(columns="target")
    y_all = df_full["target"]

    X_train, X_test, y_train, y_test = load_split(str(DATA_CSV))
    cv_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_10x5 = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    # 1. Confirm C on X_train (242) only
    gs_full = GridSearchCV(
        make_logreg_pipeline(CAT_COLS_FULL, 1.0),
        {"model__C": C_GRID},
        cv=cv_5,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_train, y_train)
    best_c_full = float(gs_full.best_params_["model__C"])
    best_idx_full = int(gs_full.best_index_)

    gs_ni = GridSearchCV(
        make_logreg_pipeline(CAT_COLS_NON_INVASIVE, 1.0),
        {"model__C": C_GRID},
        cv=cv_5,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_train, y_train)
    best_c_ni = float(gs_ni.best_params_["model__C"])
    best_idx_ni = int(gs_ni.best_index_)

    grid_summary = {
        "full_13": {
            "n_input_features": len(NUM_COLS) + len(CAT_COLS_FULL),
            "n_output_features": int(len(gs_full.best_estimator_.named_steps["prep"].get_feature_names_out())),
            "best_c": best_c_full,
            "best_cv_auc_mean": float(gs_full.cv_results_["mean_test_score"][best_idx_full]),
            "best_cv_auc_std": float(gs_full.cv_results_["std_test_score"][best_idx_full]),
            "grid_scores": {
                str(p["model__C"]): float(s)
                for p, s in zip(gs_full.cv_results_["params"], gs_full.cv_results_["mean_test_score"])
            },
        },
        "non_invasive_11": {
            "n_input_features": len(NUM_COLS) + len(CAT_COLS_NON_INVASIVE),
            "n_output_features": int(len(gs_ni.best_estimator_.named_steps["prep"].get_feature_names_out())),
            "best_c": best_c_ni,
            "best_cv_auc_mean": float(gs_ni.cv_results_["mean_test_score"][best_idx_ni]),
            "best_cv_auc_std": float(gs_ni.cv_results_["std_test_score"][best_idx_ni]),
            "grid_scores": {
                str(p["model__C"]): float(s)
                for p, s in zip(gs_ni.cv_results_["params"], gs_ni.cv_results_["mean_test_score"])
            },
        },
    }

    # 2. 10x5 Repeated Stratified CV on all N=303
    repeated_cv = {
        "logreg_full_13": summarize_repeated_cv(
            lambda: make_logreg_pipeline(CAT_COLS_FULL, best_c_full),
            X_all,
            y_all,
            cv_10x5,
        ),
        "rf_full_13": summarize_repeated_cv(
            lambda: make_rf_pipeline(CAT_COLS_FULL),
            X_all,
            y_all,
            cv_10x5,
        ),
        "logreg_non_invasive_11": summarize_repeated_cv(
            lambda: make_logreg_pipeline(CAT_COLS_NON_INVASIVE, best_c_ni),
            X_all,
            y_all,
            cv_10x5,
        ),
    }

    # 2b. Nested 10x5 Repeated Stratified CV on all N=303 (inner C selection)
    nested_cv = {
        "logreg_full_13": summarize_nested_repeated_cv(CAT_COLS_FULL, X_all, y_all, cv_10x5),
        "logreg_non_invasive_11": summarize_nested_repeated_cv(CAT_COLS_NON_INVASIVE, X_all, y_all, cv_10x5),
    }

    # 3. Fit final pipelines strictly on X_train (242) and evaluate once on test_61
    pipe_lr_full = make_logreg_pipeline(CAT_COLS_FULL, best_c_full).fit(X_train, y_train)
    pipe_lr_ni = make_logreg_pipeline(CAT_COLS_NON_INVASIVE, best_c_ni).fit(X_train, y_train)
    pipe_rf = make_rf_pipeline(CAT_COLS_FULL).fit(X_train, y_train)

    y_test_arr = y_test.to_numpy()
    test_61 = {
        "logreg_full_13": evaluate_predictions(y_test_arr, pipe_lr_full.predict_proba(X_test)[:, 1]),
        "rf_full_13": evaluate_predictions(y_test_arr, pipe_rf.predict_proba(X_test)[:, 1]),
        "logreg_non_invasive_11": evaluate_predictions(y_test_arr, pipe_lr_ni.predict_proba(X_test)[:, 1]),
    }
    test_61_auto_route = evaluate_test61_auto_route(X_test, y_test, pipe_lr_full, pipe_lr_ni)

    # 4. Split-brain & mode-imputation trap
    split_brain, imputation_trap = analyze_split_brain_and_imputation(
        df_full, X_train, X_test, y_test, pipe_lr_full, pipe_lr_ni, pipe_rf
    )

    # 5. Collinearity & referral bias
    collinearity = analyze_collinearity(df_full, pipe_lr_full, pipe_lr_ni)

    # 6. Zero-retraining external validation (with Stage 5 coverage & 3 variants)
    cohort_frames: dict[str, pd.DataFrame] = {}
    cohort_meta: dict[str, Any] = {}
    ext_results: dict[str, Any] = {}
    feature_cols = NUM_COLS + CAT_COLS_FULL

    for key, label, fname in EXTERNAL_COHORTS:
        df_ext, cache_path, raw_audit = fetch_or_load_uci_cohort(
            fname, ext_dir, offline=bool(args.offline)
        )
        cohort_frames[key] = df_ext
        coverage, c_results = evaluate_external_cohort_frame(pipe_lr_ni, df_ext)
        ext_results[key] = c_results
        miss_pct = {c: float(df_ext[c].isna().mean() * 100.0) for c in feature_cols}
        try:
            cache_rel = str(cache_path.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            cache_rel = str(cache_path)
        cohort_meta[key] = {
            "label": label,
            "filename": fname,
            "cache_path": cache_rel,
            "fetch_status": raw_audit["origin"],
            "raw_audit": raw_audit,
            "n": int(len(df_ext)),
            "n_pos": int(df_ext["target"].sum()),
            "prevalence": float(df_ext["target"].mean()),
            "missing_pct": miss_pct,
            "chol_zero_count": int((df_ext["chol"] == 0).sum()),
            "chol_zero_pct": float((df_ext["chol"] == 0).mean() * 100.0),
            "trestbps_zero_count": int((df_ext["trestbps"] == 0).sum()),
            "trestbps_zero_pct": float((df_ext["trestbps"] == 0).mean() * 100.0),
            "coverage": coverage,
        }

    pooled_df = pd.concat([cohort_frames[k] for k, _, _ in EXTERNAL_COHORTS], ignore_index=True)
    pooled_coverage, pooled_results = evaluate_external_cohort_frame(pipe_lr_ni, pooled_df)
    ext_results["pooled_external"] = pooled_results
    cohort_meta["pooled_external"] = {
        "label": "Pooled External",
        "filename": "pooled",
        "n": int(len(pooled_df)),
        "n_pos": int(pooled_df["target"].sum()),
        "prevalence": float(pooled_df["target"].mean()),
        "missing_pct": {c: float(pooled_df[c].isna().mean() * 100.0) for c in feature_cols},
        "chol_zero_count": int((pooled_df["chol"] == 0).sum()),
        "chol_zero_pct": float((pooled_df["chol"] == 0).mean() * 100.0),
        "trestbps_zero_count": int((pooled_df["trestbps"] == 0).sum()),
        "trestbps_zero_pct": float((pooled_df["trestbps"] == 0).mean() * 100.0),
        "coverage": pooled_coverage,
    }

    # 7. Section 8: Calibration slope, CITL, and prior-odds recalibration diagnostics
    train_prev_242 = float(y_train.mean())
    p_test_full_lr = pipe_lr_full.predict_proba(X_test)[:, 1]
    p_test_ni_lr = pipe_lr_ni.predict_proba(X_test)[:, 1]
    calibration_diagnostics: dict[str, Any] = {
        "test_61_full_13": evaluate_prior_odds_recalibration(
            y_test_arr, p_test_full_lr, train_prevalence=train_prev_242
        ),
        "test_61_non_invasive_11": evaluate_prior_odds_recalibration(
            y_test_arr, p_test_ni_lr, train_prevalence=train_prev_242
        ),
    }
    ext_frames_with_pooled = {**cohort_frames, "pooled_external": pooled_df}
    for ckey, cframe in ext_frames_with_pooled.items():
        elig_mask_c, X_cln_c, _ = compute_form_coverage_audit(cframe)
        y_c_arr = cframe["target"].to_numpy(dtype=int)
        p_c_cln = pipe_lr_ni.predict_proba(X_cln_c)[:, 1]
        calibration_diagnostics[f"{ckey}_cleaned"] = evaluate_prior_odds_recalibration(
            y_c_arr, p_c_cln, train_prevalence=train_prev_242
        )
        if bool(elig_mask_c.any()):
            p_c_elg = pipe_lr_ni.predict_proba(X_cln_c.loc[elig_mask_c])[:, 1]
            y_c_elg = y_c_arr[elig_mask_c.to_numpy()]
        else:
            p_c_elg = np.array([], dtype=float)
            y_c_elg = np.array([], dtype=int)
        calibration_diagnostics[f"{ckey}_form_eligible_11"] = evaluate_prior_odds_recalibration(
            y_c_elg, p_c_elg, train_prevalence=train_prev_242
        )

    # 7b. Cross-fitted within-cohort intercept recalibration (base model fixed; never exported)
    calibration_diagnostics_cross_fitted: dict[str, Any] = {
        "test_61_full_13": evaluate_cross_fitted_recalibration(
            y_test_arr, p_test_full_lr, train_prevalence=train_prev_242
        ),
        "test_61_non_invasive_11": evaluate_cross_fitted_recalibration(
            y_test_arr, p_test_ni_lr, train_prevalence=train_prev_242
        ),
    }
    for ckey in ("hungarian", "switzerland", "va", "pooled_external"):
        _, X_cln_c, _ = compute_form_coverage_audit(ext_frames_with_pooled[ckey])
        y_c_arr = ext_frames_with_pooled[ckey]["target"].to_numpy(dtype=int)
        p_c_cln = pipe_lr_ni.predict_proba(X_cln_c)[:, 1]
        calibration_diagnostics_cross_fitted[f"{ckey}_cleaned"] = evaluate_cross_fitted_recalibration(
            y_c_arr, p_c_cln, train_prevalence=train_prev_242
        )

    # 8. Section 9: Multi-threshold Wilson ratios & DCA Net Benefit
    threshold_dca_analysis: dict[str, Any] = {
        "test_61_full_13": compute_threshold_dca_curve(y_test_arr, p_test_full_lr),
        "test_61_non_invasive_11": compute_threshold_dca_curve(y_test_arr, p_test_ni_lr),
    }
    for ckey in ("hungarian", "switzerland", "va"):
        _, X_cln_c, _ = compute_form_coverage_audit(cohort_frames[ckey])
        p_c_cln = pipe_lr_ni.predict_proba(X_cln_c)[:, 1]
        threshold_dca_analysis[f"{ckey}_cleaned"] = compute_threshold_dca_curve(
            cohort_frames[ckey]["target"].to_numpy(dtype=int), p_c_cln
        )

    # 9. Section 10: Leave-One-Center-Out (4 UCI Hospitals)
    all_4_centers = {"cleveland": df_full, **cohort_frames}
    loco_cv = run_loco_cv_4_centers(all_4_centers)

    # 10. Section 11: Imputation Strategy Sensitivity
    imputation_sensitivity = evaluate_imputation_sensitivity(
        X_all, y_all, X_train, y_train, all_4_centers, cohort_frames, cv_10x5, nested_cv
    )

    # 11. Section 12: Interpretable Model Complexity Benchmark (Nested 10x5 CV)
    complexity_benchmark = run_model_complexity_benchmark(
        X_all, y_all, cv_10x5, nested_cv
    )

    external_cohorts_prov = {
        ckey: {
            "filename": cohort_meta[ckey]["filename"],
            "n_rows": int(cohort_meta[ckey]["n"]),
            "normalized_sha256": str(cohort_meta[ckey]["raw_audit"]["normalized_sha256"]),
        }
        for ckey in ("hungarian", "switzerland", "va")
    }

    metrics = {
        "provenance": build_provenance_record(
            DATA_CSV,
            best_c_map={
                "full_13": best_c_full,
                "non_invasive_11": best_c_ni,
            },
            sklearn_version=sklearn.__version__,
            model_evaluated="non_invasive_11",
            external_cohorts=external_cohorts_prov,
        ),
        "metric_definitions": {
            "target_label": (
                "Cross-sectional concurrent UCI angiographic stenosis label (num > 0) at evaluation time; "
                "contains no temporal follow-up horizon for predicting future heart disease onset."
            ),
            "average_precision": (
                "sklearn.metrics.average_precision_score(y_true, y_prob); legacy JSON key 'pr_auc' is an identical alias."
            ),
            "ece_10bin": ECE_DEFINITION,
            "fold_range_95": (
                "Empirical 2.5-97.5% dispersion across 50 overlapping CV splits; NOT an independent population CI."
            ),
            "threshold_0_5_wilson": (
                "Exact Wilson 95% score intervals around sensitivity, specificity, PPV, and NPV at cutoff 0.50 with exact numerators/denominators."
            ),
            "bootstrap_uncertainty": {
                "method": "record_level_percentile_bootstrap",
                "n_resamples": BOOTSTRAP_RESAMPLES,
                "seed": BOOTSTRAP_SEED,
                "ci_level": 0.95,
            },
            "content_sha256": (
                "Canonical JSON SHA-256 checksum over report scientific contents (excluding 'content_sha256'); "
                "detects accidental edits or number drift, and is NOT a cryptographic anti-tampering signature."
            ),
        },
        "dataset": {
            "cleveland_n": int(len(df_full)),
            "cleveland_pos": int(df_full["target"].sum()),
            "cleveland_prevalence": float(df_full["target"].mean()),
            "train_n": int(len(X_train)),
            "test_n": int(len(X_test)),
            "random_state": RANDOM_STATE,
            "cleveland_raw_audit": cleveland_audit,
        },
        "grid_search_train_242": grid_summary,
        "repeated_cv_10x5_all_303": repeated_cv,
        "nested_cv_10x5_all_303": nested_cv,
        "test_61": test_61,
        "test_61_auto_route": test_61_auto_route,
        "split_brain_rf_vs_logreg": split_brain,
        "mode_imputation_false_reassurance_trap": imputation_trap,
        "collinearity_and_referral_bias": collinearity,
        "external_validation": {
            "model_evaluated": "non_invasive_11",
            "zero_retraining": True,
            "cohorts": cohort_meta,
            "results": ext_results,
        },
        "calibration_diagnostics": calibration_diagnostics,
        "calibration_diagnostics_cross_fitted": calibration_diagnostics_cross_fitted,
        "threshold_dca_analysis": threshold_dca_analysis,
        "loco_cv_4_centers": loco_cv,
        "imputation_sensitivity": imputation_sensitivity,
        "model_complexity_benchmark": complexity_benchmark,
    }
    metrics["content_sha256"] = compute_report_content_sha256(metrics)

    write_text_lf(metrics_json_path, json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    write_text_lf(report_md_path, render_markdown_report(metrics))

    def _f4_opt(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.4f}"

    def _f3_opt(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.3f}"

    print(f"wrote {metrics_json_path}")
    print(f"wrote {report_md_path}")
    print(f"full_13 C={best_c_full} train_5cv={grid_summary['full_13']['best_cv_auc_mean']:.4f}")
    print(f"non_invasive_11 C={best_c_ni} train_5cv={grid_summary['non_invasive_11']['best_cv_auc_mean']:.4f}")
    for key in ["logreg_full_13", "rf_full_13", "logreg_non_invasive_11"]:
        m = repeated_cv[key]
        print(
            f"10x5 CV {key}: AUC={m['roc_auc']['mean']:.4f}+/-{m['roc_auc']['std']:.4f} "
            f"Brier={m['brier']['mean']:.4f} ECE={m['ece_10bin']['mean']:.4f} "
            f"LogLoss={m['log_loss']['mean']:.4f}"
        )
    print(
        f"Nested 10x5 CV: full_13 AUC={nested_cv['logreg_full_13']['roc_auc']['mean']:.4f}+/-"
        f"{nested_cv['logreg_full_13']['roc_auc']['std']:.4f} | "
        f"non_invasive_11 AUC={nested_cv['logreg_non_invasive_11']['roc_auc']['mean']:.4f}+/-"
        f"{nested_cv['logreg_non_invasive_11']['roc_auc']['std']:.4f}"
    )
    print(
        f"test_61 auto route: routes={test_61_auto_route['route_counts']} "
        f"AUC={_f4_opt(test_61_auto_route['evaluation']['roc_auc'])} "
        f"Brier={_f4_opt(test_61_auto_route['evaluation']['brier'])}"
    )
    print(
        f"Mode trap shift: {imputation_trap['combined_healthy_mode_log_odds_shift']:.4f} "
        f"(test_pos naive recall={imputation_trap['test_61_positives_with_ca_thal_masked']['naive_mode_imputed_full_13_recall']:.4f} "
        f"vs non_inv recall={imputation_trap['test_61_positives_with_ca_thal_masked']['safe_non_invasive_11_recall']:.4f})"
    )
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        r_raw = ext_results[key]["raw"]
        r_cln = ext_results[key]["impossible_zeros_as_nan"]
        r_elg = ext_results[key]["form_eligible_11"]
        print(
            f"External {key}: N={r_raw['n']} prev={_f3_opt(r_raw['prevalence'])} | "
            f"raw AUC={_f4_opt(r_raw['roc_auc'])} | clean AUC={_f4_opt(r_cln['roc_auc'])} | "
            f"eligible ({r_elg['n']}/{r_raw['n']}) AUC={_f4_opt(r_elg['roc_auc'])}"
        )


if __name__ == "__main__":
    main()
