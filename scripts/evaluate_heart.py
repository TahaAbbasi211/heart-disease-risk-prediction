"""Scientific validation, calibration, collinearity, and external cohort evaluation.

Run from the project root:
    python scripts/evaluate_heart.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import sklearn
from sklearn.ensemble import RandomForestClassifier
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
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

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
from heart_risk.presets import CLINICAL_PRESETS, DEFAULT_INPUTS  # noqa: E402
from scripts.data_validation import (  # noqa: E402
    CORE_11_COLS,
    compute_form_coverage_audit,
    fetch_or_load_uci_cohort,
    verify_cleveland_reproduction,
)
from scripts.ml_common import (  # noqa: E402
    C_GRID,
    N_ECE_BINS,
    RANDOM_STATE,
    build_provenance_record,
    compute_ece_with_bins,
    make_logreg_pipeline,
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
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42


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
    if p < 0.35:
        return "low"
    if p < 0.65:
        return "moderate"
    return "high"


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
        "**Primary Unbiased Internal Benchmark — Nested `10×5` Repeated Stratified CV:** Inside every one of the `50` outer training splits (`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`), "
        "preprocessing (`median`/`mode` imputation, scaling, one-hot encoding) and inner 5-fold `GridSearchCV` selection of `C` were refitted independently without touching the outer fold.\n\n"
        "> **Interpretation Note on 50-Fold Intervals:** Brackets `[2.5%, 97.5%]` report empirical **fold dispersion** across 50 overlapping splits on `N=303`, **not** an independent confidence interval around population performance."
    )
    add("")
    ncv = metrics["nested_cv_10x5_all_303"]
    cv_rep = metrics["repeated_cv_10x5_all_303"]

    def _fmt_cv(block: dict[str, Any], metric_name: str) -> str:
        d = block[metric_name]
        return f"{d['mean']:.3f} ± {d['std']:.3f} [{d['fold_range_95'][0]:.3f}, {d['fold_range_95'][1]:.3f}]"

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
        b = r["bootstrap_ci"]
        valid_s = f"`{b['n_bootstrap_valid_roc_auc']}` / `{b['n_bootstrap_valid_brier']}`"
        add(
            f"| {label} | {valid_s} | {_fmt_boot(r['roc_auc'], b['roc_auc'])} | "
            f"{_fmt_boot(r['average_precision'], b['average_precision'])} | "
            f"{_fmt_boot(r['brier'], b['brier'])} | {_f4(r['ece_10bin'])} | {_f4(r['log_loss'])} |"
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
        add(
            f"| {label} | `{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']}` | "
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
    rel_f = t61["logreg_full_13"]["reliability_10bin"]
    rel_n = t61["logreg_non_invasive_11"]["reliability_10bin"]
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
        elig_prev = "N/A" if cov["eligible_prevalence"] is None else f"{cov['eligible_prevalence']:.3f}"
        add(
            f"| {c['label']} | {cov['n_total']} ({cov['n_pos']}+ / {cov['n_neg']}- / {cov['prevalence']:.3f}) | "
            f"{cov['n_complete_11']} ({cov['pct_complete_11']:.1f}%) | "
            f"{cov['n_eligible_11']}/{cov['n_total']} ({cov['pct_eligible_11']:.1f}% · {cov['eligible_n_pos']}+ / {cov['eligible_n_neg']}- · {elig_prev}) | "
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
            b = r["bootstrap_ci"]
            valid_s = f"`{b['n_bootstrap_valid_roc_auc']}` / `{b['n_bootstrap_valid_brier']}`"
            pred_obs = (
                "N/A (empty subset)"
                if r["mean_pred_prob"] is None or r["prevalence"] is None
                else f"{_f3(r['mean_pred_prob'])} vs {_f3(r['prevalence'])}"
            )
            add(
                f"| {label} | {vlabel} | {r['n']} ({r['n_pos']}+ / {r['n_neg']}-) | {valid_s} | "
                f"{_fmt_boot(r['roc_auc'], b['roc_auc'])} | {_fmt_boot(r['average_precision'], b['average_precision'])} | "
                f"{_fmt_boot(r['brier'], b['brier'])} | {_f4(r['ece_10bin'])} | {_f4(r['log_loss'])} | {pred_obs} |"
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
    va_prev = ext["cohorts"]["va"]["prevalence"]
    cle_prev = metrics["dataset"]["cleveland_prevalence"]
    swz_mean_p = ext["results"]["switzerland"]["impossible_zeros_as_nan"]["mean_pred_prob"]
    va_mean_p = ext["results"]["va"]["impossible_zeros_as_nan"]["mean_pred_prob"]
    pool_raw_auc = ext["results"]["pooled_external"]["raw"]["roc_auc"]
    pool_cln_auc = ext["results"]["pooled_external"]["impossible_zeros_as_nan"]["roc_auc"]
    pool_elig_auc = ext["results"]["pooled_external"]["form_eligible_11"]["roc_auc"]
    pool_elig_n = ext["cohorts"]["pooled_external"]["coverage"]["n_eligible_11"]
    pool_n = ext["cohorts"]["pooled_external"]["coverage"]["n_total"]
    add("### 7e. Interpretation of Switzerland Gap, Data Scarcity, Pooling Limits & Selection Bias")
    add("")
    add(
        f"- **Calibration vs. Ranking Discrimination in Switzerland (`N={swz_pos + swz_neg}`, `{swz_pos}+ / {swz_neg}-`):** "
        f"In Switzerland, ranking discrimination (`ROC-AUC = {_f4(swz_auc)}`, wide bootstrap CI due to having only **`{swz_neg}` negative patients**) is distinct from probability calibration: "
        f"the uncalibrated mean model output is **`{swz_mean_p:.1%}`** whereas the observed positive label share is **`{swz_prev:.1%}`** (a gap exceeding 30 percentage points). "
        f"Zero rows (`0/123`) qualify under `form_eligible_11` because `100%` record `chol = 0` (`-> NaN`), and `11` rows also carry negative `oldpeak`. Candidate contributors include severe referral base-rate shift (`{swz_prev:.1%}` vs Cleveland `{cle_prev:.1%}`), `100%` cholesterol missingness/imputation, potential site-specific measurement/coding differences, and applying Cleveland's prior intercept without local recalibration — **these observational findings do not isolate a single causal factor without targeted sensitivity experiments**.\n"
        f"- **Small Negative-Class Sizes & Scarcity:** Small negative counts (`8` in Switzerland, `10` in VA `form_eligible_11`, `27` in Hungarian `form_eligible_11`, and empty `0/123` in Switzerland eligible) inflate confidence-interval widths on Specificity, NPV, and bootstrap ROC-AUC. Undefined cells (`0/0` or single-class/empty slices) are reported explicitly as `N/A`.\n"
        f"- **Non-Causality of Coverage/Variant Differences & Pooling Limits:** Pooling three heterogeneous referral centers (`36.1%` Hungarian, `93.5%` Switzerland, `74.5%` VA) can artificially raise pooled ROC-AUC (`{pool_cln_auc:.4f}` cleaned vs `{hun_auc:.4f}` / `{_f4(swz_auc)}` / `{_f4(ext['results']['va']['impossible_zeros_as_nan']['roc_auc'])}`) via between-hospital prevalence separation. "
        f"Likewise, restricting to `{pool_elig_n}/{pool_n}` form-eligible rows shifts pooled ROC-AUC from `{pool_cln_auc:.4f}` to `{_f4(pool_elig_auc)}` due to **differential hospital dropout and case-mix selection** (Switzerland drops out `0/123`; Hungarian loses mostly lower-risk missing-`slope` rows), **not** as a causal measure of imputation efficacy."
    )
    add("")
    return "\n".join(lines)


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
        n_jobs=-1,
    ).fit(X_train, y_train)
    best_c_full = float(gs_full.best_params_["model__C"])
    best_idx_full = int(gs_full.best_index_)

    gs_ni = GridSearchCV(
        make_logreg_pipeline(CAT_COLS_NON_INVASIVE, 1.0),
        {"model__C": C_GRID},
        cv=cv_5,
        scoring="roc_auc",
        n_jobs=-1,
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

    metrics = {
        "provenance": build_provenance_record(
            DATA_CSV,
            best_c_map={
                "full_13": best_c_full,
                "non_invasive_11": best_c_ni,
            },
            sklearn_version=sklearn.__version__,
            model_evaluated="non_invasive_11",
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
        "split_brain_rf_vs_logreg": split_brain,
        "mode_imputation_false_reassurance_trap": imputation_trap,
        "collinearity_and_referral_bias": collinearity,
        "external_validation": {
            "model_evaluated": "non_invasive_11",
            "zero_retraining": True,
            "cohorts": cohort_meta,
            "results": ext_results,
        },
    }

    metrics_json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_md_path.write_text(render_markdown_report(metrics), encoding="utf-8")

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
        f"Mode trap shift: {imputation_trap['combined_healthy_mode_log_odds_shift']:.4f} "
        f"(test_pos naive recall={imputation_trap['test_61_positives_with_ca_thal_masked']['naive_mode_imputed_full_13_recall']:.4f} "
        f"vs non_inv recall={imputation_trap['test_61_positives_with_ca_thal_masked']['safe_non_invasive_11_recall']:.4f})"
    )
    for key in ["hungarian", "switzerland", "va", "pooled_external"]:
        r_raw = ext_results[key]["raw"]
        r_cln = ext_results[key]["impossible_zeros_as_nan"]
        r_elg = ext_results[key]["form_eligible_11"]
        elg_auc_str = "N/A" if r_elg["roc_auc"] is None else f"{r_elg['roc_auc']:.4f}"
        print(
            f"External {key}: N={r_raw['n']} prev={r_raw['prevalence']:.3f} | "
            f"raw AUC={r_raw['roc_auc']:.4f} | clean AUC={r_cln['roc_auc']:.4f} | "
            f"eligible ({r_elg['n']}/{r_raw['n']}) AUC={elg_auc_str}"
        )


if __name__ == "__main__":
    main()
