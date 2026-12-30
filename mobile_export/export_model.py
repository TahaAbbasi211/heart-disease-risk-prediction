"""Export dual-mode Logistic Regression models to schema heart-risk-linear-formula/2.

Exports two self-contained linear models trained strictly on the stratified 80/20
Cleveland training split (random_state=42):
  1. full_13: all 13 clinical features (5 numeric + 8 categorical)
  2. non_invasive_11: 11 non-invasive / standard-workup features (no ca, thal)

Also writes mobile_export/golden_cases.json in schema heart-risk-golden-cases/2
with exact probability, z, intercept, and per-feature delta_z contributions.

Run from the project root:
    python mobile_export/export_model.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

from common import (  # noqa: E402
    CAT_COLS_FULL,
    CAT_COLS_NON_INVASIVE,
    NUM_COLS,
    load_split,
)
from heart_risk.engine import HeartRiskEngine  # noqa: E402
from heart_risk.presets import CLINICAL_PRESETS, DEFAULT_LOW_MAX, DEFAULT_MODERATE_MAX  # noqa: E402
from scripts.data_validation import official_external_cohorts_provenance  # noqa: E402
from scripts.ml_common import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    C_GRID,
    N_ECE_BINS,
    PIPELINE_SPEC_CONFIG,
    RANDOM_STATE,
    build_provenance_record,
    compute_ece,
    extract_mode_spec,
    make_logreg_pipeline,
    verify_provenance_match,
    verify_report_content_sha256,
    write_text_lf,
)

OUT_DIR = Path(__file__).resolve().parent
DATA = ROOT / "data" / "heart.csv"
EVAL_METRICS_JSON = ROOT / "docs" / "evaluation_metrics.json"


def repeated_10x5_summary(cat_cols: list[str], c: float, X_all: pd.DataFrame, y_all: pd.Series) -> dict[str, Any]:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    buckets: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "brier": [],
        "ece_10bin": [],
        "log_loss": [],
    }
    for tr_idx, va_idx in rskf.split(X_all, y_all):
        pipe = make_logreg_pipeline(cat_cols, c)
        pipe.fit(X_all.iloc[tr_idx], y_all.iloc[tr_idx])
        p_va = pipe.predict_proba(X_all.iloc[va_idx])[:, 1]
        y_va = y_all.iloc[va_idx].to_numpy()
        buckets["roc_auc"].append(float(roc_auc_score(y_va, p_va)))
        buckets["pr_auc"].append(float(average_precision_score(y_va, p_va)))
        buckets["brier"].append(float(brier_score_loss(y_va, p_va)))
        buckets["ece_10bin"].append(compute_ece(y_va, p_va, n_bins=N_ECE_BINS))
        buckets["log_loss"].append(float(log_loss(y_va, p_va, labels=[0, 1])))

    out: dict[str, Any] = {
        "cv": "RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)",
        "fold_range_note": (
            "Empirical 2.5-97.5% dispersion across 50 overlapping CV splits; "
            "NOT an independent confidence interval for unseen populations."
        ),
    }
    for metric, vals in buckets.items():
        arr = np.asarray(vals, dtype=float)
        out[metric] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "fold_range_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    out["average_precision"] = dict(out["pr_auc"])
    return out


def export_single_mode(
    mode_name: str,
    description: str,
    cat_cols: list[str],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_all: pd.DataFrame,
    y_all: pd.Series,
) -> tuple[dict[str, Any], Pipeline]:
    cv_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        make_logreg_pipeline(cat_cols, 1.0),
        {"model__C": C_GRID},
        cv=cv_5,
        scoring="roc_auc",
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    best_c = float(gs.best_params_["model__C"])

    pipe = make_logreg_pipeline(cat_cols, best_c)
    pipe.fit(X_train, y_train)

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv_5, scoring="roc_auc")
    rep_cv = repeated_10x5_summary(cat_cols, best_c, X_all, y_all)

    p_test = pipe.predict_proba(X_test)[:, 1]
    y_hat = (p_test >= 0.5).astype(int)
    y_test_arr = y_test.to_numpy()
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_test_arr, y_hat, labels=[0, 1]).ravel()]
    avg_prec = float(average_precision_score(y_test_arr, p_test))
    test_metrics = {
        "n": int(len(y_test_arr)),
        "roc_auc": float(roc_auc_score(y_test_arr, p_test)),
        "average_precision": avg_prec,
        "pr_auc": avg_prec,
        "brier": float(brier_score_loss(y_test_arr, p_test)),
        "ece_10bin": compute_ece(y_test_arr, p_test, n_bins=N_ECE_BINS),
        "log_loss": float(log_loss(y_test_arr, p_test, labels=[0, 1])),
        "recall": float(recall_score(y_test_arr, y_hat)),
        "precision": float(precision_score(y_test_arr, y_hat)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

    core_spec = extract_mode_spec(mode_name, cat_cols, pipe)

    block = {
        "name": mode_name,
        "description": description,
        "n_input_features": len(NUM_COLS) + len(cat_cols),
        "input_features": list(NUM_COLS) + list(cat_cols),
        "numeric_cols": core_spec["numeric_cols"],
        "categorical_cols": core_spec["categorical_cols"],
        "numeric": core_spec["numeric"],
        "categorical": core_spec["categorical"],
        "output_features": core_spec["output_features"],
        "coef": core_spec["coef"],
        "intercept": core_spec["intercept"],
        "metadata": {
            "model": f"LogisticRegression(max_iter=1000, C={best_c})",
            "C": best_c,
            "cv_5fold_train": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "cv_5fold_train_auc": float(cv_auc.mean()),
            "cv_5fold_train_std": float(cv_auc.std()),
            "cv_10x5_repeated": rep_cv,
            "test_61": test_metrics,
            "random_state": RANDOM_STATE,
            "sklearn_version": sklearn.__version__,
        },
    }
    print(
        f"[{mode_name}] C={best_c} | train_5cv={cv_auc.mean():.4f}+/-{cv_auc.std():.4f} | "
        f"10x5_auc={rep_cv['roc_auc']['mean']:.4f} | test_auc={test_metrics['roc_auc']:.4f} | "
        f"out_features={len(core_spec['coef'])}"
    )
    return block, pipe


def linear_explain_and_check(
    spec: dict[str, Any],
    pipe: Pipeline,
    payload: dict[str, float | None],
) -> tuple[float, float, float, dict[str, float]]:
    """Compute exact z, intercept, contributions and assert parity with sklearn."""
    coef = [float(w) for w in spec["coef"]]
    intercept = float(spec["intercept"])
    contributions: dict[str, float] = {}
    offset = 0

    for col in spec["numeric_cols"]:
        stats = spec["numeric"][col]
        raw = payload.get(col)
        val = float(stats["median"]) if raw is None else float(raw)
        x = (val - float(stats["mean"])) / float(stats["scale"])
        contributions[col] = coef[offset] * x
        offset += 1

    for col in spec["categorical_cols"]:
        cat = spec["categorical"][col]
        raw = payload.get(col)
        val = float(cat["mode"]) if raw is None else float(raw)
        dz = 0.0
        for j, category in enumerate(cat["categories"]):
            if val == float(category):
                dz = coef[offset + j]
                break
        contributions[col] = dz
        offset += len(cat["categories"])

    z = intercept + sum(contributions.values())
    prob = (1.0 / (1.0 + math.exp(-z))) if z >= 0 else (math.exp(z) / (1.0 + math.exp(z)))

    frame = pd.DataFrame(
        [{c: (np.nan if payload.get(c) is None else float(payload[c])) for c in (NUM_COLS + CAT_COLS_FULL)}]
    )
    sk_prob = float(pipe.predict_proba(frame)[0, 1])
    if abs(prob - sk_prob) >= 1e-12:
        raise AssertionError(f"Parity error during golden export: {abs(prob - sk_prob)}")
    return prob, z, intercept, contributions


def build_golden_cases(
    models_spec: dict[str, dict[str, Any]],
    pipes: dict[str, Pipeline],
    X_test: pd.DataFrame,
    X_all: pd.DataFrame,
) -> dict[str, Any]:
    """Generate heart-risk-golden-cases/2 covering both full_13 and non_invasive_11."""
    cases: list[dict[str, Any]] = []
    all_cols = NUM_COLS + CAT_COLS_FULL

    def row_to_payload(row: pd.Series, *, drop_invasive: bool = False) -> dict[str, float | None]:
        out = {c: (None if pd.isna(row[c]) else float(row[c])) for c in all_cols}
        if drop_invasive:
            out["ca"] = None
            out["thal"] = None
        return out

    # --- full_13 cases ---
    full_rows: list[tuple[str, dict[str, float | None]]] = []
    for idx, row in X_all.iterrows():
        if row[["ca", "thal"]].isna().any():
            full_rows.append((f"full_13: raw row {idx} with missing invasive value", row_to_payload(row)))
    for idx, row in X_test.head(8).iterrows():
        full_rows.append((f"full_13: test-split row {idx}", row_to_payload(row)))
    unseen_thal = row_to_payload(X_all.iloc[0])
    unseen_thal["thal"] = 5.0
    full_rows.append(("full_13: unseen category thal=5", unseen_thal))

    for name, payload in full_rows:
        prob, z, intercept, contrib = linear_explain_and_check(
            models_spec["full_13"], pipes["full_13"], payload
        )
        cases.append(
            {
                "name": name,
                "mode": "full_13",
                "input": payload,
                "probability": prob,
                "z": z,
                "intercept": intercept,
                "contributions": contrib,
            }
        )

    # --- non_invasive_11 cases ---
    ni_rows: list[tuple[str, dict[str, float | None]]] = []
    for idx, row in X_test.head(8).iterrows():
        ni_rows.append(
            (f"non_invasive_11: test-split row {idx}", row_to_payload(row, drop_invasive=True))
        )

    hi_payload = {
        k: (None if v is None else float(v))
        for k, v in CLINICAL_PRESETS["high_risk_non_invasive"]["inputs"].items()
    }
    ni_rows.append(("non_invasive_11: high-risk symptomatic profile", hi_payload))

    lo_payload = {
        k: (None if v is None else float(v))
        for k, v in CLINICAL_PRESETS["low_risk"]["inputs"].items()
    }
    lo_payload["ca"] = None
    lo_payload["thal"] = None
    ni_rows.append(("non_invasive_11: low-risk profile", lo_payload))

    unseen_cp = row_to_payload(X_all.iloc[0], drop_invasive=True)
    unseen_cp["cp"] = 9.0
    ni_rows.append(("non_invasive_11: unseen category cp=9", unseen_cp))

    missing_chol = row_to_payload(X_test.iloc[0], drop_invasive=True)
    missing_chol["chol"] = None
    ni_rows.append(("non_invasive_11: missing chol (median-imputed)", missing_chol))

    for name, payload in ni_rows:
        prob, z, intercept, contrib = linear_explain_and_check(
            models_spec["non_invasive_11"], pipes["non_invasive_11"], payload
        )
        cases.append(
            {
                "name": name,
                "mode": "non_invasive_11",
                "input": payload,
                "probability": prob,
                "z": z,
                "intercept": intercept,
                "contributions": contrib,
            }
        )

    return {
        "schema_version": 2,
        "format": "heart-risk-golden-cases/2",
        "note": (
            "Exact probabilities, log-odds z, intercept, and per-input delta_z contributions "
            "verified against scikit-learn (< 1e-12) for both full_13 and non_invasive_11."
        ),
        "tolerance": 1e-12,
        "cases": cases,
    }


_REQUIRED_EXTERNAL_COHORTS = ("hungarian", "switzerland", "va", "pooled_external")
_UNIT_INTERVAL_METRICS = (
    "roc_auc",
    "average_precision",
    "pr_auc",
    "brier",
    "ece_10bin",
    "mean_pred_prob",
    "prevalence",
)


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_unit_metric(val: Any, context: str) -> float:
    if not _is_finite_number(val):
        raise ValueError(f"{context}: expected finite numeric metric, got {val!r}.")
    fval = float(val)
    if fval < 0.0 or fval > 1.0:
        raise ValueError(f"{context}: metric value {fval!r} is outside valid range [0.0, 1.0].")
    return fval


def _check_nonneg_metric(val: Any, context: str) -> float:
    if not _is_finite_number(val):
        raise ValueError(f"{context}: expected finite non-negative numeric metric, got {val!r}.")
    fval = float(val)
    if fval < 0.0:
        raise ValueError(f"{context}: log_loss {fval!r} cannot be negative.")
    return fval


def _validate_bootstrap_block(boot: Any, context: str) -> None:
    if boot is None:
        return
    if not isinstance(boot, dict):
        raise ValueError(f"{context}: bootstrap_ci must be a dict or null.")
    for mkey in ("roc_auc", "average_precision", "pr_auc", "brier"):
        entry = boot.get(mkey)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{context}.{mkey}: bootstrap entry must be a dict or null.")
        ci = entry.get("ci_95")
        if ci is None:
            continue
        if not isinstance(ci, list) or len(ci) != 2:
            raise ValueError(f"{context}.{mkey}.ci_95: expected [lo, hi], got {ci!r}.")
        lo = _check_unit_metric(ci[0], f"{context}.{mkey}.ci_95[0]")
        hi = _check_unit_metric(ci[1], f"{context}.{mkey}.ci_95[1]")
        if lo > hi:
            raise ValueError(f"{context}.{mkey}.ci_95: inverted interval [{lo}, {hi}].")


def _validate_metric_variant(
    var: Any,
    context: str,
    *,
    expected_n: int | None = None,
    expected_n_pos: int | None = None,
    expected_n_neg: int | None = None,
) -> None:
    if not isinstance(var, dict):
        raise ValueError(f"{context}: expected dict, got {type(var).__name__}.")

    n_val = var.get("n")
    n_pos = var.get("n_pos")
    n_neg = var.get("n_neg")
    if n_val is not None:
        if not _is_non_bool_int(n_val) or n_val < 0:
            raise ValueError(f"{context}.n: expected non-negative int, got {n_val!r}.")
        if expected_n is not None and n_val != expected_n:
            raise ValueError(f"{context}.n ({n_val}) != cohort expected ({expected_n}).")
    if n_pos is not None:
        if not _is_non_bool_int(n_pos) or n_pos < 0:
            raise ValueError(f"{context}.n_pos: expected non-negative int, got {n_pos!r}.")
        if expected_n_pos is not None and n_pos != expected_n_pos:
            raise ValueError(f"{context}.n_pos ({n_pos}) != cohort expected ({expected_n_pos}).")
    if n_neg is not None:
        if not _is_non_bool_int(n_neg) or n_neg < 0:
            raise ValueError(f"{context}.n_neg: expected non-negative int, got {n_neg!r}.")
        if expected_n_neg is not None and n_neg != expected_n_neg:
            raise ValueError(f"{context}.n_neg ({n_neg}) != cohort expected ({expected_n_neg}).")
    if n_val is not None and n_pos is not None and n_neg is not None:
        if n_pos + n_neg != n_val:
            raise ValueError(
                f"{context}: impossible class sum n_pos ({n_pos}) + n_neg ({n_neg}) != n ({n_val})."
            )

    if n_val == 0:
        for nullable_key in (
            "roc_auc",
            "average_precision",
            "pr_auc",
            "brier",
            "ece_10bin",
            "log_loss",
            "mean_pred_prob",
            "confusion_matrix",
        ):
            if var.get(nullable_key) is not None:
                raise ValueError(
                    f"{context}.{nullable_key}: empty cohort (n==0) must report None, got {var.get(nullable_key)!r}."
                )
        _validate_bootstrap_block(var.get("bootstrap_ci"), f"{context}.bootstrap_ci")
        return

    for mkey in _UNIT_INTERVAL_METRICS:
        if mkey in var and var[mkey] is not None:
            _check_unit_metric(var[mkey], f"{context}.{mkey}")
    if "log_loss" in var and var["log_loss"] is not None:
        _check_nonneg_metric(var["log_loss"], f"{context}.log_loss")

    has_ap = "average_precision" in var
    has_pr = "pr_auc" in var
    if not has_ap and not has_pr:
        raise ValueError(f"{context}: must provide 'average_precision' or 'pr_auc'.")
    if has_ap and has_pr:
        ap_v = var["average_precision"]
        pr_v = var["pr_auc"]
        if (ap_v is None) != (pr_v is None):
            raise ValueError(
                f"{context}: contradictory nullable average_precision ({ap_v!r}) vs pr_auc ({pr_v!r})."
            )
        if ap_v is not None and abs(float(ap_v) - float(pr_v)) > 1e-12:
            raise ValueError(
                f"{context}: contradictory average_precision ({ap_v!r}) != pr_auc ({pr_v!r})."
            )

    cm = var.get("confusion_matrix")
    if cm is not None:
        if not isinstance(cm, dict):
            raise ValueError(f"{context}.confusion_matrix: expected dict or null.")
        for ck in ("tn", "fp", "fn", "tp"):
            if not _is_non_bool_int(cm.get(ck)) or cm[ck] < 0:
                raise ValueError(f"{context}.confusion_matrix.{ck}: invalid count {cm.get(ck)!r}.")
        cm_total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
        if n_val is not None and cm_total != n_val:
            raise ValueError(f"{context}.confusion_matrix sum ({cm_total}) != n ({n_val}).")
        if n_pos is not None and (cm["tp"] + cm["fn"]) != n_pos:
            raise ValueError(f"{context}.confusion_matrix tp+fn != n_pos ({n_pos}).")
        if n_neg is not None and (cm["tn"] + cm["fp"]) != n_neg:
            raise ValueError(f"{context}.confusion_matrix tn+fp != n_neg ({n_neg}).")

    _validate_bootstrap_block(var.get("bootstrap_ci"), f"{context}.bootstrap_ci")


def validate_evaluation_report(
    eval_data: Any,
    *,
    expected_provenance: dict[str, Any] | None = None,
    require_content_sha256: bool = True,
) -> None:
    """Strictly validate evaluation report checksum, provenance, schema & internal consistency."""
    if not isinstance(eval_data, dict):
        raise ValueError("Evaluation report must be a JSON object.")

    if require_content_sha256 or "content_sha256" in eval_data:
        verify_report_content_sha256(eval_data)

    if expected_provenance is not None:
        verify_provenance_match(eval_data.get("provenance"), expected_provenance)

    ext = eval_data.get("external_validation")
    if ext is not None:
        if not isinstance(ext, dict):
            raise ValueError("external_validation must be a JSON object.")
        expected_mode = (
            expected_provenance["model_evaluated"]
            if expected_provenance is not None
            else (eval_data.get("provenance") or {}).get("model_evaluated", "non_invasive_11")
        )
        if ext.get("model_evaluated") != expected_mode:
            raise ValueError(
                f"external_validation.model_evaluated={ext.get('model_evaluated')!r} != {expected_mode!r}."
            )
        if ext.get("zero_retraining") is not True:
            raise ValueError(
                f"external_validation.zero_retraining must be True, got {ext.get('zero_retraining')!r}."
            )

        cohorts = ext.get("cohorts")
        results = ext.get("results")
        if not isinstance(cohorts, dict) or not isinstance(results, dict):
            raise ValueError("external_validation must contain dict 'cohorts' and 'results'.")

        missing_c = [k for k in _REQUIRED_EXTERNAL_COHORTS if k not in cohorts or k not in results]
        if missing_c:
            raise ValueError(f"external_validation missing required cohorts: {missing_c}.")

        for ckey in _REQUIRED_EXTERNAL_COHORTS:
            meta = cohorts[ckey]
            res_block = results[ckey]
            if not isinstance(meta, dict) or not isinstance(res_block, dict):
                raise ValueError(f"external_validation.{ckey}: cohort/results must be dicts.")
            n = meta.get("n")
            n_pos = meta.get("n_pos")
            if not _is_non_bool_int(n) or n <= 0:
                raise ValueError(f"external_validation.cohorts.{ckey}.n invalid: {n!r}.")
            if not _is_non_bool_int(n_pos) or not (0 <= n_pos <= n):
                raise ValueError(f"external_validation.cohorts.{ckey}.n_pos invalid: {n_pos!r} for n={n}.")
            prev = _check_unit_metric(meta.get("prevalence"), f"external_validation.cohorts.{ckey}.prevalence")
            if abs(prev - (n_pos / n)) > 1e-9:
                raise ValueError(
                    f"external_validation.cohorts.{ckey}.prevalence ({prev}) != n_pos/n ({n_pos/n})."
                )
            n_neg = n - n_pos

            cov = meta.get("coverage")
            if cov is not None:
                if not isinstance(cov, dict):
                    raise ValueError(f"external_validation.cohorts.{ckey}.coverage must be a dict.")
                cov_n = cov.get("n_total")
                cov_pos = cov.get("n_pos")
                cov_neg = cov.get("n_neg")
                cov_comp = cov.get("n_complete_11")
                cov_elig = cov.get("n_eligible_11")
                cov_ep = cov.get("eligible_n_pos")
                cov_en = cov.get("eligible_n_neg")
                cov_exc = cov.get("n_excluded")
                for fn, fv in (
                    ("n_total", cov_n),
                    ("n_pos", cov_pos),
                    ("n_neg", cov_neg),
                    ("n_complete_11", cov_comp),
                    ("n_eligible_11", cov_elig),
                    ("eligible_n_pos", cov_ep),
                    ("eligible_n_neg", cov_en),
                    ("n_excluded", cov_exc),
                ):
                    if not _is_non_bool_int(fv) or fv < 0:
                        raise ValueError(f"{ckey}.coverage.{fn}: invalid int {fv!r}.")
                if cov_n != n or cov_pos != n_pos or cov_pos + cov_neg != cov_n:
                    raise ValueError(f"{ckey}.coverage cohort total/class count mismatch.")
                if not (0 <= cov_elig <= cov_comp <= cov_n):
                    raise ValueError(
                        f"{ckey}.coverage invalid counts: eligible={cov_elig}, complete={cov_comp}, total={cov_n}."
                    )
                if cov_ep + cov_en != cov_elig:
                    raise ValueError(f"{ckey}.coverage eligible_n_pos + eligible_n_neg != n_eligible_11.")
                if cov_exc != cov_n - cov_elig:
                    raise ValueError(f"{ckey}.coverage n_excluded != n_total - n_eligible_11.")
                me = cov.get("mutually_exclusive_exclusions")
                if not isinstance(me, dict) or sum(me.values()) != cov_exc:
                    raise ValueError(f"{ckey}.coverage mutually_exclusive_exclusions sum mismatch.")
                if cov_elig == 0 and cov.get("eligible_prevalence") is not None:
                    raise ValueError(f"{ckey}.coverage eligible_prevalence must be None when n_eligible_11==0.")

            for req_v in ("raw", "impossible_zeros_as_nan"):
                if req_v not in res_block:
                    raise ValueError(f"external_validation.results.{ckey} missing '{req_v}'.")
                _validate_metric_variant(
                    res_block[req_v],
                    f"external_validation.results.{ckey}.{req_v}",
                    expected_n=n,
                    expected_n_pos=n_pos,
                    expected_n_neg=n_neg,
                )
            if "form_eligible_11" in res_block:
                exp_el_n = cov["n_eligible_11"] if isinstance(cov, dict) else None
                exp_el_p = cov["eligible_n_pos"] if isinstance(cov, dict) else None
                exp_el_g = cov["eligible_n_neg"] if isinstance(cov, dict) else None
                _validate_metric_variant(
                    res_block["form_eligible_11"],
                    f"external_validation.results.{ckey}.form_eligible_11",
                    expected_n=exp_el_n,
                    expected_n_pos=exp_el_p,
                    expected_n_neg=exp_el_g,
                )

        # Pooled cohort consistency against the three center cohorts
        sum_n = sum(cohorts[c]["n"] for c in ("hungarian", "switzerland", "va"))
        sum_pos = sum(cohorts[c]["n_pos"] for c in ("hungarian", "switzerland", "va"))
        if cohorts["pooled_external"]["n"] != sum_n or cohorts["pooled_external"]["n_pos"] != sum_pos:
            raise ValueError(
                f"pooled_external totals ({cohorts['pooled_external']['n']}, {cohorts['pooled_external']['n_pos']}) "
                f"!= center sum ({sum_n}, {sum_pos})."
            )
        if all(isinstance(cohorts[c].get("coverage"), dict) for c in _REQUIRED_EXTERNAL_COHORTS):
            sum_elig = sum(cohorts[c]["coverage"]["n_eligible_11"] for c in ("hungarian", "switzerland", "va"))
            if cohorts["pooled_external"]["coverage"]["n_eligible_11"] != sum_elig:
                raise ValueError(
                    f"pooled_external n_eligible_11 ({cohorts['pooled_external']['coverage']['n_eligible_11']}) != sum ({sum_elig})."
                )


def _compact_variant_metrics(res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact nullable-safe metrics and optional bootstrap CIs from an eval result."""
    ap = res.get("average_precision", res.get("pr_auc"))
    out: dict[str, Any] = {
        "roc_auc": res.get("roc_auc"),
        "average_precision": ap,
        "pr_auc": res.get("pr_auc", ap),
        "brier": res.get("brier"),
        "ece_10bin": res.get("ece_10bin"),
        "log_loss": res.get("log_loss"),
        "mean_pred_prob": res.get("mean_pred_prob"),
    }
    if "n" in res:
        out["n"] = res["n"]
    if "n_pos" in res:
        out["n_pos"] = res["n_pos"]
    if "n_neg" in res:
        out["n_neg"] = res["n_neg"]
    boot = res.get("bootstrap_ci")
    if isinstance(boot, dict):
        ap_ci_obj = boot.get("average_precision") if isinstance(boot.get("average_precision"), dict) else boot.get("pr_auc")
        out["bootstrap_ci"] = {
            "seed": boot.get("seed"),
            "n_bootstrap_requested": boot.get("n_bootstrap_requested"),
            "n_bootstrap_valid_roc_auc": boot.get("n_bootstrap_valid_roc_auc"),
            "n_bootstrap_valid_brier": boot.get("n_bootstrap_valid_brier"),
            "roc_auc_ci_95": (boot.get("roc_auc") or {}).get("ci_95")
            if isinstance(boot.get("roc_auc"), dict)
            else None,
            "average_precision_ci_95": ap_ci_obj.get("ci_95")
            if isinstance(ap_ci_obj, dict)
            else None,
            "brier_ci_95": (boot.get("brier") or {}).get("ci_95")
            if isinstance(boot.get("brier"), dict)
            else None,
        }
    return out


def _read_and_validate_eval_data(
    *,
    expected_provenance: dict[str, Any] | None = None,
    eval_metrics_path: Path = EVAL_METRICS_JSON,
    allow_missing_external: bool = False,
    require_content_sha256: bool = True,
) -> dict[str, Any] | None:
    if not eval_metrics_path.exists():
        if allow_missing_external:
            return None
        raise FileNotFoundError(
            f"Missing {eval_metrics_path}. Run 'python scripts/evaluate_heart.py' first "
            "or pass --allow-missing-external to export without external validation."
        )

    try:
        eval_data = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON in {eval_metrics_path}: {exc}") from exc

    # Existing files must ALWAYS pass integrity, provenance & structural validation —
    # --allow-missing-external never bypasses validation for a present incompatible/corrupt file.
    validate_evaluation_report(
        eval_data,
        expected_provenance=expected_provenance,
        require_content_sha256=require_content_sha256,
    )

    ext = eval_data.get("external_validation")
    if not ext:
        if allow_missing_external:
            return None
        raise RuntimeError(
            f"{eval_metrics_path} does not contain 'external_validation'. "
            "Re-run 'python scripts/evaluate_heart.py' or pass --allow-missing-external."
        )
    return eval_data


def _extract_external_summary_from_eval_data(eval_data: dict[str, Any]) -> dict[str, Any]:
    ext = eval_data["external_validation"]
    summary: dict[str, Any] = {
        "model_evaluated": ext["model_evaluated"],
        "zero_retraining": ext["zero_retraining"],
        "cohorts": {},
    }
    for key in _REQUIRED_EXTERNAL_COHORTS:
        meta = ext["cohorts"][key]
        res_block = ext["results"][key]
        cohort_entry: dict[str, Any] = {
            "label": meta["label"],
            "n": meta["n"],
            "n_pos": meta["n_pos"],
            "prevalence": meta["prevalence"],
            "chol_zero_count": meta["chol_zero_count"],
            "trestbps_zero_count": meta["trestbps_zero_count"],
            "raw": _compact_variant_metrics(res_block["raw"]),
            "impossible_zeros_as_nan": _compact_variant_metrics(
                res_block["impossible_zeros_as_nan"]
            ),
        }
        cov = meta.get("coverage")
        if isinstance(cov, dict):
            cohort_entry["n_neg"] = cov.get("n_neg")
            cohort_entry["n_complete_11"] = cov.get("n_complete_11")
            cohort_entry["n_eligible_11"] = cov.get("n_eligible_11")
            cohort_entry["eligible_n_pos"] = cov.get("eligible_n_pos")
            cohort_entry["eligible_n_neg"] = cov.get("eligible_n_neg")
            cohort_entry["eligible_prevalence"] = cov.get("eligible_prevalence")
        if "form_eligible_11" in res_block:
            cohort_entry["form_eligible_11"] = _compact_variant_metrics(
                res_block["form_eligible_11"]
            )
        summary["cohorts"][key] = cohort_entry
    return summary


def load_external_validation_summary(
    *,
    expected_provenance: dict[str, Any] | None = None,
    eval_metrics_path: Path = EVAL_METRICS_JSON,
    allow_missing_external: bool = False,
    require_content_sha256: bool = True,
) -> dict[str, Any] | None:
    """Read, provenance-verify, and strictly validate external validation metrics."""
    eval_data = _read_and_validate_eval_data(
        expected_provenance=expected_provenance,
        eval_metrics_path=eval_metrics_path,
        allow_missing_external=allow_missing_external,
        require_content_sha256=require_content_sha256,
    )
    if eval_data is None:
        return None
    return _extract_external_summary_from_eval_data(eval_data)


def write_export_artifacts_atomic(
    model_json: dict[str, Any],
    golden_json: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Stage both artifacts in output_dir temp files, validate parity < 1e-12, then os.replace."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_text = json.dumps(model_json, indent=2, allow_nan=False) + "\n"
    golden_text = json.dumps(golden_json, indent=2, allow_nan=False) + "\n"

    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".export_stage_") as stage_dir:
        stage = Path(stage_dir)
        tmp_model = stage / "model.json"
        tmp_golden = stage / "golden_cases.json"
        write_text_lf(tmp_model, model_text)
        write_text_lf(tmp_golden, golden_text)

        staged_engine = HeartRiskEngine.from_json_file(tmp_model)
        staged_golden = json.loads(tmp_golden.read_text(encoding="utf-8"))
        tol = float(staged_golden.get("tolerance", 1e-12))
        if tol > 1e-12:
            raise ValueError(f"Exported golden tolerance {tol} exceeds required 1e-12.")
        for case in staged_golden["cases"]:
            res = staged_engine.predict_research(case["input"], mode=case["mode"])
            if abs(res.probability - float(case["probability"])) >= tol:
                raise ValueError(f"Staged golden case probability mismatch: {case['name']}")
            if abs(res.z - float(case["z"])) >= tol:
                raise ValueError(f"Staged golden case z mismatch: {case['name']}")
            cmap = res.contribution_map()
            for col, exp_dz in case["contributions"].items():
                if abs(cmap[col] - float(exp_dz)) >= tol:
                    raise ValueError(f"Staged golden delta_z mismatch: {case['name']}.{col}")

        out_path = output_dir / "model.json"
        golden_path = output_dir / "golden_cases.json"
        os.replace(tmp_model, out_path)
        os.replace(tmp_golden, golden_path)
        return out_path, golden_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export dual-mode model.json v2 and golden_cases.json v2.")
    parser.add_argument(
        "--allow-missing-external",
        action="store_true",
        help="Allow exporting model.json when docs/evaluation_metrics.json is absent.",
    )
    parser.add_argument(
        "--eval-metrics",
        type=Path,
        default=EVAL_METRICS_JSON,
        help="Path to evaluation_metrics.json generated by scripts/evaluate_heart.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT_DIR,
        help="Destination directory for model.json and golden_cases.json.",
    )
    args = parser.parse_args(argv)

    eval_metrics_path = args.eval_metrics.resolve()
    output_dir = args.output_dir.resolve()

    df_full = pd.read_csv(DATA)
    X_all = df_full.drop(columns="target")
    y_all = df_full["target"]
    X_train, X_test, y_train, y_test = load_split(str(DATA))
    print(f"train={X_train.shape}  test={X_test.shape}  sklearn={sklearn.__version__}")

    full_block, pipe_full = export_single_mode(
        "full_13",
        "13-feature Cleveland Logistic Regression (5 numeric + 8 categorical including ca and thal).",
        CAT_COLS_FULL,
        X_train,
        X_test,
        y_train,
        y_test,
        X_all,
        y_all,
    )
    ni_block, pipe_ni = export_single_mode(
        "non_invasive_11",
        "11-feature non-invasive Cleveland Logistic Regression (5 numeric + 6 categorical; excludes ca and thal).",
        CAT_COLS_NON_INVASIVE,
        X_train,
        X_test,
        y_train,
        y_test,
        X_all,
        y_all,
    )

    best_c_map = {
        "full_13": float(full_block["metadata"]["C"]),
        "non_invasive_11": float(ni_block["metadata"]["C"]),
    }
    expected_provenance = build_provenance_record(
        DATA,
        best_c_map=best_c_map,
        sklearn_version=sklearn.__version__,
        model_evaluated="non_invasive_11",
        external_cohorts=official_external_cohorts_provenance(),
    )
    verified_eval = _read_and_validate_eval_data(
        expected_provenance=expected_provenance,
        eval_metrics_path=eval_metrics_path,
        allow_missing_external=bool(args.allow_missing_external),
    )
    ext_summary = (
        _extract_external_summary_from_eval_data(verified_eval)
        if verified_eval is not None
        else None
    )
    if verified_eval is not None:
        nested_all = verified_eval.get("nested_cv_10x5_all_303", {})
        t61_all = verified_eval.get("test_61", {})
        for block_obj, eval_key in (
            (full_block, "logreg_full_13"),
            (ni_block, "logreg_non_invasive_11"),
        ):
            if eval_key in nested_all:
                block_obj["metadata"]["cv_10x5_nested"] = nested_all[eval_key]
            if eval_key in t61_all:
                t61_eval = t61_all[eval_key]
                if "bootstrap_ci" in t61_eval:
                    block_obj["metadata"]["test_61"]["bootstrap_ci"] = t61_eval["bootstrap_ci"]
                if "threshold_0_5" in t61_eval:
                    block_obj["metadata"]["test_61"]["threshold_0_5"] = t61_eval["threshold_0_5"]

    top_metadata: dict[str, Any] = {
        "dataset": "UCI Cleveland Heart Disease (N=303; train=242, test=61)",
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "c_grid": C_GRID,
        "cleaning_coverage_protocol": PIPELINE_SPEC_CONFIG["cleaning_coverage_protocol"],
        "config_fingerprint": expected_provenance["config_fingerprint"],
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "provenance": expected_provenance,
        "cv_5fold_train": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "cv_10x5_repeated": "RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)",
    }
    if ext_summary is not None:
        top_metadata["external_validation"] = ext_summary
    else:
        print("WARNING: exporting without external_validation (--allow-missing-external enabled).")

    model_json = {
        "schema_version": 2,
        "format": "heart-risk-linear-formula/2",
        "description": (
            "Dual-mode Logistic Regression exported as plain arithmetic formulas. "
            "prob = sigmoid(intercept + sum(coef_i * x_i)). Use non_invasive_11 whenever "
            "ca or thal is missing rather than mode-imputing healthy defaults."
        ),
        "positive_class": 1,
        "positive_class_label": "disease",
        "default_mode": "full_13",
        "routing": {
            "auto": "Use non_invasive_11 when ca is null or thal is null; otherwise use full_13.",
        },
        "risk_bands": {
            "low_max": DEFAULT_LOW_MAX,
            "moderate_max": DEFAULT_MODERATE_MAX,
            "note": "Illustrative cut-offs, not validated clinical thresholds.",
        },
        "models": {
            "full_13": full_block,
            "non_invasive_11": ni_block,
        },
        "metadata": top_metadata,
    }

    golden = build_golden_cases(
        {"full_13": full_block, "non_invasive_11": ni_block},
        {"full_13": pipe_full, "non_invasive_11": pipe_ni},
        X_test,
        X_all,
    )
    out_path, golden_path = write_export_artifacts_atomic(model_json, golden, output_dir)
    print(f"wrote {out_path}")
    print(f"wrote {golden_path}  ({len(golden['cases'])} cases)")


if __name__ == "__main__":
    main()
