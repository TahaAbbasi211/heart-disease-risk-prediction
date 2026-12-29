"""Offline tests for Stage 5 UCI raw validation, reproduction, and form-eligible coverage."""

from __future__ import annotations

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))

from common import CAT_COLS_NON_INVASIVE, load_split  # noqa: E402
from scripts.data_validation import (  # noqa: E402
    CORE_11_COLS,
    DataValidationError,
    build_cleveland_heart_df,
    compute_form_coverage_audit,
    fetch_or_load_uci_cohort,
    load_and_audit_uci_raw,
    validate_raw_uci_bytes,
    verify_cleveland_reproduction,
)
from scripts.evaluate_heart import (  # noqa: E402
    bootstrap_metric_cis,
    compute_calibration_slope_and_citl,
    compute_threshold_dca_curve,
    evaluate_external_cohort_frame,
    evaluate_predictions,
    evaluate_prior_odds_recalibration,
    wilson_ci,
)
from scripts.ml_common import make_logreg_pipeline  # noqa: E402


def _synthetic_uci_csv(rows: list[str]) -> bytes:
    return ("\n".join(rows) + "\n").encode("utf-8")


def test_cleveland_raw_reproduces_heart_csv_and_passes_audit() -> None:
    raw_path = ROOT / "data" / "processed.cleveland.data"
    csv_path = ROOT / "data" / "heart.csv"

    df_heart, audit = build_cleveland_heart_df(raw_path)
    assert audit["n_rows"] == 303
    assert audit["n_raw_cols"] == 14
    assert audit["duplicate_row_count"] == 0
    assert audit["num_missing_count"] == 0
    assert set(audit["num_value_counts"].keys()) == {"0", "1", "2", "3", "4"}
    assert len(df_heart) == 303

    repro = verify_cleveland_reproduction(raw_path, csv_path)
    assert repro["reproduces_heart_csv_exact"] is True
    assert repro["max_abs_diff_vs_heart_csv"] == 0.0


@pytest.mark.parametrize(
    "payload,match_msg",
    [
        (b"", "empty payload"),
        (b"<!DOCTYPE html><html><body>404 Not Found</body></html>", "HTML"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3\n", "13 columns"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3,bad\n", "invalid token"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3,?\n", "missing '?' in required target column 'num'"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3,5\n", "outside valid integer domain"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3,-1\n", "outside valid integer domain"),
        (b"55,1,1,130,240,0,0,150,0,1.0,2,0,3,1.5\n", "outside valid integer domain"),
    ],
)
def test_validate_raw_uci_rejects_corrupt_html_and_invalid_num(
    tmp_path: Path, payload: bytes, match_msg: str
) -> None:
    """Reject empty/HTML/truncated/non-numeric/bad-num before label coercion or caching."""
    with pytest.raises(DataValidationError, match=re.escape(match_msg)):
        validate_raw_uci_bytes(payload, "test.data")

    # Cached corrupt local file uses the exact same validation gate
    bad_file = tmp_path / "processed.bad.data"
    bad_file.write_bytes(payload)
    if payload:
        with pytest.raises(DataValidationError):
            fetch_or_load_uci_cohort("processed.bad.data", tmp_path, offline=True)


def test_offline_missing_cache_and_zip_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError, match="Offline mode requested"):
        fetch_or_load_uci_cohort("processed.hungarian.data", tmp_path, offline=True)

    # Mock primary HTML error -> zip #45 fallback delivers validated payload
    valid_row = "55,1,1,130,240,0,0,150,0,1.0,2,?,?,1\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("processed.hungarian.data", valid_row)
    zip_bytes = buf.getvalue()

    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(url: str, timeout: int = 20):  # noqa: ARG001
        if url.endswith("processed.hungarian.data"):
            return _FakeResp(b"<html>503 Service Unavailable</html>")
        return _FakeResp(zip_bytes)

    monkeypatch.setattr("scripts.data_validation.urllib.request.urlopen", _fake_urlopen)
    df, cached, audit = fetch_or_load_uci_cohort(
        "processed.hungarian.data", tmp_path, offline=False
    )
    assert len(df) == 1
    assert df["target"].iloc[0] == 1
    assert cached.exists()
    assert audit["origin"] == "downloaded_uci_zip_45"


def test_coverage_audit_no_double_counting_and_three_variants() -> None:
    """Overlapping exclusions sum strictly to n_excluded; form_eligible_11 uses 0% imputation."""
    # Construct 6 synthetic rows covering all exclusion partitions cleanly:
    # row 1: eligible positive (chol=250, oldpeak=2.0)
    # row 2: eligible negative (chol=210, oldpeak=0.0)
    # row 3: missing slope ONLY (chol=230, rest valid -> missing_core_11_only)
    # row 4: chol==0 ONLY (becomes NaN after zero-clean -> missing_core_11_only)
    # row 5: out-of-bounds oldpeak=-1.0 with all 11 observed -> bounds_or_cat_only
    # row 6: missing fbs AND out-of-bounds chol=700 -> both_missing_and_bounds_or_cat
    rows = [
        "60,1,4,150,250,0,2,120,1,2.0,2,?,?,2",
        "42,0,2,115,210,0,0,175,0,0.0,1,?,?,0",
        "58,1,3,130,230,0,0,145,0,1.0,?,?,?,1",
        "52,1,4,140,0,0,0,130,1,1.5,2,?,?,1",
        "50,0,3,125,220,0,0,160,0,-1.0,1,?,?,0",
        "63,1,4,145,700,?,0,130,1,1.8,2,?,?,3",
    ]
    df, audit = load_and_audit_uci_raw(_synthetic_uci_csv(rows), "synth", origin="synthetic_test")
    assert audit["n_rows"] == 6
    assert audit["impossible_zero_counts"]["chol"] == 1

    elig_mask, X_clean, cov = compute_form_coverage_audit(df)
    assert int(elig_mask.sum()) == 2
    assert cov["n_total"] == 6
    assert cov["n_pos"] == 4 and cov["n_neg"] == 2
    assert cov["n_complete_11"] == 3  # rows 1, 2, 5
    assert cov["n_eligible_11"] == 2  # rows 1, 2 (row 5 fails oldpeak=-1.0)
    assert cov["eligible_n_pos"] == 1 and cov["eligible_n_neg"] == 1
    assert cov["n_excluded"] == 4

    ex = cov["mutually_exclusive_exclusions"]
    assert ex == {
        "missing_core_11_only": 2,  # rows 3 & 4
        "bounds_or_cat_only": 1,    # row 5
        "both_missing_and_bounds_or_cat": 1,  # row 6
    }
    assert sum(ex.values()) == cov["n_excluded"]

    for col in CORE_11_COLS:
        assert cov["imputation_rate_by_feature"]["form_eligible_11"][col] == 0.0
    assert cov["imputation_rate_by_feature"]["raw"]["chol"] == 0.0
    assert cov["imputation_rate_by_feature"]["impossible_zeros_as_nan"]["chol"] == pytest.approx(1.0 / 6.0)

    # Evaluate predictions via real Cleveland-fit pipeline on all 3 variants
    X_train, _, y_train, _ = load_split(str(ROOT / "data" / "heart.csv"))
    pipe = make_logreg_pipeline(CAT_COLS_NON_INVASIVE, 0.1).fit(X_train, y_train)
    _, res = evaluate_external_cohort_frame(pipe, df)
    assert set(res.keys()) == {"raw", "impossible_zeros_as_nan", "form_eligible_11"}
    assert res["raw"]["n"] == 6
    assert res["form_eligible_11"]["n"] == 2
    assert res["form_eligible_11"]["roc_auc"] is not None


def test_empty_and_single_class_metrics_return_none_with_reasons() -> None:
    """Empty or single-class slices must return None + explicit reason, never 0.0."""
    empty_res = evaluate_predictions(np.array([], dtype=int), np.array([], dtype=float))
    assert empty_res["n"] == 0
    assert empty_res["roc_auc"] is None
    assert empty_res["pr_auc"] is None
    assert empty_res["brier"] is None
    assert empty_res["ece_10bin"] is None
    assert empty_res["mean_pred_prob"] is None
    assert "all" in empty_res["undefined_reasons"]

    all_pos = evaluate_predictions(np.array([1, 1, 1]), np.array([0.8, 0.4, 0.9]))
    assert all_pos["n"] == 3
    assert all_pos["n_pos"] == 3
    assert all_pos["n_neg"] == 0
    assert all_pos["roc_auc"] is None
    assert all_pos["pr_auc"] is None
    assert "roc_auc" in all_pos["undefined_reasons"]
    assert all_pos["brier"] is not None

    all_neg = evaluate_predictions(np.array([0, 0, 0]), np.array([0.2, 0.3, 0.1]))
    assert all_neg["roc_auc"] is None
    assert all_neg["recall"] is None
    assert all_neg["precision"] is None
    assert "recall" in all_neg["undefined_reasons"]


def test_wilson_ci_bootstrap_uncertainty_and_stage6_report_framing() -> None:
    """Verify deterministic bootstrap, exact Wilson CIs, AP alias, and Stage 6 report framing."""
    import json

    w_zero = wilson_ci(0, 0)
    assert w_zero["estimate"] is None and w_zero["ci_95"] is None
    w_small = wilson_ci(8, 10)
    assert w_small["numerator"] == 8 and w_small["denominator"] == 10
    assert w_small["estimate"] == pytest.approx(0.8)
    assert 0.45 < w_small["ci_95"][0] < 0.8 < w_small["ci_95"][1] < 0.99

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1], dtype=int)
    p = np.array([0.1, 0.2, 0.4, 0.3, 0.8, 0.7, 0.9, 0.6, 0.2, 0.85], dtype=float)
    b1 = bootstrap_metric_cis(y, p, n_resamples=300, seed=42)
    b2 = bootstrap_metric_cis(y, p, n_resamples=300, seed=42)
    assert b1 == b2
    assert b1["seed"] == 42
    assert b1["n_bootstrap_requested"] == 300
    assert 0 < b1["n_bootstrap_valid_roc_auc"] <= 300
    assert b1["n_bootstrap_valid_brier"] == 300

    res = evaluate_predictions(y, p, run_bootstrap=False)
    assert res["average_precision"] == pytest.approx(res["pr_auc"])
    assert "threshold_0_5" in res and res["threshold_0_5"]["specificity"]["denominator"] == 5

    # Inspect generated Stage 6 scientific report & metrics on disk
    metrics_path = ROOT / "docs" / "evaluation_metrics.json"
    report_path = ROOT / "docs" / "heart_v2_evaluation_report.md"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "provenance" in metrics
    assert "metric_definitions" in metrics
    t61_full = metrics["test_61"]["logreg_full_13"]
    assert t61_full["average_precision"] == pytest.approx(t61_full["pr_auc"])
    assert t61_full["bootstrap_ci"]["n_bootstrap_requested"] == 2000
    assert t61_full["bootstrap_ci"]["seed"] == 42
    assert t61_full["threshold_0_5"]["sensitivity"]["denominator"] == 28

    report = report_path.read_text(encoding="utf-8")
    assert "Nested `10×5`" in report
    assert "**not** an independent confidence interval" in report
    assert "NOT an independent confidence interval" in metrics["repeated_cv_10x5_all_303"]["logreg_full_13"]["fold_range_note"]
    assert "NOT an independent population CI" in metrics["metric_definitions"]["fold_range_95"]
    assert "no follow-up time horizon" in report
    assert "still requires exercise-stress" in report
    assert "Descriptive Non-Causal Interpretation" in report
    assert "N/A" in report  # Switzerland form_eligible_11 (0/123) and empty/0-denominator cells

    # Inspect Stage 8-12 research sections on disk
    for key in (
        "calibration_diagnostics",
        "threshold_dca_analysis",
        "loco_cv_4_centers",
        "imputation_sensitivity",
        "model_complexity_benchmark",
    ):
        assert key in metrics, f"Missing section {key} in evaluation_metrics.json"
    assert metrics["calibration_diagnostics"]["switzerland_form_eligible_11"]["uncalibrated"] is None
    assert set(metrics["loco_cv_4_centers"]["centers"].keys()) == {
        "cleveland",
        "hungarian",
        "switzerland",
        "va",
    }
    for sec_heading in ("## 8.", "## 9.", "## 10.", "## 11.", "## 12."):
        assert sec_heading in report


def test_calibration_slope_citl_and_prior_odds_recalibration() -> None:
    """Verify CITL fixed-slope root solve, prior-odds adjustment, and empty/single-class guards."""
    empty = compute_calibration_slope_and_citl(np.array([], dtype=int), np.array([], dtype=float))
    assert empty["calibration_slope"] is None and "Empty" in empty["undefined_reason"]

    single = compute_calibration_slope_and_citl(np.array([1, 1, 1]), np.array([0.8, 0.7, 0.9]))
    assert single["calibration_slope"] is None and "Single-class" in single["undefined_reason"]

    # Create uncalibrated probabilities under-predicting high-prevalence cohort (p_train=0.45 -> p_obs=0.80)
    rng = np.random.default_rng(7)
    n = 400
    z_shift = -1.6
    y = np.concatenate([np.ones(320, dtype=int), np.zeros(80, dtype=int)])
    true_logit = np.where(y == 1, 1.2 + rng.normal(0, 0.6, size=n), -1.2 + rng.normal(0, 0.6, size=n))
    z_pred = true_logit + z_shift
    p_pred = 1.0 / (1.0 + np.exp(-z_pred))

    cal = compute_calibration_slope_and_citl(y, p_pred)
    assert cal["calibration_slope"] is not None and cal["calibration_slope"] > 0.5
    alpha = cal["citl_alpha_given_slope_1"]
    assert alpha is not None and alpha > 1.0
    # Verify exact CITL fixed-point property: mean(sigmoid(z + alpha)) == observed_prevalence
    recal_mean = float((1.0 / (1.0 + np.exp(-(np.log(p_pred / (1.0 - p_pred)) + alpha)))).mean())
    assert recal_mean == pytest.approx(cal["observed_prevalence"], abs=1e-10)

    recal = evaluate_prior_odds_recalibration(y, p_pred, train_prevalence=0.45)
    assert recal["delta_logit_prior_odds"] > 1.0
    assert recal["prior_odds_recalibrated"]["ece_10bin"] < recal["uncalibrated"]["ece_10bin"]
    assert recal["residual_citl_after_prior_shift"] == pytest.approx(
        recal["citl_alpha_given_slope_1"] - recal["delta_logit_prior_odds"],
        abs=1e-12,
    )


def test_threshold_dca_curve_math_and_empty_guard() -> None:
    """Verify Decision Curve Net Benefit formula and Wilson operating ratios."""
    empty = compute_threshold_dca_curve(np.array([], dtype=int), np.array([], dtype=float))
    assert empty["n"] == 0 and empty["cutoffs"] == []

    # At 0.50: 4 TP, 1 FP, 1 FN, 4 TN (N=10, prev=0.5) -> NB = 4/10 - (1/10)*1 = 0.30
    y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=int)
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.7, 0.4, 0.3, 0.2, 0.1], dtype=float)
    dca = compute_threshold_dca_curve(y, p, cutoffs=(0.50,))
    row = dca["cutoffs"][0]
    assert row["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 1, "tp": 4}
    assert row["net_benefit_model"] == pytest.approx(0.30, abs=1e-12)
    assert row["net_benefit_treat_all"] == pytest.approx(0.0, abs=1e-12)
    assert row["net_benefit_treat_none"] == 0.0
    assert row["sensitivity"]["numerator"] == 4 and row["sensitivity"]["denominator"] == 5
