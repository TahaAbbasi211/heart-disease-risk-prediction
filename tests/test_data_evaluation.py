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

from common import CAT_COLS_FULL, CAT_COLS_NON_INVASIVE, NUM_COLS, load_split  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from scripts.data_validation import (  # noqa: E402
    CORE_11_COLS,
    DataValidationError,
    UCI_OFFICIAL_MANIFEST,
    build_cleveland_heart_df,
    compute_form_coverage_audit,
    fetch_or_load_uci_cohort,
    load_and_audit_uci_raw,
    validate_raw_uci_bytes,
    verify_cleveland_reproduction,
    verify_official_uci_identity,
)
from scripts.evaluate_heart import (  # noqa: E402
    _make_elasticnet_logreg_pipeline,
    _make_spline_logreg_pipeline,
    bootstrap_metric_cis,
    compute_calibration_slope_and_citl,
    compute_threshold_dca_curve,
    evaluate_cross_fitted_recalibration,
    evaluate_external_cohort_frame,
    evaluate_predictions,
    evaluate_prior_odds_recalibration,
    evaluate_split_recalibration,
    evaluate_test61_auto_route,
    render_markdown_report,
    run_loco_cv_4_centers,
    summarize_custom_nested_cv,
    wilson_ci,
)
from scripts.ml_common import make_logreg_pipeline, verify_report_content_sha256  # noqa: E402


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
    def _forbid_network(*args: object, **kwargs: object) -> object:
        raise AssertionError("Offline mode must never touch the network")

    monkeypatch.setattr("scripts.data_validation.urllib.request.urlopen", _forbid_network)
    with pytest.raises(FileNotFoundError, match="Offline mode requested"):
        fetch_or_load_uci_cohort("processed.hungarian.data", tmp_path, offline=True)

    # Mock primary HTML error -> zip #45 fallback delivers official verified Cleveland payload
    official_cle_bytes = (ROOT / "data" / "processed.cleveland.data").read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("processed.cleveland.data", official_cle_bytes)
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
        if url.endswith("processed.cleveland.data"):
            return _FakeResp(b"<html>503 Service Unavailable</html>")
        return _FakeResp(zip_bytes)

    monkeypatch.setattr("scripts.data_validation.urllib.request.urlopen", _fake_urlopen)
    df, cached, audit = fetch_or_load_uci_cohort(
        "processed.cleveland.data", tmp_path, offline=False, verify_official=True
    )
    assert len(df) == 303
    assert cached.exists()
    assert audit["origin"] == "downloaded_uci_zip_45"
    assert audit["official_identity"]["verified_official_identity"] is True

    # Offline cache hit succeeds strictly without touching network
    monkeypatch.setattr("scripts.data_validation.urllib.request.urlopen", _forbid_network)
    df_hit, _, audit_hit = fetch_or_load_uci_cohort(
        "processed.cleveland.data", tmp_path, offline=True, verify_official=True
    )
    assert len(df_hit) == 303
    assert audit_hit["origin"] == "cached_local"
    assert audit_hit["normalized_sha256"] == UCI_OFFICIAL_MANIFEST["processed.cleveland.data"]["normalized_sha256"]

    # Explicit custom/synthetic fixture bypasses official manifest only when opted out
    synth_dir = tmp_path / "custom"
    synth_dir.mkdir()
    (synth_dir / "processed.hungarian.data").write_text(
        "55,1,1,130,240,0,0,150,0,1.0,2,?,?,1\n", encoding="utf-8"
    )
    df_custom, _, audit_custom = fetch_or_load_uci_cohort(
        "processed.hungarian.data", synth_dir, offline=True, verify_official=False
    )
    assert len(df_custom) == 1
    assert audit_custom["official_identity"]["verified_official_identity"] is False


def test_official_uci_identity_guards_lf_crlf_and_failed_refresh_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject 1-row Hungarian cache, edits, swaps, duplicates, wrong files & preserve valid cache on network failure."""
    # 1. Exact RED repro regression: 1-row processed.hungarian.data in offline cache MUST FAIL
    d_one = tmp_path / "one_row"
    d_one.mkdir()
    (d_one / "processed.hungarian.data").write_text(
        "55,1,1,130,240,0,0,150,0,1.0,2,?,?,1\n", encoding="utf-8"
    )
    with pytest.raises(DataValidationError, match="row count 1 != expected 294"):
        fetch_or_load_uci_cohort("processed.hungarian.data", d_one, offline=True)

    # 2. Official Cleveland LF vs CRLF copies both accepted with identical normalized_sha256
    raw_bytes = (ROOT / "data" / "processed.cleveland.data").read_bytes()
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")

    d_lf = tmp_path / "lf"
    d_crlf = tmp_path / "crlf"
    d_lf.mkdir()
    d_crlf.mkdir()
    (d_lf / "processed.cleveland.data").write_bytes(lf_bytes)
    (d_crlf / "processed.cleveland.data").write_bytes(crlf_bytes)

    _, _, a_lf = fetch_or_load_uci_cohort("processed.cleveland.data", d_lf, offline=True)
    _, _, a_crlf = fetch_or_load_uci_cohort("processed.cleveland.data", d_crlf, offline=True)
    assert a_lf["normalized_sha256"] == a_crlf["normalized_sha256"]
    assert a_lf["raw_sha256"] != a_crlf["raw_sha256"]

    # 3. Structural/content tamperings with official Cleveland baseline
    lines = lf_bytes.decode("utf-8").splitlines()
    assert len(lines) == 303

    # 3a. Single value altered
    edited_lines = list(lines)
    edited_lines[0] = edited_lines[0].replace("63.0", "64.0", 1)
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        verify_official_uci_identity("processed.cleveland.data", ("\n".join(edited_lines) + "\n").encode("utf-8"), 303)

    # 3b. Swapped rows (same count & multiset, changed order)
    swapped = [lines[1], lines[0], *lines[2:]]
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        verify_official_uci_identity("processed.cleveland.data", ("\n".join(swapped) + "\n").encode("utf-8"), 303)

    # 3c. Deleted row
    deleted = lines[:-1]
    with pytest.raises(DataValidationError, match="row count 302 != expected 303"):
        verify_official_uci_identity("processed.cleveland.data", ("\n".join(deleted) + "\n").encode("utf-8"), 302)

    # 3d. Duplicated row (304 rows, and duplicate keeping 303 rows)
    dup_304 = [*lines, lines[0]]
    with pytest.raises(DataValidationError, match="row count 304 != expected 303"):
        verify_official_uci_identity("processed.cleveland.data", ("\n".join(dup_304) + "\n").encode("utf-8"), 304)
    dup_303 = [*lines[:-1], lines[0]]
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        verify_official_uci_identity("processed.cleveland.data", ("\n".join(dup_303) + "\n").encode("utf-8"), 303)

    # 3e. Wrong center filename (Cleveland bytes stored under hungarian name)
    with pytest.raises(DataValidationError, match="row count 303 != expected 294"):
        verify_official_uci_identity("processed.hungarian.data", lf_bytes, 303)

    # 3f. Synthetic wrong data with exact Cleveland row count (303 rows)
    wrong_303 = ("\n".join(["55,1,1,130,240,0,0,150,0,1.0,2,0,3,0"] * 303) + "\n").encode("utf-8")
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        verify_official_uci_identity("processed.cleveland.data", wrong_303, 303)

    # 4. Failed network refresh preserves pre-existing valid cache untouched
    cached_file = d_lf / "processed.cleveland.data"
    before_bytes = cached_file.read_bytes()

    class _BadResp:
        def read(self) -> bytes:
            return b"<!DOCTYPE html><html>Bad Gateway</html>"

        def __enter__(self) -> _BadResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("scripts.data_validation.urllib.request.urlopen", lambda url, timeout=20: _BadResp())
    with pytest.raises(RuntimeError, match="Failed to download & validate"):
        fetch_or_load_uci_cohort("processed.cleveland.data", d_lf, offline=False, force_refresh=True)
    assert cached_file.read_bytes() == before_bytes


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
    verify_report_content_sha256(metrics)
    assert "provenance" in metrics
    assert "metric_definitions" in metrics
    assert "content_sha256" in metrics["metric_definitions"]
    t61_full = metrics["test_61"]["logreg_full_13"]
    assert t61_full["average_precision"] == pytest.approx(t61_full["pr_auc"])
    assert t61_full["bootstrap_ci"]["n_bootstrap_requested"] == 2000
    assert t61_full["bootstrap_ci"]["seed"] == 42
    assert t61_full["threshold_0_5"]["sensitivity"]["denominator"] == 28

    auto_r = metrics["test_61_auto_route"]
    assert auto_r["route_counts"] == {"full_13": 57, "non_invasive_11": 4}
    assert auto_r["n_excluded_missing_core_11"] == 0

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
        "calibration_diagnostics_cross_fitted",
        "threshold_dca_analysis",
        "loco_cv_4_centers",
        "imputation_sensitivity",
        "model_complexity_benchmark",
    ):
        assert key in metrics, f"Missing section {key} in evaluation_metrics.json"
    assert metrics["calibration_diagnostics"]["switzerland_form_eligible_11"]["uncalibrated"] is None
    assert metrics["calibration_diagnostics"]["switzerland_cleaned"]["evaluation_type"] == "in_sample_descriptive"
    swz_cf = metrics["calibration_diagnostics_cross_fitted"]["switzerland_cleaned"]
    assert swz_cf["evaluation_type"] == "within_center_cross_fitted"
    assert swz_cf["exported_to_app_model"] is False
    swz_dca = metrics["threshold_dca_analysis"]["switzerland_cleaned"]["cutoffs"]
    assert len(swz_dca) == 4 and all(row["net_benefit_over_best_default"] < 0.0 for row in swz_dca)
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


def test_test61_auto_route_logic_and_core11_separation() -> None:
    """Natural auto route separates missing core-11 rows & matches test_61 57 full / 4 non-invasive."""
    X_train, X_test, y_train, y_test = load_split(str(ROOT / "data" / "heart.csv"))
    pipe_full = make_logreg_pipeline(CAT_COLS_FULL, 1.0).fit(X_train, y_train)
    pipe_ni = make_logreg_pipeline(CAT_COLS_NON_INVASIVE, 0.1).fit(X_train, y_train)

    # 1. Real Cleveland test_61 auto route
    real_res = evaluate_test61_auto_route(X_test, y_test, pipe_full, pipe_ni)
    assert real_res["n_total"] == 61
    assert real_res["n_routed"] == 61
    assert real_res["n_excluded_missing_core_11"] == 0
    assert real_res["route_counts"] == {"full_13": 57, "non_invasive_11": 4}
    assert real_res["evaluation"]["roc_auc"] == pytest.approx(0.9686147186147186, abs=1e-6)
    assert real_res["evaluation"]["brier"] == pytest.approx(0.07854586, abs=1e-5)

    # 2. Synthetic rows: incomplete core-11 MUST be separated cleanly, not imputed
    synth_rows = X_test.iloc[:5].copy()
    synth_y = y_test.iloc[:5].copy()
    synth_rows.iloc[0, synth_rows.columns.get_loc("age")] = np.nan
    synth_rows.iloc[1, synth_rows.columns.get_loc("ca")] = 0.0
    synth_rows.iloc[1, synth_rows.columns.get_loc("thal")] = 3.0
    synth_rows.iloc[2, synth_rows.columns.get_loc("ca")] = np.nan
    synth_rows.iloc[2, synth_rows.columns.get_loc("thal")] = 3.0
    synth_rows.iloc[3, synth_rows.columns.get_loc("ca")] = 1.0
    synth_rows.iloc[3, synth_rows.columns.get_loc("thal")] = np.nan
    synth_rows.iloc[4, synth_rows.columns.get_loc("ca")] = np.nan
    synth_rows.iloc[4, synth_rows.columns.get_loc("thal")] = np.nan

    synth_res = evaluate_test61_auto_route(synth_rows, synth_y, pipe_full, pipe_ni)
    assert synth_res["n_total"] == 5
    assert synth_res["n_routed"] == 4
    assert synth_res["n_excluded_missing_core_11"] == 1
    assert synth_res["route_counts"] == {"full_13": 1, "non_invasive_11": 3}
    assert synth_res["missing_core_11_by_col"]["age"] == 1


def test_calibration_split_leakage_isolation_and_edge_cases() -> None:
    """Split & cross-fitted calibration prevent label leakage and guard constant/extreme/separated fits."""
    y_cal = np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=int)
    p_cal = np.array([0.1, 0.2, 0.7, 0.8, 0.3, 0.6, 0.9, 0.25], dtype=float)
    y_ev = np.array([0, 1, 0, 1, 1, 0], dtype=int)
    p_ev = np.array([0.2, 0.75, 0.35, 0.85, 0.6, 0.15], dtype=float)

    split_a = evaluate_split_recalibration(y_cal, p_cal, y_ev, p_ev, train_prevalence=0.45)
    split_b = evaluate_split_recalibration(y_cal, p_cal, 1 - y_ev, p_ev, train_prevalence=0.45)
    assert split_a["ok"] is True and split_b["ok"] is True
    assert split_a["delta_logit_prior_odds"] == split_b["delta_logit_prior_odds"]
    assert split_a["citl_alpha_given_slope_1"] == split_b["citl_alpha_given_slope_1"]
    assert split_a["eval_probs_prior_odds"] == split_b["eval_probs_prior_odds"]
    assert split_a["eval_probs_citl"] == split_b["eval_probs_citl"]

    # Edge cases: constant probs, exact 0/1, separation, empty, single-class, NaN
    y_mix = np.array([0, 0, 1, 1, 0, 1], dtype=int)
    const_res = compute_calibration_slope_and_citl(y_mix, np.full(6, 0.5))
    assert const_res["calibration_slope"] is None
    assert "Constant predicted probabilities" in const_res["undefined_reason"]

    sep_res = compute_calibration_slope_and_citl(
        np.array([0, 0, 0, 1, 1, 1]), np.array([0.0, 0.0, 0.01, 0.99, 1.0, 1.0])
    )
    assert sep_res["n_clipped_extreme_probs"] == 4
    assert sep_res["calibration_slope"] is None
    assert "separation" in sep_res["undefined_reason"].lower()

    nan_res = compute_calibration_slope_and_citl(y_mix, np.array([0.1, np.nan, 0.3, 0.4, 0.5, 0.6]))
    assert nan_res["calibration_slope"] is None and "Non-finite" in nan_res["undefined_reason"]

    # Cross-fitted recalibration tags & small minority guard (n_neg=1 -> k < 2 -> None)
    tiny_cf = evaluate_cross_fitted_recalibration(
        np.array([1, 1, 1, 1, 0]), np.array([0.8, 0.7, 0.6, 0.9, 0.2]), train_prevalence=0.45
    )
    assert tiny_cf["uncalibrated"] is None and tiny_cf["exported_to_app_model"] is False
    assert "minority-class" in tiny_cf["undefined_reason"]

    cf_ok = evaluate_cross_fitted_recalibration(
        np.concatenate([y_cal, y_ev]),
        np.concatenate([p_cal, p_ev]),
        train_prevalence=0.45,
        n_splits=3,
    )
    assert cf_ok["evaluation_type"] == "within_center_cross_fitted"
    assert cf_ok["is_independent_new_center_validation"] is False
    assert cf_ok["exported_to_app_model"] is False
    assert cf_ok["prior_odds_cross_fitted"] is not None

    in_sample = evaluate_prior_odds_recalibration(y_cal, p_cal, train_prevalence=0.45)
    assert in_sample["evaluation_type"] == "in_sample_descriptive"
    assert in_sample["is_independent_out_of_sample_validation"] is False


def test_loco_cv_zero_overlap_and_leakage_isolation() -> None:
    """Held-out center labels in LOCO-CV must never alter base model weights or predictions."""
    rng = np.random.default_rng(123)
    df_cle = pd.read_csv(ROOT / "data" / "heart.csv")

    def _sample_center(seed_offset: int, pos_flip: bool = False) -> pd.DataFrame:
        sub = df_cle.sample(n=32, replace=True, random_state=seed_offset).reset_index(drop=True).copy()
        if pos_flip:
            sub["target"] = 1 - sub["target"]
        return sub

    centers_a = {
        "cleveland": _sample_center(1),
        "hungarian": _sample_center(2),
        "switzerland": _sample_center(3, pos_flip=False),
        "va": _sample_center(4),
    }
    centers_b = {
        "cleveland": centers_a["cleveland"].copy(),
        "hungarian": centers_a["hungarian"].copy(),
        "switzerland": centers_a["switzerland"].copy(),
        "va": centers_a["va"].copy(),
    }
    centers_b["switzerland"]["target"] = 1 - centers_b["switzerland"]["target"]

    res_a = run_loco_cv_4_centers(centers_a)
    res_b = run_loco_cv_4_centers(centers_b)
    _ = rng  # determinism without external randomness
    swz_a = res_a["centers"]["switzerland"]
    swz_b = res_b["centers"]["switzerland"]
    assert swz_a["zero_overlap_verified"] is True
    assert swz_a["n_train"] == 96 and swz_a["evaluation"]["n"] == 32
    assert swz_a["selected_c"] == swz_b["selected_c"]
    assert swz_a["evaluation"]["mean_pred_prob"] == pytest.approx(
        swz_b["evaluation"]["mean_pred_prob"], abs=1e-12
    )


def test_dca_invalid_cutoffs_boundary_equality_and_independent_recalc() -> None:
    """DCA rejects invalid thresholds, applies >= boundary, and matches independent NB formula."""
    y = np.array([1, 1, 0, 0, 1, 0], dtype=int)
    p = np.array([0.8, 0.5, 0.5, 0.3, 0.4, 0.2], dtype=float)

    for bad_t in (0.0, 1.0, -0.1, 1.2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="DCA threshold"):
            compute_threshold_dca_curve(y, p, cutoffs=(bad_t,))  # type: ignore[arg-type]

    # Exact p == 0.50 falls into positive predicted class (>=)
    dca = compute_threshold_dca_curve(y, p, cutoffs=(0.50,))
    r = dca["cutoffs"][0]
    cm = r["confusion_matrix"]
    assert cm == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    prev = float(y.mean())
    odds = 0.5 / 0.5
    exp_nb = (cm["tp"] / len(y)) - (cm["fp"] / len(y)) * odds
    exp_all = prev - (1.0 - prev) * odds
    assert r["net_benefit_model"] == pytest.approx(exp_nb, abs=1e-12)
    assert r["net_benefit_treat_all"] == pytest.approx(exp_all, abs=1e-12)
    assert r["net_benefit_over_best_default"] == pytest.approx(exp_nb - max(exp_all, 0.0), abs=1e-12)

    single = compute_threshold_dca_curve(np.array([1, 1, 1]), np.array([0.7, 0.8, 0.9]), cutoffs=(0.5,))
    assert single["single_class"] is True
    assert single["cutoffs"][0]["specificity"]["estimate"] is None


def test_complexity_and_imputation_identical_splits_and_determinism() -> None:
    """Spline and ElasticNet nested CV run on identical outer splits with zero convergence warnings."""
    df_sub = pd.read_csv(ROOT / "data" / "heart.csv").iloc[:90].copy()
    X_sub = df_sub.drop(columns="target")
    y_sub = df_sub["target"]
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=42)

    sp1 = summarize_custom_nested_cv(
        _make_spline_logreg_pipeline,
        {"cat_cols": CAT_COLS_NON_INVASIVE},
        {"model__C": [0.1, 1.0]},
        X_sub,
        y_sub,
        cv,
        method_label="Spline test",
    )
    sp2 = summarize_custom_nested_cv(
        _make_spline_logreg_pipeline,
        {"cat_cols": CAT_COLS_NON_INVASIVE},
        {"model__C": [0.1, 1.0]},
        X_sub,
        y_sub,
        cv,
        method_label="Spline test",
    )
    en1 = summarize_custom_nested_cv(
        _make_elasticnet_logreg_pipeline,
        {"cat_cols": CAT_COLS_NON_INVASIVE},
        {"model__C": [0.1, 1.0], "model__l1_ratio": [0.5]},
        X_sub,
        y_sub,
        cv,
        method_label="EN test",
    )
    assert sp1["n_folds_total"] == en1["n_folds_total"] == 6
    assert sp1["n_convergence_warnings"] == 0
    assert en1["n_convergence_warnings"] == 0
    assert sp1["roc_auc"]["mean"] == pytest.approx(sp2["roc_auc"]["mean"], abs=1e-12)


def test_render_markdown_report_none_safe_on_empty_and_single_class() -> None:
    """render_markdown_report formats empty/single-class None metrics as N/A without TypeError."""
    import copy
    import json

    metrics = json.loads((ROOT / "docs" / "evaluation_metrics.json").read_text(encoding="utf-8"))
    edge = copy.deepcopy(metrics)
    edge["external_validation"]["results"]["switzerland"]["impossible_zeros_as_nan"] = evaluate_predictions(
        np.array([1, 1, 1]), np.array([0.6, 0.7, 0.8]), run_bootstrap=True
    )
    edge["external_validation"]["results"]["switzerland"]["form_eligible_11"] = evaluate_predictions(
        np.array([], dtype=int), np.array([], dtype=float), run_bootstrap=True
    )
    edge["calibration_diagnostics"]["switzerland_cleaned"] = evaluate_prior_odds_recalibration(
        np.array([1, 1, 1]), np.array([0.6, 0.7, 0.8]), train_prevalence=0.45
    )
    edge["calibration_diagnostics_cross_fitted"] = {
        "switzerland_cleaned": evaluate_cross_fitted_recalibration(
            np.array([1, 1, 1]), np.array([0.6, 0.7, 0.8]), train_prevalence=0.45
        )
    }
    edge["threshold_dca_analysis"]["switzerland_cleaned"] = compute_threshold_dca_curve(
        np.array([], dtype=int), np.array([], dtype=float)
    )
    md = render_markdown_report(edge)
    assert "N/A" in md
    assert "Within-Center" in md
