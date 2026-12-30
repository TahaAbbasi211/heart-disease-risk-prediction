"""Tests for reproducible asset synchronization, export provenance guard, and isolation."""

from __future__ import annotations

import ast
import copy
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_export import compare_models, export_model, sync_mobile_assets  # noqa: E402
from scripts import ml_common, sync_readme_metrics  # noqa: E402
from scripts.data_validation import official_external_cohorts_provenance  # noqa: E402
from scripts.ml_common import (  # noqa: E402
    build_provenance_record,
    compute_report_content_sha256,
)


def _finalize_eval_report(report: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(report)
    out.pop("content_sha256", None)
    out["content_sha256"] = compute_report_content_sha256(out)
    return out


def _make_valid_eval_report(provenance: dict[str, Any]) -> dict[str, Any]:
    cohorts: dict[str, Any] = {}
    results: dict[str, Any] = {}
    specs = {
        "hungarian": (100, 40, 20, 12, 8),
        "switzerland": (50, 45, 0, 0, 0),
        "va": (60, 45, 10, 8, 2),
    }

    def _variant(n: int, n_pos: int) -> dict[str, Any]:
        n_neg = n - n_pos
        if n == 0:
            return {
                "n": 0,
                "n_pos": 0,
                "n_neg": 0,
                "roc_auc": None,
                "average_precision": None,
                "pr_auc": None,
                "brier": None,
                "ece_10bin": None,
                "log_loss": None,
                "mean_pred_prob": None,
                "confusion_matrix": None,
            }
        tn = n_neg
        tp = n_pos
        return {
            "n": n,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "roc_auc": 0.85,
            "average_precision": 0.80,
            "pr_auc": 0.80,
            "brier": 0.14,
            "ece_10bin": 0.08,
            "log_loss": 0.45,
            "mean_pred_prob": 0.42,
            "confusion_matrix": {"tn": tn, "fp": 0, "fn": 0, "tp": tp},
            "bootstrap_ci": {
                "roc_auc": {"ci_95": [0.75, 0.93]},
                "average_precision": {"ci_95": [0.70, 0.90]},
                "brier": {"ci_95": [0.09, 0.20]},
            },
        }

    for key, (n, n_pos, n_elig, el_pos, el_neg) in specs.items():
        n_neg = n - n_pos
        cohorts[key] = {
            "label": key,
            "n": n,
            "n_pos": n_pos,
            "prevalence": n_pos / n,
            "chol_zero_count": 0,
            "trestbps_zero_count": 0,
            "coverage": {
                "n_total": n,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_complete_11": n_elig,
                "n_eligible_11": n_elig,
                "eligible_n_pos": el_pos,
                "eligible_n_neg": el_neg,
                "eligible_prevalence": (el_pos / n_elig) if n_elig > 0 else None,
                "n_excluded": n - n_elig,
                "mutually_exclusive_exclusions": {"missing_core_11_only": n - n_elig},
            },
        }
        results[key] = {
            "raw": _variant(n, n_pos),
            "impossible_zeros_as_nan": _variant(n, n_pos),
            "form_eligible_11": _variant(n_elig, el_pos),
        }

    pool_n = sum(v[0] for v in specs.values())
    pool_pos = sum(v[1] for v in specs.values())
    pool_elig = sum(v[2] for v in specs.values())
    pool_el_pos = sum(v[3] for v in specs.values())
    pool_el_neg = sum(v[4] for v in specs.values())
    cohorts["pooled_external"] = {
        "label": "pooled_external",
        "n": pool_n,
        "n_pos": pool_pos,
        "prevalence": pool_pos / pool_n,
        "chol_zero_count": 0,
        "trestbps_zero_count": 0,
        "coverage": {
            "n_total": pool_n,
            "n_pos": pool_pos,
            "n_neg": pool_n - pool_pos,
            "n_complete_11": pool_elig,
            "n_eligible_11": pool_elig,
            "eligible_n_pos": pool_el_pos,
            "eligible_n_neg": pool_el_neg,
            "eligible_prevalence": pool_el_pos / pool_elig,
            "n_excluded": pool_n - pool_elig,
            "mutually_exclusive_exclusions": {"missing_core_11_only": pool_n - pool_elig},
        },
    }
    results["pooled_external"] = {
        "raw": _variant(pool_n, pool_pos),
        "impossible_zeros_as_nan": _variant(pool_n, pool_pos),
        "form_eligible_11": _variant(pool_elig, pool_el_pos),
    }
    return _finalize_eval_report(
        {
            "provenance": provenance,
            "external_validation": {
                "model_evaluated": provenance["model_evaluated"],
                "zero_retraining": True,
                "cohorts": cohorts,
                "results": results,
            },
        }
    )


def test_sync_mobile_assets_idempotency_and_check_mode(tmp_path: Path) -> None:
    """Syncing must be idempotent, and --check must detect drift accurately."""
    for rel_src, rel_dst in sync_mobile_assets.ASSET_PAIRS:
        src = ROOT / rel_src
        tmp_src = tmp_path / rel_src
        tmp_dst = tmp_path / rel_dst
        tmp_src.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_src.write_bytes(src.read_bytes())
        tmp_dst.write_bytes(src.read_bytes())

    assert sync_mobile_assets.main(["--check", "--root", str(tmp_path)]) == 0

    # Mutate destination asset and confirm --check fails (exit 1)
    dst_model = tmp_path / "android_app" / "assets" / "model.json"
    dst_model.write_bytes(dst_model.read_bytes() + b"\n ")
    assert sync_mobile_assets.main(["--check", "--root", str(tmp_path)]) == 1

    # Sync fixes drift cleanly
    assert sync_mobile_assets.main(["--root", str(tmp_path)]) == 0
    assert sync_mobile_assets.main(["--check", "--root", str(tmp_path)]) == 0

    # Repeating sync leaves bytes and mtime untouched
    before_stat = dst_model.stat().st_mtime_ns
    assert sync_mobile_assets.main(["--root", str(tmp_path)]) == 0
    assert dst_model.stat().st_mtime_ns == before_stat


def test_repo_mobile_assets_currently_in_sync() -> None:
    assert sync_mobile_assets.main(["--check", "--root", str(ROOT)]) == 0


def test_export_provenance_guard_rejects_missing_and_incompatible_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export must refuse legacy/missing provenance or mismatched dataset/config/C reports."""
    ext_prov = official_external_cohorts_provenance()
    expected = build_provenance_record(
        ROOT / "data" / "heart.csv",
        best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
        sklearn_version="1.6.1",
        model_evaluated="non_invasive_11",
        external_cohorts=ext_prov,
    )

    # 0. LF vs CRLF heart.csv produces identical normalized provenance & matches verify_provenance_match
    csv_raw = (ROOT / "data" / "heart.csv").read_bytes()
    lf_csv = tmp_path / "heart_lf.csv"
    crlf_csv = tmp_path / "heart_crlf.csv"
    lf_bytes = csv_raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    lf_csv.write_bytes(lf_bytes)
    crlf_csv.write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
    p_lf = build_provenance_record(
        lf_csv,
        best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
        sklearn_version="1.6.1",
        model_evaluated="non_invasive_11",
        external_cohorts=ext_prov,
    )
    p_crlf = build_provenance_record(
        crlf_csv,
        best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
        sklearn_version="1.6.1",
        model_evaluated="non_invasive_11",
        external_cohorts=ext_prov,
    )
    assert p_lf["heart_csv_sha256"] == p_crlf["heart_csv_sha256"] == expected["heart_csv_sha256"]
    assert p_lf["fingerprint"] == p_crlf["fingerprint"] == expected["fingerprint"]
    assert p_lf["heart_csv_raw_sha256"] != p_crlf["heart_csv_raw_sha256"]

    # Changing shared PIPELINE_SPEC_CONFIG alters config_fingerprint & provenance
    with monkeypatch.context() as mp:
        mp.setitem(ml_common.PIPELINE_SPEC_CONFIG, "logreg_max_iter", 2000)
        p_changed = build_provenance_record(
            lf_csv,
            best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
            sklearn_version="1.6.1",
            model_evaluated="non_invasive_11",
            external_cohorts=ext_prov,
        )
        assert p_changed["config_fingerprint"] != expected["config_fingerprint"]

    # 1. Missing file fails unless allow_missing_external=True
    missing_path = tmp_path / "missing_eval.json"
    with pytest.raises(FileNotFoundError):
        export_model.load_external_validation_summary(
            expected_provenance=expected,
            eval_metrics_path=missing_path,
            allow_missing_external=False,
        )
    assert (
        export_model.load_external_validation_summary(
            expected_provenance=expected,
            eval_metrics_path=missing_path,
            allow_missing_external=True,
        )
        is None
    )

    # 2. Legacy/report without 'provenance' block fails loudly
    no_prov = _make_valid_eval_report(expected)
    del no_prov["provenance"]
    no_prov = _finalize_eval_report(no_prov)
    no_prov_path = tmp_path / "legacy_eval.json"
    no_prov_path.write_text(json.dumps(no_prov), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        export_model.load_external_validation_summary(
            expected_provenance=expected,
            eval_metrics_path=no_prov_path,
        )

    # 3. Any field drift in provenance fails loudly (even with allow_missing_external=True)
    for key, bad_val in (
        ("heart_csv_sha256", "0" * 64),
        ("config_fingerprint", "f" * 64),
        ("sklearn_version", "9.9.9"),
        ("best_c_map", {"full_13": 10.0, "non_invasive_11": 0.1}),
        ("model_evaluated", "full_13"),
        ("external_cohorts", {**ext_prov, "va": {**ext_prov["va"], "n_rows": 199}}),
        ("fingerprint", "a" * 64),
    ):
        tampered = _make_valid_eval_report(copy.deepcopy(expected))
        tampered["provenance"][key] = bad_val
        tampered = _finalize_eval_report(tampered)
        t_path = tmp_path / f"bad_{key}.json"
        t_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="provenance"):
            export_model.load_external_validation_summary(
                expected_provenance=expected,
                eval_metrics_path=t_path,
                allow_missing_external=True,
            )

    # 4. Exact matching provenance succeeds and preserves nullable empty Switzerland slice + >1 log_loss
    valid_report = _make_valid_eval_report(expected)
    valid_report["external_validation"]["results"]["switzerland"]["impossible_zeros_as_nan"]["log_loss"] = 1.8
    valid_report = _finalize_eval_report(valid_report)
    valid_path = tmp_path / "valid_eval.json"
    valid_path.write_text(json.dumps(valid_report), encoding="utf-8")
    summary = export_model.load_external_validation_summary(
        expected_provenance=expected,
        eval_metrics_path=valid_path,
    )
    assert summary is not None
    assert summary["model_evaluated"] == "non_invasive_11"
    assert summary["cohorts"]["switzerland"]["impossible_zeros_as_nan"]["log_loss"] == pytest.approx(1.8)
    assert summary["cohorts"]["switzerland"]["form_eligible_11"]["roc_auc"] is None
    assert set(summary["cohorts"].keys()) == {
        "hungarian",
        "switzerland",
        "va",
        "pooled_external",
    }


def test_strict_report_validation_rejects_corrupt_metrics_and_atomic_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strict export guard catches corrupt metrics/checksums/CIs & atomic export prevents partial writes."""
    ext_prov = official_external_cohorts_provenance()
    expected = build_provenance_record(
        ROOT / "data" / "heart.csv",
        best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
        sklearn_version="1.6.1",
        model_evaluated="non_invasive_11",
        external_cohorts=ext_prov,
    )
    base = _make_valid_eval_report(expected)

    def _apply_bad(mutator, *, resign: bool = True) -> dict[str, Any]:
        doc = copy.deepcopy(base)
        mutator(doc)
        return _finalize_eval_report(doc) if resign else doc

    cases: list[tuple[str, dict[str, Any], bool]] = [
        (
            "model_evaluated_full_13",
            _apply_bad(lambda d: d["external_validation"].update({"model_evaluated": "full_13"})),
            True,
        ),
        (
            "roc_auc_1_234",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["hungarian"]["raw"].update({"roc_auc": 1.234})
            ),
            True,
        ),
        (
            "zero_retraining_false",
            _apply_bad(lambda d: d["external_validation"].update({"zero_retraining": False})),
            True,
        ),
        (
            "eligible_gt_complete",
            _apply_bad(
                lambda d: d["external_validation"]["cohorts"]["hungarian"]["coverage"].update(
                    {"n_eligible_11": 50, "n_complete_11": 20}
                )
            ),
            True,
        ),
        (
            "ap_pr_auc_contradiction",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["hungarian"]["raw"].update(
                    {"average_precision": 0.81, "pr_auc": 0.80}
                )
            ),
            True,
        ),
        (
            "inverted_bootstrap_ci",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["hungarian"]["raw"]["bootstrap_ci"][
                    "roc_auc"
                ].update({"ci_95": [0.90, 0.70]})
            ),
            True,
        ),
        (
            "impossible_class_sum",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["hungarian"]["raw"].update({"n_neg": 999})
            ),
            True,
        ),
        (
            "empty_slice_zero_instead_of_none",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["switzerland"]["form_eligible_11"].update(
                    {"roc_auc": 0.0}
                )
            ),
            True,
        ),
        (
            "subtle_in_range_edit_without_content_sha_update",
            _apply_bad(
                lambda d: d["external_validation"]["results"]["hungarian"]["raw"].update({"roc_auc": 0.86}),
                resign=False,
            ),
            False,
        ),
    ]

    for name, bad_doc, _ in cases:
        bad_path = tmp_path / f"{name}.json"
        bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        # Even --allow-missing-external MUST NOT accept a present incompatible/corrupt file!
        with pytest.raises(ValueError, match=r".+"):
            export_model.load_external_validation_summary(
                expected_provenance=expected,
                eval_metrics_path=bad_path,
                allow_missing_external=True,
            )

    # Non-finite NaN/Inf rejected too
    nan_text = json.dumps(_make_valid_eval_report(expected)).replace("0.85", "NaN", 1)
    nan_path = tmp_path / "nan_eval.json"
    nan_path.write_text(nan_text, encoding="utf-8")
    with pytest.raises(ValueError):
        export_model.load_external_validation_summary(
            expected_provenance=expected,
            eval_metrics_path=nan_path,
            allow_missing_external=True,
        )

    # Atomic export test: failure during golden_cases leaves pre-existing model.json untouched
    out_dir = tmp_path / "atomic_out"
    out_dir.mkdir()
    sentinel_model = out_dir / "model.json"
    sentinel_golden = out_dir / "golden_cases.json"
    sentinel_model.write_text('{"sentinel": "model"}\n', encoding="utf-8")
    sentinel_golden.write_text('{"sentinel": "golden"}\n', encoding="utf-8")

    monkeypatch.setattr(
        export_model,
        "build_golden_cases",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected golden error")),
    )
    with pytest.raises(RuntimeError, match="injected golden error"):
        export_model.main(["--allow-missing-external", "--output-dir", str(out_dir), "--eval-metrics", str(tmp_path / "nonexistent.json")])
    assert sentinel_model.read_text(encoding="utf-8") == '{"sentinel": "model"}\n'
    assert sentinel_golden.read_text(encoding="utf-8") == '{"sentinel": "golden"}\n'


def test_runtime_modules_never_import_ml_or_scripts() -> None:
    """Production runtime (heart_risk/, app.py) stays free of scripts/ML dependencies."""
    forbidden_roots = {
        "scripts",
        "sklearn",
        "numpy",
        "pandas",
        "scipy",
        "joblib",
        "shap",
        "matplotlib",
        "seaborn",
    }
    runtime_files = [
        ROOT / "app.py",
        ROOT / "heart_risk" / "__init__.py",
        ROOT / "heart_risk" / "engine.py",
        ROOT / "heart_risk" / "presets.py",
    ]
    for path in runtime_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_roots, f"{path.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_roots, f"{path.name} imports from {node.module}"

    code = (
        "import sys; "
        "import heart_risk; "
        "mods = {m.split('.')[0] for m in sys.modules}; "
        "bad = mods & {'scripts','sklearn','numpy','pandas','scipy','joblib','shap','matplotlib','seaborn'}; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_presets_and_bounds_match_between_python_and_dart() -> None:
    """Ensure NUMERIC_BOUNDS, DEFAULT_INPUTS, and CLINICAL_PRESETS match Dart definitions."""
    from heart_risk.presets import CLINICAL_PRESETS, DEFAULT_INPUTS, NUMERIC_BOUNDS

    heart_model_src = (ROOT / "android_app" / "lib" / "heart_model.dart").read_text(encoding="utf-8")
    presets_dart_src = (ROOT / "android_app" / "lib" / "presets.dart").read_text(encoding="utf-8")

    bounds_match = re.search(
        r"kNumericBounds\s*=\s*<String,\s*\(\{double min, double max\}\)>\{(?P<body>.*?)\};",
        heart_model_src,
        re.DOTALL,
    )
    assert bounds_match is not None
    dart_bounds = {
        m.group(1): (float(m.group(2)), float(m.group(3)))
        for m in re.finditer(
            r"'([a-z_]+)'\s*:\s*\(\s*min:\s*([0-9.]+)\s*,\s*max:\s*([0-9.]+)\s*\)",
            bounds_match.group("body"),
        )
    }
    assert set(dart_bounds.keys()) == set(NUMERIC_BOUNDS.keys())
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        assert dart_bounds[col] == pytest.approx((float(lo), float(hi)))

    def _parse_dart_input_map(body: str) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for m in re.finditer(r"'([a-z_]+)'\s*:\s*(null|-?[0-9]+(?:\.[0-9]+)?)", body):
            out[m.group(1)] = None if m.group(2) == "null" else float(m.group(2))
        return out

    defaults_match = re.search(
        r"kDefaultInputs\s*=\s*<String,\s*double\?>\{(?P<body>.*?)\};",
        presets_dart_src,
        re.DOTALL,
    )
    assert defaults_match is not None
    dart_defaults = _parse_dart_input_map(defaults_match.group("body"))
    assert set(dart_defaults.keys()) == set(DEFAULT_INPUTS.keys())
    for col, val in DEFAULT_INPUTS.items():
        assert dart_defaults[col] == (None if val is None else pytest.approx(float(val)))

    mode_const_map = {
        "kModeFull13": "full_13",
        "kModeNonInvasive11": "non_invasive_11",
    }
    preset_pattern = re.compile(
        r"ClinicalPreset\(\s*id:\s*'([^']+)'.*?expectedMode:\s*(\w+),\s*"
        r"expectedBand:\s*RiskBand\.(\w+),\s*inputs:\s*<String,\s*double\?>\{(.*?)\}\s*,?\s*\)",
        re.DOTALL,
    )
    dart_presets = {}
    for m in preset_pattern.finditer(presets_dart_src):
        dart_presets[m.group(1)] = {
            "expected_mode": mode_const_map[m.group(2)],
            "expected_band": m.group(3),
            "inputs": _parse_dart_input_map(m.group(4)),
        }
    assert set(dart_presets.keys()) == set(CLINICAL_PRESETS.keys())
    for pid, py_preset in CLINICAL_PRESETS.items():
        dp = dart_presets[pid]
        assert dp["expected_mode"] == py_preset["expected_mode"], pid
        assert dp["expected_band"] == py_preset["expected_band"], pid
        assert set(dp["inputs"].keys()) == set(py_preset["inputs"].keys()), pid
        for col, py_val in py_preset["inputs"].items():
            assert dp["inputs"][col] == (
                None if py_val is None else pytest.approx(float(py_val))
            ), f"{pid}.{col}"


def test_compare_models_structural_and_numerical_checks() -> None:
    """compare_models rejects truncated coef, swapped feature order, stats drift & confirms 303/303 self-parity."""
    spec = json.loads((ROOT / "mobile_export" / "model.json").read_text(encoding="utf-8"))
    ok = compare_models.compare_model_specs(
        spec,
        copy.deepcopy(spec),
        coef_tol=1e-12,
        prob_tol=1e-12,
        heart_csv=ROOT / "data" / "heart.csv",
    )
    assert ok["max_coef_diff"] == 0.0
    assert ok["modes"]["full_13"]["n_rows_compared"] == 303
    assert ok["modes"]["non_invasive_11"]["class_mismatches_at_0_5"] == 0

    def _mutate(fn):
        c = copy.deepcopy(spec)
        fn(c)
        return c

    # 1. Truncated coef must fail loudly (unlike naive zip)
    trunc = _mutate(lambda s: s["models"]["full_13"].update({"coef": s["models"]["full_13"]["coef"][:-10]}))
    with pytest.raises(ValueError, match="length"):
        compare_models.compare_model_specs(spec, trunc)

    # 2. Swapped equal-length output_features must fail loudly
    def _swap_feats(s):
        feats = s["models"]["full_13"]["output_features"]
        i0 = feats.index("cat__sex_0.0")
        i1 = feats.index("cat__fbs_0.0")
        feats[i0], feats[i1] = feats[i1], feats[i0]

    with pytest.raises(ValueError, match="output_features"):
        compare_models.compare_model_specs(spec, _mutate(_swap_feats))

    # 3. Changed categorical categories / numeric scale / risk_bands / coef drift
    with pytest.raises(ValueError, match="categories"):
        compare_models.compare_model_specs(
            spec,
            _mutate(lambda s: s["models"]["full_13"]["categorical"]["thal"].update({"categories": [3.0, 6.0, 9.0]})),
        )
    with pytest.raises(ValueError, match="risk_bands"):
        compare_models.compare_model_specs(
            spec,
            _mutate(lambda s: s["risk_bands"].update({"low_max": 0.30})),
        )
    with pytest.raises(ValueError, match="coef_tol"):
        compare_models.compare_model_specs(
            spec,
            _mutate(lambda s: s["models"]["full_13"]["coef"].__setitem__(0, float(s["models"]["full_13"]["coef"][0]) + 0.01)),
            coef_tol=1e-5,
        )


def test_sync_readme_metrics_check_drift_and_idempotency(tmp_path: Path) -> None:
    """README metric sync detects single-cell drift in --check, preserves manual text & is idempotent."""
    tmp_readme = tmp_path / "README.md"
    metrics_path = ROOT / "docs" / "evaluation_metrics.json"
    orig_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tmp_readme.write_text(orig_readme, encoding="utf-8")

    # Initial sync brings marked blocks into exact sync with evaluation_metrics.json
    assert sync_readme_metrics.main(["--readme", str(tmp_readme), "--metrics", str(metrics_path)]) == 0
    assert sync_readme_metrics.main(["--check", "--readme", str(tmp_readme), "--metrics", str(metrics_path)]) == 0

    synced_text = tmp_readme.read_text(encoding="utf-8")
    # Stale ranges fixed, manual section outside markers preserved
    assert "[0.850, 0.968]" in synced_text
    assert "## Data Attribution & Licensing" in synced_text

    # Single cell / CI / count mutation must make --check fail (exit 1)
    drifted = synced_text.replace("`0.8913`", "`0.9999`", 1)
    assert drifted != synced_text
    tmp_readme.write_text(drifted, encoding="utf-8")
    assert sync_readme_metrics.main(["--check", "--readme", str(tmp_readme), "--metrics", str(metrics_path)]) == 1

    # Re-sync repairs cleanly and repeating sync causes zero byte drift
    assert sync_readme_metrics.main(["--readme", str(tmp_readme), "--metrics", str(metrics_path)]) == 0
    after_first = tmp_readme.read_bytes()
    assert sync_readme_metrics.main(["--readme", str(tmp_readme), "--metrics", str(metrics_path)]) == 0
    assert tmp_readme.read_bytes() == after_first
