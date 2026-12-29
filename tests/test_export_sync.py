"""Tests for reproducible asset synchronization, export provenance guard, and isolation."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_export import export_model, sync_mobile_assets  # noqa: E402
from scripts.ml_common import build_provenance_record  # noqa: E402


def _make_valid_eval_report(provenance: dict[str, Any]) -> dict[str, Any]:
    cohort_metrics = {
        "roc_auc": 0.85,
        "pr_auc": 0.80,
        "brier": 0.14,
        "ece_10bin": 0.08,
        "log_loss": 0.45,
        "mean_pred_prob": 0.42,
    }
    cohorts = {}
    results = {}
    for key in ("hungarian", "switzerland", "va", "pooled_external"):
        cohorts[key] = {
            "label": key,
            "n": 100,
            "n_pos": 40,
            "prevalence": 0.4,
            "chol_zero_count": 0,
            "trestbps_zero_count": 0,
        }
        results[key] = {
            "raw": dict(cohort_metrics),
            "impossible_zeros_as_nan": dict(cohort_metrics),
        }
    return {
        "provenance": provenance,
        "external_validation": {
            "model_evaluated": provenance["model_evaluated"],
            "zero_retraining": True,
            "cohorts": cohorts,
            "results": results,
        },
    }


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
    tmp_path: Path,
) -> None:
    """Export must refuse legacy/missing provenance or mismatched dataset/config/C reports."""
    expected = build_provenance_record(
        ROOT / "data" / "heart.csv",
        best_c_map={"full_13": 1.0, "non_invasive_11": 0.1},
        sklearn_version="1.6.1",
        model_evaluated="non_invasive_11",
    )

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
        ("fingerprint", "a" * 64),
    ):
        tampered = _make_valid_eval_report(copy.deepcopy(expected))
        tampered["provenance"][key] = bad_val
        t_path = tmp_path / f"bad_{key}.json"
        t_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="provenance"):
            export_model.load_external_validation_summary(
                expected_provenance=expected,
                eval_metrics_path=t_path,
                allow_missing_external=True,
            )

    # 4. Exact matching provenance succeeds and returns structured summary
    valid_path = tmp_path / "valid_eval.json"
    valid_path.write_text(json.dumps(_make_valid_eval_report(expected)), encoding="utf-8")
    summary = export_model.load_external_validation_summary(
        expected_provenance=expected,
        eval_metrics_path=valid_path,
    )
    assert summary is not None
    assert summary["model_evaluated"] == "non_invasive_11"
    assert set(summary["cohorts"].keys()) == {
        "hungarian",
        "switzerland",
        "va",
        "pooled_external",
    }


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
