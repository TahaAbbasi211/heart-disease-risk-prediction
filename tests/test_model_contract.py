"""Negative and contract tests for model.json schema v2 structural integrity."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from heart_risk.engine import HeartRiskEngine, ValidationError, classify_risk_band  # noqa: E402

MODEL_JSON = ROOT / "mobile_export" / "model.json"


def _base_spec() -> dict[str, Any]:
    return json.loads(MODEL_JSON.read_text(encoding="utf-8"))


def test_missing_risk_bands_rejected_consistently() -> None:
    spec = _base_spec()
    del spec["risk_bands"]
    with pytest.raises(ValidationError):
        HeartRiskEngine(spec)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda s: s.update({"schema_version": True}),
        lambda s: s.update({"default_mode": "invalid_mode"}),
        lambda s: s["models"]["full_13"].update(
            {"numeric_cols": ["age", "age", "chol", "thalach", "oldpeak"]}
        ),
        lambda s: s["models"]["full_13"]["numeric"]["age"].update({"scale": 0.0}),
        lambda s: s["models"]["full_13"]["numeric"]["age"].update({"mean": float("nan")}),
        lambda s: s["models"]["full_13"]["categorical"]["thal"].update({"mode": 99.0}),
        lambda s: s["models"]["full_13"]["categorical"]["cp"].update(
            {"categories": [1.0, 1.0, 3.0, 4.0]}
        ),
        lambda s: s["models"]["full_13"].update({"intercept": float("inf")}),
        lambda s: s["models"]["full_13"]["coef"].__setitem__(0, float("nan")),
        lambda s: s["models"]["non_invasive_11"]["categorical_cols"].append("ca"),
    ],
)
def test_corrupt_model_spec_rejected(mutator) -> None:
    spec = _base_spec()
    mutator(spec)
    with pytest.raises(ValidationError):
        HeartRiskEngine(spec)


def test_swapped_equal_length_output_features_rejected() -> None:
    """Swapping two equal-length output feature names must fail immediately on load."""
    spec = _base_spec()
    feats = spec["models"]["full_13"]["output_features"]
    i_sex0 = feats.index("cat__sex_0.0")
    i_fbs0 = feats.index("cat__fbs_0.0")
    assert len(feats[i_sex0]) == len(feats[i_fbs0])
    feats[i_sex0], feats[i_fbs0] = feats[i_fbs0], feats[i_sex0]
    with pytest.raises(ValidationError):
        HeartRiskEngine(spec)

    spec2 = _base_spec()
    feats2 = spec2["models"]["full_13"]["output_features"]
    i_cp1 = feats2.index("cat__cp_1.0")
    i_cp2 = feats2.index("cat__cp_2.0")
    assert len(feats2[i_cp1]) == len(feats2[i_cp2])
    feats2[i_cp1], feats2[i_cp2] = feats2[i_cp2], feats2[i_cp1]
    with pytest.raises(ValidationError):
        HeartRiskEngine(spec2)

    # Numeric feature order mismatch vs output_features
    spec3 = copy.deepcopy(_base_spec())
    feats3 = spec3["models"]["full_13"]["output_features"]
    feats3[0], feats3[1] = feats3[1], feats3[0]
    with pytest.raises(ValidationError):
        HeartRiskEngine(spec3)


def test_classify_risk_band_exact_boundaries() -> None:
    """Verify strict half-open boundary semantics [0, low_max), [low_max, moderate_max), [moderate_max, 1]."""
    for low_max, mod_max in ((0.35, 0.65), (0.25, 0.75)):
        assert classify_risk_band(low_max - 1e-9, low_max=low_max, moderate_max=mod_max) == "low"
        assert classify_risk_band(low_max, low_max=low_max, moderate_max=mod_max) == "moderate"
        assert classify_risk_band(mod_max - 1e-9, low_max=low_max, moderate_max=mod_max) == "moderate"
        assert classify_risk_band(mod_max, low_max=low_max, moderate_max=mod_max) == "high"


def test_weight_for_returns_exact_model_weight_and_rejects_unknown() -> None:
    engine = HeartRiskEngine(_base_spec())
    full_spec = engine.models["full_13"]
    ni_spec = engine.models["non_invasive_11"]

    for feat in ("num__age", "cat__ca_0.0", "cat__thal_3.0", "cat__fbs_1.0", "cat__cp_4.0"):
        idx = full_spec["output_features"].index(feat)
        assert engine.weight_for("full_13", feat) == pytest.approx(float(full_spec["coef"][idx]))

    ni_age_idx = ni_spec["output_features"].index("num__age")
    assert engine.weight_for("non_invasive_11", "num__age") == pytest.approx(float(ni_spec["coef"][ni_age_idx]))

    with pytest.raises(ValidationError):
        engine.weight_for("invalid_mode", "num__age")
    with pytest.raises(ValidationError):
        engine.weight_for("non_invasive_11", "cat__ca_0.0")
