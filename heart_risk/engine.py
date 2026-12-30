"""Pure-Python dual-mode inference and per-feature explainability engine.

Uses only the Python standard library and ``mobile_export/model.json`` v2.
Zero dependency on scikit-learn, joblib, numpy, pandas, or shap.

Input Decision Table (shared identically with ``android_app/lib/heart_model.dart``):
  1. Required core 11 features: ``age``, ``trestbps``, ``chol``, ``thalach``,
     ``oldpeak``, ``sex``, ``cp``, ``fbs``, ``restecg``, ``exang``, ``slope``.
     Optional invasive features: ``ca``, ``thal``. Unknown keys always fail.
  2. Strict interactive path (``predict``):
     - Rejects empty ``{}``, missing/``None`` core-11, ``bool``, ``NaN``, ``Inf``,
       non-numeric strings, out-of-bounds numbers, and invalid categorical codes.
     - Valid zero values (e.g. ``ca=0``, ``sex=0``, ``oldpeak=0.0``) are never
       treated as missing.
     - ``mode="auto"``: ``full_13`` iff both ``ca`` and ``thal`` are non-None &
       valid; ``non_invasive_11`` if either is missing/None (invalid non-None
       codes still raise).
     - ``mode="full_13"``: requires both ``ca`` and ``thal`` non-None & valid.
     - ``mode="non_invasive_11"``: excludes ``ca`` and ``thal`` from calculation
       (invalid non-None ``ca``/``thal`` codes still raise).
     - ``validate=False`` is disallowed on ``predict()``; use ``predict_research()``.
  3. Research / benchmark parity path (``predict_research``):
     - Explicit opt-in for reproducing sklearn pipelines, golden vectors, and
       imputation experiments. Records ``evaluation_path="research"`` plus exact
       per-column ``imputation_methods`` (``"train_median"`` / ``"train_mode"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .presets import (
    CATEGORICAL_CODES,
    DEFAULT_LOW_MAX,
    DEFAULT_MODERATE_MAX,
    INTEGER_NUMERIC_COLS,
    NUMERIC_BOUNDS,
)

EXPECTED_FORMAT = "heart-risk-linear-formula/2"
EXPECTED_SCHEMA_VERSION = 2
VALID_MODES = ("auto", "full_13", "non_invasive_11")
MODEL_KEYS = ("full_13", "non_invasive_11")
CORE_11_COLS = (
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
)
INVASIVE_2_COLS = ("ca", "thal")
ALL_13_COLS = CORE_11_COLS + INVASIVE_2_COLS
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "mobile_export" / "model.json"


class ValidationError(ValueError):
    """Raised when clinical inputs or model specifications are invalid."""


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid avoiding overflow for large |z|."""
    if isinstance(z, bool):
        raise ValidationError("Log-odds z cannot be a boolean.")
    try:
        val = float(z)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Log-odds z must be numeric, got {z!r}.") from exc
    if not math.isfinite(val):
        raise ValidationError(f"Log-odds z must be finite, got {val!r}.")

    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    ez = math.exp(val)
    return ez / (1.0 + ez)


def classify_risk_band(
    probability: float,
    *,
    low_max: float = DEFAULT_LOW_MAX,
    moderate_max: float = DEFAULT_MODERATE_MAX,
) -> str:
    """Map probability into educational display risk bands."""
    if probability < low_max:
        return "low"
    if probability < moderate_max:
        return "moderate"
    return "high"


@dataclass(frozen=True)
class FeatureContribution:
    """Exact linear contribution (delta_z) of one raw input column."""

    feature: str
    kind: str
    raw_value: float | None
    used_value: float
    delta_z: float
    imputed: bool
    unseen: bool
    output_feature: str | None
    imputation_method: str | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference and additive log-odds explanation output."""

    mode: str
    requested_mode: str
    probability: float
    probability_absent: float
    pred_class: int
    risk_band: str
    z: float
    intercept: float
    contributions: tuple[FeatureContribution, ...]
    imputed_cols: tuple[str, ...]
    unseen_cols: tuple[str, ...]
    evaluation_path: str = "strict"
    imputation_methods: Mapping[str, str] = field(default_factory=dict)

    def contribution_map(self) -> dict[str, float]:
        """Return {feature_name: delta_z} preserving model column order."""
        return {c.feature: c.delta_z for c in self.contributions}


def _coerce_value(col: str, raw: Any, *, validate: bool) -> float | None:
    """Coerce an optional numeric/categorical code while rejecting NaN/Inf."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValidationError(f"Input '{col}' cannot be a boolean ({raw!r}).")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Input '{col}' must be numeric or None, got {raw!r}.") from exc

    if math.isnan(val):
        if validate:
            raise ValidationError(f"Input '{col}' cannot be NaN.")
        return None
    if not math.isfinite(val):
        raise ValidationError(f"Input '{col}' must be finite, got {val!r}.")
    return val


def _require_finite_number(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValidationError(f"{context} cannot be a boolean.")
    if not isinstance(value, (int, float)):
        raise ValidationError(f"{context} must be numeric, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValidationError(f"{context} must be finite, got {value!r}.")
    return out


def _require_unique_str_list(value: Any, context: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{context} must be a non-empty list of strings.")
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ValidationError(f"{context}[{idx}] must be a non-empty string, got {item!r}.")
        if item in seen:
            raise ValidationError(f"{context} contains duplicate entry {item!r}.")
        seen.add(item)
        out.append(item)
    return out


def _parse_risk_bands(spec: Mapping[str, Any]) -> tuple[float, float]:
    """Read and validate mandatory risk_bands thresholds from model.json."""
    if "risk_bands" not in spec or spec.get("risk_bands") is None:
        raise ValidationError("Model spec missing required 'risk_bands' object.")
    rb = spec["risk_bands"]
    if not isinstance(rb, Mapping):
        raise ValidationError("Model spec 'risk_bands' must be a mapping.")

    if "low_max" not in rb or "moderate_max" not in rb:
        raise ValidationError("risk_bands must define both 'low_max' and 'moderate_max'.")
    low_max = _require_finite_number(rb["low_max"], "risk_bands['low_max']")
    moderate_max = _require_finite_number(rb["moderate_max"], "risk_bands['moderate_max']")

    if not (0.0 < low_max < moderate_max < 1.0):
        raise ValidationError(
            f"Invalid risk_bands ordering: low_max={low_max}, moderate_max={moderate_max}."
        )
    return low_max, moderate_max


_EXPECTED_NUMERIC_COLS = {"age", "trestbps", "chol", "thalach", "oldpeak"}
_EXPECTED_CATEGORICAL_COLS = {
    "full_13": {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"},
    "non_invasive_11": {"sex", "cp", "fbs", "restecg", "exang", "slope"},
}


def _validate_model_spec(name: str, spec: Mapping[str, Any]) -> None:
    """Verify full structural and positional consistency of one exported linear model block."""
    if not isinstance(spec, Mapping):
        raise ValidationError(f"Model '{name}' must be an object.")
    required_keys = (
        "numeric_cols",
        "categorical_cols",
        "numeric",
        "categorical",
        "output_features",
        "coef",
        "intercept",
    )
    for key in required_keys:
        if key not in spec:
            raise ValidationError(f"Model '{name}' missing required field '{key}'.")

    numeric_cols = _require_unique_str_list(spec["numeric_cols"], f"Model '{name}' numeric_cols")
    categorical_cols = _require_unique_str_list(
        spec["categorical_cols"], f"Model '{name}' categorical_cols"
    )
    overlap = set(numeric_cols) & set(categorical_cols)
    if overlap:
        raise ValidationError(f"Model '{name}' has overlapping numeric/categorical cols: {sorted(overlap)}.")
    if set(numeric_cols) != _EXPECTED_NUMERIC_COLS:
        raise ValidationError(
            f"Model '{name}' numeric_cols {numeric_cols} != expected {sorted(_EXPECTED_NUMERIC_COLS)}."
        )
    expected_cat = _EXPECTED_CATEGORICAL_COLS[name]
    if set(categorical_cols) != expected_cat:
        raise ValidationError(
            f"Model '{name}' categorical_cols {categorical_cols} != expected {sorted(expected_cat)}."
        )

    expected_input_cols = numeric_cols + categorical_cols
    if "input_features" in spec and spec["input_features"] is not None:
        in_feats = _require_unique_str_list(spec["input_features"], f"Model '{name}' input_features")
        if in_feats != expected_input_cols:
            raise ValidationError(
                f"Model '{name}' input_features {in_feats} != {expected_input_cols}."
            )
    if "n_input_features" in spec and spec["n_input_features"] is not None:
        n_in = spec["n_input_features"]
        if isinstance(n_in, bool) or not isinstance(n_in, int) or n_in != len(expected_input_cols):
            raise ValidationError(
                f"Model '{name}' n_input_features={n_in!r} != {len(expected_input_cols)}."
            )

    raw_numeric = spec["numeric"]
    if not isinstance(raw_numeric, Mapping) or set(raw_numeric.keys()) != set(numeric_cols):
        raise ValidationError(f"Model '{name}' numeric keys mismatch numeric_cols.")

    raw_categorical = spec["categorical"]
    if not isinstance(raw_categorical, Mapping) or set(raw_categorical.keys()) != set(categorical_cols):
        raise ValidationError(f"Model '{name}' categorical keys mismatch categorical_cols.")

    expected_output_features: list[str] = []
    for col in numeric_cols:
        stats = raw_numeric[col]
        if not isinstance(stats, Mapping):
            raise ValidationError(f"Model '{name}' numeric '{col}' must be a mapping.")
        _require_finite_number(stats.get("median"), f"Model '{name}' numeric '{col}'.median")
        _require_finite_number(stats.get("mean"), f"Model '{name}' numeric '{col}'.mean")
        scale = _require_finite_number(stats.get("scale"), f"Model '{name}' numeric '{col}'.scale")
        if scale <= 0.0:
            raise ValidationError(f"Model '{name}' numeric '{col}' scale must be > 0.")
        expected_output_features.append(f"num__{col}")

    cat_expected_blocks: list[tuple[str, float]] = []
    for col in categorical_cols:
        cat_spec = raw_categorical[col]
        if not isinstance(cat_spec, Mapping):
            raise ValidationError(f"Model '{name}' categorical '{col}' must be a mapping.")
        raw_cats = cat_spec.get("categories")
        if not isinstance(raw_cats, list) or not raw_cats:
            raise ValidationError(f"Model '{name}' categorical '{col}' must define non-empty categories.")
        allowed_domain = {float(x) for x in CATEGORICAL_CODES[col]}
        seen_cats: set[float] = set()
        parsed_cats: list[float] = []
        for idx, c in enumerate(raw_cats):
            cv = _require_finite_number(c, f"Model '{name}' categorical '{col}'.categories[{idx}]")
            if cv not in allowed_domain:
                raise ValidationError(
                    f"Model '{name}' categorical '{col}' contains disallowed category code {cv}; "
                    f"allowed: {sorted(allowed_domain)}."
                )
            if cv in seen_cats:
                raise ValidationError(f"Model '{name}' categorical '{col}' has duplicate category {cv}.")
            seen_cats.add(cv)
            parsed_cats.append(cv)
            cat_expected_blocks.append((col, cv))

        mode_val = _require_finite_number(cat_spec.get("mode"), f"Model '{name}' categorical '{col}'.mode")
        if mode_val not in seen_cats:
            raise ValidationError(
                f"Model '{name}' categorical '{col}' mode={mode_val} is not in categories {parsed_cats}."
            )

    output_features = _require_unique_str_list(spec["output_features"], f"Model '{name}' output_features")
    raw_coef = spec["coef"]
    if not isinstance(raw_coef, list) or not raw_coef:
        raise ValidationError(f"Model '{name}' coef must be a non-empty list.")
    coef = [_require_finite_number(w, f"Model '{name}' coef[{i}]") for i, w in enumerate(raw_coef)]
    _require_finite_number(spec["intercept"], f"Model '{name}' intercept")

    expected_dim = len(numeric_cols) + len(cat_expected_blocks)
    if len(coef) != len(output_features) or len(coef) != expected_dim:
        raise ValidationError(
            f"Model '{name}' dimension mismatch: coef={len(coef)}, "
            f"output_features={len(output_features)}, expected={expected_dim}."
        )

    # Positional verification catches swapped equal-length names (e.g. cat__sex_0.0 <-> cat__fbs_0.0).
    for idx, exp_num in enumerate(expected_output_features):
        if output_features[idx] != exp_num:
            raise ValidationError(
                f"Model '{name}' output_features[{idx}]={output_features[idx]!r} != expected {exp_num!r}."
            )
    offset = len(expected_output_features)
    for j, (col, cat_val) in enumerate(cat_expected_blocks):
        feat_name = output_features[offset + j]
        prefix = f"cat__{col}_"
        if not feat_name.startswith(prefix):
            raise ValidationError(
                f"Model '{name}' output_features[{offset + j}]={feat_name!r} does not match '{prefix}<val>'."
            )
        suffix = feat_name[len(prefix) :]
        try:
            parsed_suffix = float(suffix)
        except ValueError as exc:
            raise ValidationError(
                f"Model '{name}' output_features[{offset + j}]={feat_name!r} has non-numeric category suffix."
            ) from exc
        if parsed_suffix != cat_val:
            raise ValidationError(
                f"Model '{name}' output_features[{offset + j}]={feat_name!r} != expected category {cat_val}."
            )


def resolve_ap_metric(
    container: Mapping[str, Any],
    context: str,
    *,
    required: bool = True,
) -> Any:
    """Resolve average_precision / legacy pr_auc consistently and reject contradictions."""
    has_ap = "average_precision" in container
    has_pr = "pr_auc" in container
    ap_val = container.get("average_precision") if has_ap else None
    pr_val = container.get("pr_auc") if has_pr else None

    if has_ap and has_pr:
        if (ap_val is None) != (pr_val is None):
            raise ValidationError(
                f"{context}: average_precision={ap_val!r} contradicts pr_auc={pr_val!r}."
            )
        if isinstance(ap_val, Mapping) and isinstance(pr_val, Mapping):
            for key in ("mean", "std"):
                if key in ap_val or key in pr_val:
                    a = _require_finite_number(ap_val.get(key), f"{context}.average_precision[{key}]")
                    b = _require_finite_number(pr_val.get(key), f"{context}.pr_auc[{key}]")
                    if abs(a - b) > 1e-12:
                        raise ValidationError(
                            f"{context}: average_precision.{key}={a} contradicts pr_auc.{key}={b}."
                        )
            return ap_val
        if isinstance(ap_val, Mapping) != isinstance(pr_val, Mapping):
            raise ValidationError(
                f"{context}: average_precision and pr_auc have incompatible types."
            )
        if ap_val is not None and pr_val is not None:
            a = _require_finite_number(ap_val, f"{context}.average_precision")
            b = _require_finite_number(pr_val, f"{context}.pr_auc")
            if abs(a - b) > 1e-12:
                raise ValidationError(
                    f"{context}: average_precision={a} contradicts pr_auc={b}."
                )
        return ap_val

    if has_ap:
        return ap_val
    if has_pr:
        return pr_val
    if required:
        raise ValidationError(f"{context}: missing both 'average_precision' and 'pr_auc'.")
    return None


def _validate_optional_metadata(spec: Mapping[str, Any]) -> None:
    """Validate AP/pr_auc consistency across optional model and external validation metadata."""
    models = spec.get("models", {})
    for mkey, mblock in models.items():
        if not isinstance(mblock, Mapping):
            continue
        meta = mblock.get("metadata")
        if meta is None:
            continue
        if not isinstance(meta, Mapping):
            raise ValidationError(f"Model '{mkey}' metadata must be a mapping when present.")
        for sec in ("cv_10x5_repeated", "cv_10x5_nested", "test_61"):
            if sec in meta and meta[sec] is not None:
                sec_block = meta[sec]
                if not isinstance(sec_block, Mapping):
                    raise ValidationError(f"Model '{mkey}' metadata.{sec} must be a mapping.")
                resolve_ap_metric(sec_block, f"models.{mkey}.metadata.{sec}", required=True)

    top_meta = spec.get("metadata")
    if isinstance(top_meta, Mapping) and top_meta.get("external_validation") is not None:
        ext = top_meta["external_validation"]
        if not isinstance(ext, Mapping) or not isinstance(ext.get("cohorts"), Mapping):
            raise ValidationError("metadata.external_validation must contain a 'cohorts' mapping.")
        for ckey, cblock in ext["cohorts"].items():
            if not isinstance(cblock, Mapping):
                continue
            for variant in ("raw", "impossible_zeros_as_nan", "form_eligible_11"):
                vblock = cblock.get(variant)
                if isinstance(vblock, Mapping):
                    resolve_ap_metric(
                        vblock,
                        f"metadata.external_validation.cohorts.{ckey}.{variant}",
                        required=False,
                    )


class HeartRiskEngine:
    """Dual-mode pure-Python Logistic Regression engine with exact delta_z."""

    def __init__(self, spec: dict[str, Any]) -> None:
        if not isinstance(spec, Mapping):
            raise ValidationError("Model spec root must be a mapping.")
        sv = spec.get("schema_version")
        if (
            spec.get("format") != EXPECTED_FORMAT
            or type(sv) is not int
            or sv != EXPECTED_SCHEMA_VERSION
        ):
            raise ValidationError(
                f"Unsupported model spec format={spec.get('format')!r}, "
                f"schema_version={sv!r}."
            )
        if "default_mode" in spec:
            default_mode = spec["default_mode"]
            if not isinstance(default_mode, str) or default_mode not in MODEL_KEYS:
                raise ValidationError(
                    f"Model spec invalid default_mode={default_mode!r}; expected one of {MODEL_KEYS}."
                )
        else:
            default_mode = "full_13"
        if "positive_class" in spec:
            pc = spec["positive_class"]
            if type(pc) is not int or pc != 1:
                raise ValidationError(
                    f"Model spec invalid positive_class={pc!r}; expected integer 1."
                )
        if "positive_class_label" in spec:
            pcl = spec["positive_class_label"]
            if not isinstance(pcl, str) or pcl.strip().lower() != "disease":
                raise ValidationError(
                    f"Model spec invalid positive_class_label={pcl!r}; expected 'disease'."
                )
        models = spec.get("models")
        if not isinstance(models, dict):
            raise ValidationError("Model spec missing 'models' object.")
        for key in MODEL_KEYS:
            if key not in models:
                raise ValidationError(f"Model spec missing required mode '{key}'.")
            _validate_model_spec(key, models[key])

        _validate_optional_metadata(spec)
        self.low_max, self.moderate_max = _parse_risk_bands(spec)
        self.raw_spec: dict[str, Any] = spec
        self.models: dict[str, dict[str, Any]] = models
        self.default_mode: str = default_mode
        self.metadata: dict[str, Any] = dict(spec.get("metadata", {}))
        self._allowed_categories: dict[str, dict[str, set[float]]] = {
            key: {
                col: {float(c) for c in models[key]["categorical"][col]["categories"]}
                for col in models[key]["categorical_cols"]
            }
            for key in MODEL_KEYS
        }

    @classmethod
    def from_json_file(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "HeartRiskEngine":
        model_path = Path(path)
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        return cls(payload)

    def weight_for(self, mode: str, output_feature: str) -> float:
        """Return exact exported coefficient for an encoded output_feature in ``mode``."""
        if mode not in self.models:
            raise ValidationError(f"Unknown mode {mode!r}.")
        spec = self.models[mode]
        try:
            idx = spec["output_features"].index(output_feature)
        except ValueError as exc:
            raise ValidationError(
                f"Output feature {output_feature!r} not found in mode '{mode}'."
            ) from exc
        return float(spec["coef"][idx])

    def _validate_unknown_keys(self, inputs: Mapping[str, Any]) -> None:
        unknown_keys = sorted(set(inputs.keys()) - set(ALL_13_COLS))
        if unknown_keys:
            raise ValidationError(
                f"Unknown clinical input key(s): {unknown_keys}. Allowed keys: {list(ALL_13_COLS)}."
            )

    def _validate_optional_invasive(
        self, inputs: Mapping[str, Any], *, allow_nan_missing: bool
    ) -> tuple[float | None, float | None]:
        ca_val = _coerce_value("ca", inputs.get("ca"), validate=not allow_nan_missing)
        thal_val = _coerce_value("thal", inputs.get("thal"), validate=not allow_nan_missing)
        if not allow_nan_missing:
            allowed_ca = self._allowed_categories["full_13"]["ca"]
            if ca_val is not None and ca_val not in allowed_ca:
                raise ValidationError(
                    f"Input 'ca'={ca_val} is invalid; allowed values: {sorted(allowed_ca)}."
                )
            allowed_thal = self._allowed_categories["full_13"]["thal"]
            if thal_val is not None and thal_val not in allowed_thal:
                raise ValidationError(
                    f"Input 'thal'={thal_val} is invalid; allowed values: {sorted(allowed_thal)}."
                )
        return ca_val, thal_val

    def _evaluate_spec(
        self,
        inputs: Mapping[str, Any],
        *,
        requested_mode: str,
        active_mode: str,
        evaluation_path: str,
        allow_imputation: bool,
        allow_unseen: bool,
        enforce_bounds: bool,
    ) -> PredictionResult:
        spec = self.models[active_mode]
        coef: list[float] = [float(w) for w in spec["coef"]]
        output_features: list[str] = [str(f) for f in spec["output_features"]]
        intercept = float(spec["intercept"])

        contributions: list[FeatureContribution] = []
        imputed_cols: list[str] = []
        imputation_methods: dict[str, str] = {}
        unseen_cols: list[str] = []
        offset = 0

        for col in spec["numeric_cols"]:
            stats = spec["numeric"][col]
            raw_present = col in inputs and inputs[col] is not None
            raw_val = _coerce_value(col, inputs.get(col), validate=not allow_imputation)
            if raw_val is None:
                if not allow_imputation:
                    reason = "missing" if col not in inputs else "empty/None"
                    raise ValidationError(
                        f"Required input '{col}' is {reason}; strict inference does not impute core inputs."
                    )
                used_val = float(stats["median"])
                imputed = True
                imputation_method: str | None = "train_median"
                imputed_cols.append(col)
                imputation_methods[col] = imputation_method
            else:
                if not raw_present:
                    raise ValidationError(f"Required input '{col}' is missing.")
                if enforce_bounds and col in NUMERIC_BOUNDS:
                    lo, hi = NUMERIC_BOUNDS[col]
                    if raw_val < lo or raw_val > hi:
                        raise ValidationError(
                            f"Input '{col}'={raw_val} is outside physiological bounds [{lo}, {hi}]."
                        )
                if enforce_bounds and col in INTEGER_NUMERIC_COLS:
                    if abs(raw_val - round(raw_val)) > 1e-9:
                        raise ValidationError(
                            f"Input '{col}'={raw_val} must be a whole integer value without decimals."
                        )
                used_val = raw_val
                imputed = False
                imputation_method = None

            standardized = (used_val - float(stats["mean"])) / float(stats["scale"])
            delta_z = coef[offset] * standardized
            contributions.append(
                FeatureContribution(
                    feature=col,
                    kind="numeric",
                    raw_value=raw_val,
                    used_value=used_val,
                    delta_z=delta_z,
                    imputed=imputed,
                    unseen=False,
                    output_feature=output_features[offset],
                    imputation_method=imputation_method,
                )
            )
            offset += 1

        for col in spec["categorical_cols"]:
            cat = spec["categorical"][col]
            categories = [float(c) for c in cat["categories"]]
            raw_val = _coerce_value(col, inputs.get(col), validate=not allow_imputation)
            if raw_val is None:
                if not allow_imputation:
                    reason = "missing" if col not in inputs else "empty/None"
                    raise ValidationError(
                        f"Required input '{col}' is {reason}; strict inference does not impute '{active_mode}' inputs."
                    )
                used_val = float(cat["mode"])
                imputed = True
                imputation_method = "train_mode"
                imputed_cols.append(col)
                imputation_methods[col] = imputation_method
            else:
                used_val = raw_val
                imputed = False
                imputation_method = None

            matched_idx: int | None = None
            for idx, category in enumerate(categories):
                if used_val == category:
                    matched_idx = idx
                    break

            if matched_idx is not None:
                delta_z = coef[offset + matched_idx]
                out_feat: str | None = output_features[offset + matched_idx]
                unseen = False
            else:
                if not allow_unseen and raw_val is not None:
                    raise ValidationError(
                        f"Input '{col}'={raw_val} is invalid for mode '{active_mode}'; "
                        f"allowed values: {sorted(categories)}."
                    )
                delta_z = 0.0
                out_feat = None
                unseen = True
                unseen_cols.append(col)

            contributions.append(
                FeatureContribution(
                    feature=col,
                    kind="categorical",
                    raw_value=raw_val,
                    used_value=used_val,
                    delta_z=delta_z,
                    imputed=imputed,
                    unseen=unseen,
                    output_feature=out_feat,
                    imputation_method=imputation_method,
                )
            )
            offset += len(categories)

        z = intercept + sum(c.delta_z for c in contributions)
        prob = sigmoid(z)
        return PredictionResult(
            mode=active_mode,
            requested_mode=requested_mode,
            probability=prob,
            probability_absent=1.0 - prob,
            pred_class=1 if prob >= 0.5 else 0,
            risk_band=classify_risk_band(
                prob, low_max=self.low_max, moderate_max=self.moderate_max
            ),
            z=z,
            intercept=intercept,
            contributions=tuple(contributions),
            imputed_cols=tuple(imputed_cols),
            unseen_cols=tuple(unseen_cols),
            evaluation_path=evaluation_path,
            imputation_methods=imputation_methods,
        )

    def predict(
        self,
        inputs: Mapping[str, Any],
        mode: str = "auto",
        *,
        validate: bool = True,
    ) -> PredictionResult:
        """Strict interactive inference rejecting missing core inputs, unknown keys, and invalid codes."""
        if not validate:
            raise ValidationError(
                "validate=False has been removed from interactive predict() for clinical safety. "
                "Use predict_research(...) when training/golden-case imputation or unseen-category parity is required."
            )
        if not isinstance(inputs, Mapping):
            raise ValidationError("inputs must be a mapping of feature names to values.")
        if mode not in VALID_MODES:
            raise ValidationError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}.")

        self._validate_unknown_keys(inputs)
        ca_val, thal_val = self._validate_optional_invasive(inputs, allow_nan_missing=False)

        if mode == "auto":
            active_mode = "full_13" if (ca_val is not None and thal_val is not None) else "non_invasive_11"
        elif mode == "full_13":
            if ca_val is None or thal_val is None:
                raise ValidationError(
                    "Explicit mode 'full_13' requires both 'ca' and 'thal' to be present and non-None. "
                    "Use mode='auto', mode='non_invasive_11', or predict_research()."
                )
            active_mode = "full_13"
        else:
            active_mode = "non_invasive_11"

        return self._evaluate_spec(
            inputs,
            requested_mode=mode,
            active_mode=active_mode,
            evaluation_path="strict",
            allow_imputation=False,
            allow_unseen=False,
            enforce_bounds=True,
        )

    def predict_research(
        self,
        inputs: Mapping[str, Any],
        mode: str = "auto",
        *,
        allow_imputation: bool = True,
        allow_unseen: bool = True,
        enforce_bounds: bool = False,
    ) -> PredictionResult:
        """Research/parity inference supporting explicit documented imputation and unseen categories."""
        if not isinstance(inputs, Mapping):
            raise ValidationError("inputs must be a mapping of feature names to values.")
        if mode not in VALID_MODES:
            raise ValidationError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}.")

        self._validate_unknown_keys(inputs)
        ca_val, thal_val = self._validate_optional_invasive(inputs, allow_nan_missing=allow_imputation)
        if not allow_unseen:
            allowed_ca = self._allowed_categories["full_13"]["ca"]
            if ca_val is not None and ca_val not in allowed_ca:
                raise ValidationError(f"Input 'ca'={ca_val} is invalid; allowed values: {sorted(allowed_ca)}.")
            allowed_thal = self._allowed_categories["full_13"]["thal"]
            if thal_val is not None and thal_val not in allowed_thal:
                raise ValidationError(f"Input 'thal'={thal_val} is invalid; allowed values: {sorted(allowed_thal)}.")

        if mode == "auto":
            active_mode = "full_13" if (ca_val is not None and thal_val is not None) else "non_invasive_11"
        else:
            active_mode = mode

        return self._evaluate_spec(
            inputs,
            requested_mode=mode,
            active_mode=active_mode,
            evaluation_path="research",
            allow_imputation=allow_imputation,
            allow_unseen=allow_unseen,
            enforce_bounds=enforce_bounds,
        )


@lru_cache(maxsize=4)
def load_default_engine(path: str | Path = DEFAULT_MODEL_PATH) -> HeartRiskEngine:
    """Load and cache a HeartRiskEngine from ``model.json``."""
    return HeartRiskEngine.from_json_file(path)


def predict(
    inputs: Mapping[str, Any],
    mode: str = "auto",
    *,
    validate: bool = True,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> PredictionResult:
    """Strict interactive entry point using the cached default HeartRiskEngine."""
    return load_default_engine(str(Path(model_path).resolve())).predict(
        inputs, mode=mode, validate=validate
    )


def predict_research(
    inputs: Mapping[str, Any],
    mode: str = "auto",
    *,
    allow_imputation: bool = True,
    allow_unseen: bool = True,
    enforce_bounds: bool = False,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> PredictionResult:
    """Research/parity entry point using the cached default HeartRiskEngine."""
    return load_default_engine(str(Path(model_path).resolve())).predict_research(
        inputs,
        mode=mode,
        allow_imputation=allow_imputation,
        allow_unseen=allow_unseen,
        enforce_bounds=enforce_bounds,
    )
