"""Headless Streamlit AppTest tests for bilingual dual-mode app.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
APP_PATH = str(ROOT / "app.py")

from heart_risk import CLINICAL_PRESETS, DEFAULT_INPUTS, load_default_engine  # noqa: E402


def _populate_inputs(at: AppTest, profile: dict[str, object]) -> AppTest:
    """Populate all 13 clinical controls explicitly (mirroring real user entry)."""
    at.number_input(key="input_age").set_value(int(profile["age"]))  # type: ignore[arg-type]
    at.selectbox(key="input_sex").set_value(int(profile["sex"]))  # type: ignore[arg-type]
    at.selectbox(key="input_cp").set_value(int(profile["cp"]))  # type: ignore[arg-type]
    at.number_input(key="input_trestbps").set_value(int(profile["trestbps"]))  # type: ignore[arg-type]
    at.number_input(key="input_chol").set_value(int(profile["chol"]))  # type: ignore[arg-type]
    at.selectbox(key="input_fbs").set_value(int(profile["fbs"]))  # type: ignore[arg-type]
    at.selectbox(key="input_restecg").set_value(int(profile["restecg"]))  # type: ignore[arg-type]
    at.number_input(key="input_thalach").set_value(int(profile["thalach"]))  # type: ignore[arg-type]
    at.selectbox(key="input_exang").set_value(int(profile["exang"]))  # type: ignore[arg-type]
    at.number_input(key="input_oldpeak").set_value(float(profile["oldpeak"]))  # type: ignore[arg-type]
    at.selectbox(key="input_slope").set_value(int(profile["slope"]))  # type: ignore[arg-type]
    ca_w = "unknown" if profile["ca"] is None else int(profile["ca"])  # type: ignore[arg-type]
    thal_w = "unknown" if profile["thal"] is None else int(profile["thal"])  # type: ignore[arg-type]
    at.selectbox(key="input_ca").set_value(ca_w)
    at.selectbox(key="input_thal").set_value(thal_w)
    return at.run()


def test_initial_render_starts_fresh_without_personal_risk() -> None:
    """Fresh launch must show zero probability metrics and default ca/thal to Unknown."""
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert any("Educational" in w.value for w in at.warning)
    assert len(at.metric) == 0
    assert at.session_state["profile_origin"] == "fresh"
    assert at.session_state["last_prediction_probability"] is None
    assert at.selectbox(key="input_ca").value == "unknown"
    assert at.selectbox(key="input_thal").value == "unknown"
    assert at.number_input(key="input_age").value is None
    assert at.selectbox(key="input_sex").value is None
    assert any("Fresh profile" in s.value for s in at.subheader)


def test_canonical_male_55_sample_still_yields_5_6_percent() -> None:
    """Independent regression: entering the canonical Male-55 profile produces 5.6%."""
    engine = load_default_engine()
    expected = engine.predict(DEFAULT_INPUTS, mode="auto")

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at = _populate_inputs(at, DEFAULT_INPUTS)
    assert not at.exception
    assert len(at.metric) >= 2
    assert at.metric[0].value == "5.6%"
    assert "Full Clinical" in at.metric[1].value
    assert math.isclose(
        at.session_state["last_prediction_probability"],
        expected.probability,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_language_toggle_en_fa_and_persian_model_card() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert any("پیش‌بینی ریسک بیماری قلبی" in t.value for t in at.title)
    assert any("آموزشی" in w.value for w in at.warning)
    assert len(at.metric) == 0
    assert any("پروفایل تازه" in s.value for s in at.subheader)

    all_markdown = "\n".join(m.value for m in at.markdown)
    all_captions = "\n".join(c.value for c in at.caption)
    assert "معیار" in all_markdown
    assert "بیمارستان مجارستان" in all_markdown
    assert "اعتبارسنجی ۵تایی روی داده‌ی آموزش" in all_captions
    for leaked in ("Held-Out Test", "5-fold train CV ROC-AUC", "Raw AUC", "Mean Pred vs Obs"):
        assert leaked not in all_markdown
        assert leaked not in all_captions

    at.radio(key="lang").set_value("en").run()
    assert not at.exception
    assert any("Heart Disease Risk Prediction" in t.value for t in at.title)


def test_mode_toggle_and_unknown_ca_thal_auto_routing() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at = _populate_inputs(at, DEFAULT_INPUTS)
    assert not at.exception

    at.radio(key="mode_choice").set_value("non_invasive_11").run()
    assert not at.exception
    assert "Non-Invasive Screening" in at.metric[1].value

    at.radio(key="mode_choice").set_value("full_13").run()
    assert not at.exception
    at.selectbox(key="input_ca").set_value("unknown").run()
    assert not at.exception
    assert "Non-Invasive Screening" in at.metric[1].value
    assert any("non_invasive_11" in i.value for i in at.info)

    at.selectbox(key="input_ca").set_value(0).run()
    at.selectbox(key="input_thal").set_value("unknown").run()
    assert not at.exception
    assert "Non-Invasive Screening" in at.metric[1].value
    assert any("non_invasive_11" in i.value for i in at.info)


def test_clinical_presets_provenance_edit_and_clear_fresh() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    assert len(at.success) >= 1
    assert "Full Clinical" in at.metric[1].value
    assert at.session_state["profile_origin"] == "sample"
    assert any("Illustrative sample active" in i.value for i in at.info)

    # Editing a sample field preserves provenance of remaining fields
    at.number_input(key="input_age").set_value(61).run()
    assert not at.exception
    assert at.session_state["profile_origin"] == "sample_edited"
    assert at.session_state["edited_sample_fields"] == ["age"]
    assert any("Sample modified" in i.value and "Age" in i.value for i in at.info)

    # Clear All & Start Fresh wipes every value and derived metric
    at.button(key="btn_reset_profile").click().run()
    assert not at.exception
    assert len(at.metric) == 0
    assert at.session_state["profile_origin"] == "fresh"
    assert at.session_state["last_prediction_probability"] is None
    assert at.number_input(key="input_age").value is None
    assert at.selectbox(key="input_ca").value == "unknown"

    at.button(key="preset_moderate_risk").click().run()
    assert not at.exception
    assert any("Moderate" in w.value for w in at.warning)

    at.button(key="preset_high_risk_full").click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Full Clinical" in at.metric[1].value

    at.button(key="preset_high_risk_non_invasive").click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Non-Invasive Screening" in at.metric[1].value


def test_mode_roundtrip_preserves_ca_thal_without_silent_reset() -> None:
    """Regression test: switching full_13 -> non_invasive_11 -> full_13 keeps ca=3, thal=7."""
    engine = load_default_engine()
    profile = {**DEFAULT_INPUTS, "ca": 3, "thal": 7}
    expected_full = engine.predict(profile, mode="auto")
    expected_ni = engine.predict({**profile, "ca": None, "thal": None}, mode="non_invasive_11")

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at = _populate_inputs(at, profile)
    assert not at.exception
    assert at.metric[0].value == f"{expected_full.probability:.1%}"
    assert "Full Clinical" in at.metric[1].value

    at.radio(key="mode_choice").set_value("non_invasive_11").run()
    assert not at.exception
    assert at.metric[0].value == f"{expected_ni.probability:.1%}"
    assert "Non-Invasive Screening" in at.metric[1].value

    at.radio(key="mode_choice").set_value("full_13").run()
    assert not at.exception
    assert at.selectbox(key="input_ca").value == 3
    assert at.selectbox(key="input_thal").value == 7
    assert at.metric[0].value == f"{expected_full.probability:.1%}"
    assert "Full Clinical" in at.metric[1].value
    assert math.isclose(
        at.session_state["last_prediction_probability"],
        expected_full.probability,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


@pytest.mark.parametrize("lang", ["en", "fa"])
@pytest.mark.parametrize(
    ("ca_widget", "thal_widget", "expected_auto_mode"),
    [
        (3, 7, "full_13"),
        ("unknown", 7, "non_invasive_11"),
        (3, "unknown", "non_invasive_11"),
        ("unknown", "unknown", "non_invasive_11"),
    ],
)
def test_roundtrip_explicit_and_unknown_ca_thal_bilingual(
    lang: str,
    ca_widget: int | str,
    thal_widget: int | str,
    expected_auto_mode: str,
) -> None:
    """Explicit, single-unknown, and both-unknown ca/thal survive multi-roundtrip and lang switches."""
    engine = load_default_engine()
    ca_val = None if ca_widget == "unknown" else int(ca_widget)
    thal_val = None if thal_widget == "unknown" else int(thal_widget)
    profile = {**DEFAULT_INPUTS, "age": 64, "ca": ca_val, "thal": thal_val}

    expected_auto = engine.predict(profile, mode="auto")
    expected_ni = engine.predict({**profile, "ca": None, "thal": None}, mode="non_invasive_11")
    assert expected_auto.mode == expected_auto_mode

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
        assert not at.exception

    at = _populate_inputs(at, profile)
    assert not at.exception

    assert at.session_state["last_prediction_mode"] == expected_auto_mode
    assert math.isclose(
        at.session_state["last_prediction_probability"],
        expected_auto.probability,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    other_lang = "fa" if lang == "en" else "en"
    for cycle in range(2):
        at.radio(key="mode_choice").set_value("non_invasive_11").run()
        assert not at.exception
        assert at.session_state["last_prediction_mode"] == "non_invasive_11"
        assert math.isclose(
            at.session_state["last_prediction_probability"],
            expected_ni.probability,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        assert at.session_state["profile_state"]["ca"] == ca_val
        assert at.session_state["profile_state"]["thal"] == thal_val

        if cycle == 0:
            at.radio(key="lang").set_value(other_lang).run()
            assert not at.exception
            assert math.isclose(
                at.session_state["last_prediction_probability"],
                expected_ni.probability,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )

        at.radio(key="mode_choice").set_value("full_13").run()
        assert not at.exception
        assert at.selectbox(key="input_ca").value == ca_widget
        assert at.selectbox(key="input_thal").value == thal_widget
        assert at.session_state["profile_state"]["age"] == 64
        assert at.session_state["profile_state"]["ca"] == ca_val
        assert at.session_state["profile_state"]["thal"] == thal_val
        assert at.session_state["last_prediction_mode"] == expected_auto_mode
        assert math.isclose(
            at.session_state["last_prediction_probability"],
            expected_auto.probability,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        if expected_auto_mode == "non_invasive_11":
            assert any("non_invasive_11" in i.value for i in at.info)


@pytest.mark.parametrize("lang", ["en", "fa"])
def test_preset_switch_and_reset_prevent_stale_profile_leak(lang: str) -> None:
    """Loading a preset or clearing to fresh wipes all prior profile_state fields."""
    engine = load_default_engine()
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()

    at = _populate_inputs(at, {**DEFAULT_INPUTS, "age": 71, "cp": 4, "ca": 3, "thal": 7})
    assert not at.exception

    # Switch to non-invasive preset: old ca=3, thal=7, age=71 must NOT leak
    at.button(key="preset_high_risk_non_invasive").click().run()
    assert not at.exception
    hi_ni = CLINICAL_PRESETS["high_risk_non_invasive"]["inputs"]
    expected_hi_ni = engine.predict(hi_ni, mode="non_invasive_11")
    assert at.session_state["profile_state"] == hi_ni
    assert at.session_state["profile_origin"] == "sample"
    assert math.isclose(
        at.session_state["last_prediction_probability"],
        expected_hi_ni.probability,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # Reveal invasive controls: ca/thal must hydrate as "unknown", never 3/7
    at.radio(key="mode_choice").set_value("full_13").run()
    assert not at.exception
    assert at.selectbox(key="input_ca").value == "unknown"
    assert at.selectbox(key="input_thal").value == "unknown"
    assert at.session_state["last_prediction_mode"] == "non_invasive_11"

    # Switch to full preset, then clear from non-invasive mode -> clean fresh state
    at.button(key="preset_high_risk_full").click().run()
    assert not at.exception
    hi_full = CLINICAL_PRESETS["high_risk_full"]["inputs"]
    assert at.session_state["profile_state"] == hi_full

    at.radio(key="mode_choice").set_value("non_invasive_11").run()
    at.button(key="btn_reset_profile").click().run()
    assert not at.exception
    assert at.radio(key="mode_choice").value == "full_13"
    assert all(v is None for v in at.session_state["profile_state"].values())
    assert at.session_state["profile_origin"] == "fresh"
    assert at.session_state["last_prediction_probability"] is None
    assert at.number_input(key="input_age").value is None
    assert at.selectbox(key="input_ca").value == "unknown"
    assert at.selectbox(key="input_thal").value == "unknown"
    assert len(at.metric) == 0


def test_dynamic_risk_bands_and_model_weights_in_en_and_fa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Experimental risk_bands (25% / 75%) & model weights drive EN/FA bands, notes & explanations."""
    raw = json.loads((ROOT / "mobile_export" / "model.json").read_text(encoding="utf-8"))
    raw["risk_bands"] = {
        "low_max": 0.25,
        "moderate_max": 0.75,
        "note": "Experimental test thresholds.",
    }
    tmp_model = tmp_path / "experimental_model.json"
    tmp_model.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setenv("HEART_RISK_MODEL_PATH", str(tmp_model))

    from heart_risk import HeartRiskEngine  # noqa: E402

    exp_engine = HeartRiskEngine.from_json_file(tmp_model)
    ca0_w = f"{exp_engine.weight_for('full_13', 'cat__ca_0.0'):+.4f}"
    thal3_w = f"{exp_engine.weight_for('full_13', 'cat__thal_3.0'):+.4f}"
    age_full_w = f"{exp_engine.weight_for('full_13', 'num__age'):+.4f}"
    age_ni_w = f"{exp_engine.weight_for('non_invasive_11', 'num__age'):+.4f}"
    fbs1_w = f"{exp_engine.weight_for('full_13', 'cat__fbs_1.0'):+.4f}"
    cp4_w = f"{exp_engine.weight_for('full_13', 'cat__cp_4.0'):+.4f}"

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # Moderate preset (~56%) falls in Moderate band (25% - 75%); mask thal -> triggers auto-route banner
    at.button(key="preset_moderate_risk").click().run()
    at.selectbox(key="input_thal").set_value("unknown").run()
    assert not at.exception

    # Check EN dynamic band, separated 0.50 cutoff note, auto-route weights, and caveat weights
    assert any("Moderate risk band (25% – 75%)" in w.value for w in at.warning)
    en_captions = "\n".join(c.value for c in at.caption)
    assert "<25% lower, 25–75% moderate, ≥75% higher" in en_captions
    assert "0.50 (50%)" in en_captions
    en_info = "\n".join(i.value for i in at.info)
    assert ca0_w in en_info and thal3_w in en_info
    en_md = "\n".join(m.value for m in at.markdown)
    assert age_full_w in en_md and age_ni_w in en_md and fbs1_w in en_md and cp4_w in en_md

    # High-risk preset (~99.7%) -> Higher band (>= 75%)
    at.button(key="preset_high_risk_full").click().run()
    assert not at.exception
    assert any("Higher risk band (≥ 75%)" in e.value for e in at.error)

    # Low-risk preset (~5.6%) in FA -> Lower band (< 25%), separated 0.50 note, auto-route & caveat
    at.radio(key="lang").set_value("fa").run()
    at.button(key="preset_low_risk").click().run()
    at.selectbox(key="input_ca").set_value("unknown").run()
    assert not at.exception
    assert any("ریسک کمتر (< 25%)" in s.value for s in at.success)
    fa_captions = "\n".join(c.value for c in at.caption)
    assert "<25% کمتر، 25–75% متوسط، ≥75% بالاتر" in fa_captions
    assert "0.50 (50%)" in fa_captions
    fa_info = "\n".join(i.value for i in at.info)
    assert ca0_w in fa_info and thal3_w in fa_info
    assert "نه اختلاف ثابت دو مدل" in fa_info
    fa_md = "\n".join(m.value for m in at.markdown)
    assert age_full_w in fa_md and age_ni_w in fa_md and fbs1_w in fa_md and cp4_w in fa_md


def test_stage7_educational_interpretation_locale_invariance_and_model_card() -> None:
    """Verify EN<->FA keeps probability/z/mode identical, shows educational cues & updated Model Card."""
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    at.button(key="preset_high_risk_non_invasive").click().run()
    assert not at.exception
    prob_en = at.session_state["last_prediction_probability"]
    z_en = at.session_state["last_prediction_z"]
    mode_en = at.session_state["last_prediction_mode"]
    assert prob_en is not None and mode_en == "non_invasive_11"

    en_info = "\n".join(i.value for i in at.info)
    assert "UCI heart-disease label" in en_info
    assert "**not** a medical diagnosis" in en_info
    assert "developing heart disease over coming years" in en_info
    assert "`ca` and `thal` excluded from math" in en_info
    assert any(
        e.icon == ":material/error:" and "Higher risk band" in e.value
        for e in at.error
    )

    en_md = "\n".join(m.value for m in at.markdown)
    assert "Phase 2" not in en_md
    assert "Nested 10×5" in en_md
    assert "AP (PR-AUC)" in en_md
    assert "`0/123` · `N/A`" in en_md
    assert "[0.923, 0.996]" in en_md
    assert "[0.851, 0.929]" in en_md
    en_captions = "\n".join(c.value for c in at.caption)
    assert "26/28" in en_captions

    # Switch to Persian and verify exact numerical invariance + Persian cues
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert at.session_state["last_prediction_probability"] == pytest.approx(prob_en, abs=1e-12)
    assert at.session_state["last_prediction_z"] == pytest.approx(z_en, abs=1e-12)
    assert at.session_state["last_prediction_mode"] == mode_en

    fa_info = "\n".join(i.value for i in at.info)
    assert "داده‌های مشابه UCI" in fa_info
    assert "برای تشخیص پزشکی یا پیش‌بینی ابتلا در سال‌های آینده طراحی نشده است" in fa_info
    assert any(
        e.icon == ":material/error:" and "ریسک بالاتر" in e.value
        for e in at.error
    )

    fa_md = "\n".join(m.value for m in at.markdown)
    assert "فاز ۲" not in fa_md
    assert "direction: rtl" in fa_md
    assert ".ltr-iso" in fa_md
    assert "`0/123` · `N/A`" in fa_md
    fa_captions = "\n".join(c.value for c in at.caption)
    assert "حساسیت `26/28`" in fa_captions


def test_web_what_if_sensitivity_parity_disabled_mask_and_reset() -> None:
    """Verify web What-If sliders, invasive-mask guard, reset, and bilingual captions."""
    engine = load_default_engine()
    hi_full = CLINICAL_PRESETS["high_risk_full"]["inputs"]

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # Load Full-13 preset -> What-If invasive mask starts unchecked & enabled
    at.button(key="preset_high_risk_full").click().run()
    assert not at.exception
    mask_cb = at.checkbox(key="whatif_mask_invasive")
    assert mask_cb.disabled is False
    assert mask_cb.value is False
    base_prob = at.session_state["last_prediction_probability"]
    assert at.session_state["last_whatif_probability"] == pytest.approx(base_prob, abs=1e-12)

    # Adjust cholesterol and toggle invasive mask -> matches engine non_invasive_11 prediction
    at.slider(key="whatif_chol").set_value(180)
    at.checkbox(key="whatif_mask_invasive").set_value(True)
    at.run()
    assert not at.exception
    expected_sim = engine.predict(
        {**hi_full, "chol": 180, "ca": None, "thal": None},
        mode="non_invasive_11",
    )
    assert at.session_state["last_whatif_probability"] == pytest.approx(
        expected_sim.probability, abs=1e-12
    )

    # Reset What-If sliders back to baseline
    at.button(key="btn_whatif_reset").click().run()
    assert not at.exception
    assert at.slider(key="whatif_chol").value == int(hi_full["chol"])  # type: ignore[arg-type]
    assert at.checkbox(key="whatif_mask_invasive").value is False
    assert at.session_state["last_whatif_probability"] == pytest.approx(base_prob, abs=1e-12)

    # Switch to non-invasive preset -> What-If mask checkbox must be locked/disabled
    at.button(key="preset_high_risk_non_invasive").click().run()
    assert not at.exception
    ni_cb = at.checkbox(key="whatif_mask_invasive")
    assert ni_cb.disabled is True
    assert ni_cb.value is True
    assert any("Locked on" in c.value and "non_invasive_11" in c.value for c in at.caption)

    # Persian What-If non-causal framing check
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert any("توصیفی و غیرعلّی" in c.value for c in at.caption)


def test_web_handles_validation_error_gracefully_and_clears_stale_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ValidationError from engine.predict renders bilingual error card & clears stale values."""
    from heart_risk import ValidationError  # noqa: E402
    from heart_risk.engine import HeartRiskEngine  # noqa: E402

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    assert at.session_state["last_prediction_probability"] is not None
    assert at.session_state["last_whatif_probability"] is not None

    def _raise_validation(*args, **kwargs):  # noqa: ARG001
        raise ValidationError("Simulated out-of-range test value")

    monkeypatch.setattr(HeartRiskEngine, "predict", _raise_validation)
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert at.session_state["last_prediction_probability"] is None
    assert at.session_state["last_prediction_mode"] is None
    assert at.session_state["last_prediction_z"] is None
    assert at.session_state["last_whatif_probability"] is None
    assert any("نامعتبر بودن" in e.value and e.icon == ":material/error:" for e in at.error)


def test_web_what_if_override_contract_and_same_preset_reset() -> None:
    """Only changed What-If sliders stay overridden; same-preset reclick resets What-If."""
    engine = load_default_engine()
    low_in = CLINICAL_PRESETS["low_risk"]["inputs"]

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    # Scenario A: Low-risk -> What-If trestbps=140 -> baseline chol=300
    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    at.slider(key="whatif_trestbps").set_value(140).run()
    assert not at.exception

    at.number_input(key="input_chol").set_value(300).run()
    assert not at.exception

    expected_base = engine.predict({**low_in, "chol": 300}, mode="auto")
    expected_sim = engine.predict({**low_in, "trestbps": 140, "chol": 300}, mode="auto")
    assert at.session_state["profile_state"]["trestbps"] == 118
    assert at.session_state["profile_state"]["chol"] == 300
    assert at.slider(key="whatif_trestbps").value == 140
    assert at.slider(key="whatif_chol").value == 300
    assert at.session_state["last_prediction_probability"] == pytest.approx(
        expected_base.probability, abs=1e-12
    )
    assert at.session_state["last_whatif_probability"] == pytest.approx(
        expected_sim.probability, abs=1e-12
    )

    # Scenario B: Re-clicking the SAME preset must reset What-If back to 195
    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    at.slider(key="whatif_chol").set_value(220).run()
    assert at.slider(key="whatif_chol").value == 220

    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    expected_low = engine.predict(low_in, mode="auto")
    assert at.slider(key="whatif_chol").value == 195
    assert at.session_state["last_whatif_probability"] == pytest.approx(
        expected_low.probability, abs=1e-12
    )

    # Scenario C: Slider edited -> ca=unknown -> ca=0 restores full_13 unless manually masked
    at.slider(key="whatif_trestbps").set_value(140).run()
    at.selectbox(key="input_ca").set_value("unknown").run()
    assert at.checkbox(key="whatif_mask_invasive").value is True
    at.selectbox(key="input_ca").set_value(0).run()
    assert not at.exception
    assert at.checkbox(key="whatif_mask_invasive").value is False
    expected_after_rt = engine.predict({**low_in, "trestbps": 140}, mode="auto")
    assert at.session_state["last_whatif_probability"] == pytest.approx(
        expected_after_rt.probability, abs=1e-12
    )

    at.checkbox(key="whatif_mask_invasive").set_value(True).run()
    at.selectbox(key="input_ca").set_value("unknown").run()
    at.selectbox(key="input_ca").set_value(0).run()
    assert at.checkbox(key="whatif_mask_invasive").value is True


def test_web_what_if_multi_override_isolation_fa_pp_and_mode_diff_note() -> None:
    """Multi-overrides, clearing one override, language invariance, RTL pp & session isolation."""
    engine = load_default_engine()
    hi_in = CLINICAL_PRESETS["high_risk_full"]["inputs"]

    at1 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at1.button(key="preset_high_risk_full").click().run()
    at1.slider(key="whatif_trestbps").set_value(120).run()
    at1.slider(key="whatif_chol").set_value(200).run()
    assert at1.session_state["whatif_overrides"] == {"trestbps": 120, "chol": 200}

    # Moving trestbps back to baseline 155 clears ONLY trestbps override
    at1.slider(key="whatif_trestbps").set_value(155).run()
    assert at1.session_state["whatif_overrides"] == {"chol": 200}

    # Switch to Persian + manual mask -> shows 'واحد درصد', negative delta & mode switch note
    at1.checkbox(key="whatif_mask_invasive").set_value(True).run()
    at1.radio(key="lang").set_value("fa").run()
    assert not at1.exception
    expected_sim = engine.predict({**hi_in, "chol": 200, "ca": None, "thal": None}, mode="non_invasive_11")
    assert at1.session_state["last_whatif_probability"] == pytest.approx(expected_sim.probability, abs=1e-12)
    assert at1.session_state["last_whatif_mode"] == "non_invasive_11"
    captions_fa = "\n".join(c.value for c in at1.caption)
    assert "متفاوت است" in captions_fa
    deltas = [m.delta for m in at1.metric if m.delta]
    assert any("واحد درصد" in d for d in deltas)

    # Second independent AppTest session must start completely fresh with zero leaks
    at2 = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at2.exception
    assert at2.session_state["profile_origin"] == "fresh"
    assert at2.session_state["whatif_overrides"] == {}
    assert at2.session_state["last_prediction_probability"] is None


def test_web_handles_minimal_ap_only_and_corrupt_model_json_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AP-only without pr_auc renders cleanly; minimal & corrupt model.json never leak stale results."""
    import copy

    base = json.loads((ROOT / "mobile_export" / "model.json").read_text(encoding="utf-8"))

    # 1. AP standard alone (pr_auc removed) must NOT crash eager dict lookup
    ap_only = copy.deepcopy(base)
    for m in ap_only["models"].values():
        for sec in ("cv_10x5_repeated", "cv_10x5_nested", "test_61"):
            m["metadata"][sec].pop("pr_auc", None)
    ap_path = tmp_path / "ap_only.json"
    ap_path.write_text(json.dumps(ap_only), encoding="utf-8")
    monkeypatch.setenv("HEART_RISK_MODEL_PATH", str(ap_path))

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    assert at.session_state["last_prediction_probability"] is not None

    # 2. Minimal spec without optional metadata renders Card cleanly without traceback
    minimal = copy.deepcopy(base)
    minimal.pop("metadata", None)
    minimal.pop("positive_class", None)
    minimal.pop("positive_class_label", None)
    for m in minimal["models"].values():
        m.pop("metadata", None)
    min_path = tmp_path / "minimal.json"
    min_path.write_text(json.dumps(minimal), encoding="utf-8")
    monkeypatch.setenv("HEART_RISK_MODEL_PATH", str(min_path))
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert any("حداقلی" in i.value for i in at.info)

    # 3. Corrupt model.json clears cached probability and shows clean localized error without traceback
    bad = copy.deepcopy(base)
    bad["schema_version"] = 2.0
    bad_path = tmp_path / "corrupt.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setenv("HEART_RISK_MODEL_PATH", str(bad_path))
    at.radio(key="lang").set_value("en").run()
    assert not at.exception
    assert at.session_state["last_prediction_probability"] is None
    assert at.session_state["last_whatif_probability"] is None
    assert any("Unable to load or verify" in e.value for e in at.error)


def test_language_toggle_rehydrates_bilingual_widgets_and_tolerates_display_labels() -> None:
    """Browser regression: switching EN<->FA before or after loading presets must never crash or leave stale strings."""
    import app as web_app

    assert web_app._canonical_val("ca", "Not tested / Unknown") is None
    assert web_app._canonical_val("ca", "آزمایش نشده / نامشخص") is None
    assert web_app._canonical_val("thal", "Reversible defect") == 7
    assert web_app._canonical_val("sex", "زن") == 0
    assert web_app._canonical_mode(web_app.TEXT["en"]["mode_full"]) == "full_13"
    assert web_app._canonical_mode(web_app.TEXT["fa"]["mode_ni"]) == "non_invasive_11"

    # Case A: Fresh start -> switch EN -> FA -> load low_risk preset (exact live-browser repro!)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert at.session_state["input_ca"] == "unknown"
    assert at.session_state["mode_choice"] == "full_13"
    at.button(key="preset_low_risk").click().run()
    assert not at.exception
    p_fa = at.session_state["last_prediction_probability"]
    assert p_fa is not None and at.metric[0].value == "0.6%"

    # Case B: Loaded preset -> EN <-> FA round-trip keeps probability & mode_choice exact
    at.radio(key="lang").set_value("en").run()
    assert not at.exception
    assert math.isclose(at.session_state["last_prediction_probability"], p_fa, abs_tol=1e-12)
    assert at.session_state["mode_choice"] == "full_13"
    at.radio(key="lang").set_value("fa").run()
    assert not at.exception
    assert math.isclose(at.session_state["last_prediction_probability"], p_fa, abs_tol=1e-12)
