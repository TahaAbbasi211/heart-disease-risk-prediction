"""Bilingual (EN / فارسی) clinical demo powered exclusively by heart_risk & model.json v2.

Zero ML runtime dependencies: does not import scikit-learn, joblib, shap, pandas,
matplotlib, or seaborn, and never loads model.pkl.
"""

from __future__ import annotations

import html
import inspect
import os
from typing import Any

import streamlit as st

from heart_risk import (
    ALL_13_COLS,
    CLINICAL_PRESETS,
    CORE_11_COLS,
    NUMERIC_BOUNDS,
    PredictionResult,
    ValidationError,
    load_default_engine,
    resolve_ap_metric,
)

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="🫀",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Bilingual strings (Persian medical terms match docs/translations_to_review.md)
# ---------------------------------------------------------------------------
TEXT: dict[str, dict[str, str]] = {
    "en": {
        "title": "Heart Disease Risk Prediction",
        "subtitle": "Single-source-of-truth dual-mode Logistic Regression (`model.json` v2) with additive log-odds explainability.",
        "disclaimer": "Educational and research prototype. NOT a medical diagnostic tool and NOT a substitute for clinical evaluation.",
        "tab_assess": "Risk Assessment & Live Explanation",
        "tab_card": "Model Card & Validation",
        "lang_label": "Language / زبان",
        "mode_label": "Inference Mode",
        "mode_full": "Full Clinical (13 features)",
        "mode_ni": "Non-Invasive Screening (11 features)",
        "presets_heading": "One-Click Clinical Presets (Illustrative Samples)",
        "btn_reset_profile": "Clear All & Start Fresh",
        "select_placeholder": "Select...",
        "fresh_start_title": "Fresh profile — no personal risk calculated yet",
        "fresh_start_body": (
            "Enter all **11 required clinical values** below (plus optional `ca` and `thal` if tested) "
            "or tap one of the **illustrative sample profiles** above. Invasive tests default to *Not tested / Unknown*."
        ),
        "missing_required_fmt": "Remaining required inputs ({count}/11): {fields}",
        "sample_banner_clean": (
            "**Illustrative sample active:** `{label}` — all inputs come from this demo profile, not personal patient data."
        ),
        "sample_banner_edited": (
            "**Sample modified (`{label}`):** You edited {edited}. All remaining fields still use values from this sample profile."
        ),
        "inputs_heading": "Patient Clinical Inputs",
        "non_invasive_omitted": "Non-Invasive Screening mode excludes fluoroscopy (`ca`) and thallium scan (`thal`) inputs.",
        "auto_route_fmt": (
            "**Clinical safety auto-routing active:** Because {missing_tests} is marked *Not tested / Unknown*, "
            "prediction automatically switched to **`non_invasive_11`**. Inside `full_13`, naive mode-imputation "
            "would assign `ca=0` (`{ca0:+.4f}`) and/or `thal=3` (`{thal3:+.4f}`) rather than evaluating the 11-feature model "
            "(these are `full_13` category weights, not a fixed inter-model offset or single-test effect)."
        ),
        "unknown_option": "Not tested / Unknown",
        "result_heading": "Live Prediction & Log-Odds Breakdown",
        "prob_label": "Estimated probability of heart disease",
        "active_mode_label": "Active model",
        "mode_badge_full": "Full Clinical (13 features)",
        "mode_badge_ni": "Non-Invasive Screening (11 features)",
        "band_low_fmt": "Lower risk band (< {low}%)",
        "band_moderate_fmt": "Moderate risk band ({low}% – {mod}%)",
        "band_high_fmt": "Higher risk band (≥ {mod}%)",
        "band_note_fmt": (
            "Display risk bands (<{low}% lower, {low}–{mod}% moderate, ≥{mod}% higher) are illustrative cut-offs "
            "from `model.json`, distinct from the 0.50 (50%) binary classification threshold and not validated clinical cut-offs."
        ),
        "result_interp_fmt": (
            "**Educational Estimate:** This number estimates the statistical presence of the UCI heart-disease label in "
            "similar referred cohorts — **not** a medical diagnosis and **not** a prediction of developing heart disease "
            "over coming years. Active model: **{mode_badge}** ({omitted_note})."
        ),
        "omitted_note_full": "all 13 inputs including `ca` and `thal` used (stress/ECG inputs included)",
        "omitted_note_ni": "`ca` and `thal` excluded from math (exercise stress-test & ECG predictors such as thalach/exang/oldpeak/slope/restecg are still used)",
        "validation_error_fmt": "Unable to calculate risk due to invalid clinical input: {error}",
        "model_load_error_fmt": "Unable to load or verify `model.json`: {error}",
        "card_optional_meta_missing": "Optional internal/external validation metadata is omitted from this minimal `model.json` artifact.",
        "eq_heading": "Exact Logistic Equation",
        "chart_heading": "Per-Feature Log-Odds Contributions (Δz)",
        "whatif_heading": "What-If Sensitivity Explorer",
        "whatif_subtitle": "Adjust key vitals/labs or invasive-test availability relative to your current baseline",
        "whatif_baseline": "Baseline",
        "whatif_simulated": "What-If Simulated",
        "whatif_delta": "Change (Delta)",
        "whatif_pp_unit": "percentage points",
        "whatif_models_fmt": "Baseline model: **{base}** · What-If model: **{sim}**",
        "whatif_mode_diff_note": "Note: simulated model differs from baseline model; part of the difference may result from switching between `full_13` and `non_invasive_11`.",
        "whatif_mask_invasive": "Mask `ca` & `thal` as Unknown (evaluate `non_invasive_11`)",
        "whatif_mask_disabled": "Locked on `non_invasive_11` (`ca`/`thal` unknown or mode excluded) — unmasking requires Full 13 with both tests observed.",
        "whatif_reset": "Reset What-If Sliders",
        "whatif_non_causal_note": (
            "Descriptive only: moving What-If controls changes the statistical logistic regression log-odds output on this cross-sectional Cleveland model (fitted on concurrent UCI labels), "
            "**not** a causal intervention effect."
        ),
        "chart_x_title": "Contribution to model log-odds (Δz)",
        "chart_caption": "▲ Positive Δz (crimson) pushes predicted log-odds upward; ▼ Negative Δz (teal) lowers predicted log-odds.",
        "col_feature": "Feature",
        "col_value": "Value",
        "col_dz": "Δz Contribution",
        "col_dir": "Effect",
        "dir_risk": "▲ Increases risk (+Δz)",
        "dir_prot": "▼ Lowers risk (-Δz)",
        "dir_neutral": "• Neutral (0)",
        "caveat_title": "Understanding counter-intuitive weights (age, fbs, asymptomatic cp=4)",
        "caveat_body_fmt": (
            "- **Why `age` is slightly negative (`{age_full:+.4f}`) in `full_13`:** Univariately in Cleveland, older age "
            "correlates positively with the disease label (`r = +0.223`, univariate standardized slope `+0.430`). Once fluoroscopy (`ca`, `r = +0.363` with age), "
            "max heart rate (`thalach`, `r = -0.394`), blood pressure, and ST depression are conditioned on simultaneously, "
            "the residual partial slope on age in `full_13` is `{age_full:+.4f}` (`{age_ni:+.4f}` in `non_invasive_11`).\n"
            "- **Why `fbs > 120` (`{fbs1:+.4f}`) is near zero:** Only `45/303` Cleveland patients had `fbs = 1`, with nearly identical "
            "disease prevalence (`48.9%` vs `45.3%`, Fisher `p = 0.746`); this tiny weight reflects sampling noise.\n"
            "- **Why asymptomatic chest pain (`cp = 4`) carries weight `{cp4:+.4f}`:** In a cardiac angiography referral cohort, "
            "asymptomatic patients reached catheterization because of silent ischemia or abnormal stress testing (`72.9%` disease prevalence)."
        ),
        "age": "Age",
        "sex": "Sex",
        "cp": "Chest pain type",
        "trestbps": "Resting blood pressure (mm Hg)",
        "chol": "Cholesterol (mg/dl)",
        "fbs": "Fasting blood sugar",
        "restecg": "Resting ECG",
        "thalach": "Max heart rate achieved",
        "exang": "Exercise-induced angina",
        "oldpeak": "ST depression (oldpeak)",
        "slope": "ST segment slope",
        "ca": "Major vessels colored by fluoroscopy (ca)",
        "thal": "Thallium test result (thal)",
        "card_arch_title": "Single-Source-of-Truth Architecture (`model.json` v2)",
        "card_arch_body": (
            "Both web and the offline Android client (`BIOVANTA · HEART V2.0.0`, `ir.biovanta.heartrisk`) evaluate identical linear formulas "
            "and risk thresholds from `mobile_export/model.json` (schema `heart-risk-linear-formula/2`). "
            "Legacy `model.pkl` (Random Forest) has been retired from production runtime and remains in `notebooks/` only as a comparison benchmark."
        ),
        "card_internal_heading": "Internal Cleveland Validation (Nested 10×5 CV Primary, Fixed-C 10×5 CV & Held-Out Test)",
        "card_out_features": "output features",
        "card_col_metric": "Metric",
        "card_col_nested_cv": "Nested 10×5 (N=303)",
        "card_col_rep_cv": "Fixed-C 10×5 (N=303)",
        "card_col_test61": "Held-Out Test (N=61)",
        "card_metric_auc": "ROC-AUC",
        "card_metric_prauc": "AP (PR-AUC)",
        "card_metric_brier": "Brier Score",
        "card_metric_ece": "10-Bin ECE",
        "card_metric_logloss": "Log-Loss",
        "card_th05_fmt": (
            "`@0.50` Sens `{sk}/{sn}` (`[{slo:.3f}, {shi:.3f}]`), "
            "Spec `{pk}/{pn}` (`[{plo:.3f}, {phi:.3f}]`), "
            "PPV `{ppvk}/{ppvn}`, NPV `{npvk}/{npvn}`"
        ),
        "card_fold_range_note": (
            "Final production weights are fit strictly on N=242; CV metrics resample N=303. "
            "Brackets `[2.5–97.5%]` report empirical 50-fold split dispersion, NOT an independent population confidence interval."
        ),
        "card_train_cv_fmt": "5-fold train CV ROC-AUC (N=242): `{mean:.4f} ± {std:.4f}`",
        "card_external_heading": "Zero-Retraining External Validation (`non_invasive_11` across UCI Hospitals)",
        "card_ext_col_cohort": "Cohort",
        "card_ext_col_n_prev": "N (Prev)",
        "card_ext_col_raw_auc": "Raw AUC / ECE",
        "card_ext_col_cln_auc": "Cleaned AUC / ECE",
        "card_ext_col_elig": "Eligible 11/11 (Cov · AUC)",
        "card_ext_col_pred_obs": "Mean Pred vs Obs",
        "cohort_hungarian": "UCI Hungarian",
        "cohort_switzerland": "UCI Switzerland",
        "cohort_va": "UCI VA Long Beach",
        "cohort_pooled_external": "Pooled External",
        "card_external_note": (
            "Switzerland (`100% chol=0 -> 0/123 form-eligible`, only `8` negatives, cleaned mean pred `63.2%` vs `93.5%` prevalence) "
            "and VA Long Beach (`24.5% chol=0`) show steep missingness and base-rate shifts that degrade uncalibrated probabilities. "
            "Eligible subset AUC differences reflect cohort selection and missingness mechanisms, NOT a causal imputation effect."
        ),
        "card_attr": "Source: UCI Machine Learning Repository — Heart Disease (Cleveland, Hungarian, Switzerland, VA Long Beach). Educational use only.",
    },
    "fa": {
        "title": "پیش‌بینی ریسک بیماری قلبی",
        "subtitle": "رگرسیون لجستیک دوحالته با منبع واحد (`model.json` v2) و توضیح‌پذیری دقیق سهم هر ویژگی.",
        "disclaimer": "این برنامه یک پروژه‌ی آموزشی و پژوهشی است و ابزار تشخیص پزشکی نیست؛ جایگزین مراجعه به پزشک نمی‌باشد.",
        "tab_assess": "ارزیابی ریسک و توضیح زنده",
        "tab_card": "کارت مدل و اعتبارسنجی",
        "lang_label": "Language / زبان",
        "mode_label": "حالت محاسبه",
        "mode_full": "بالینی کامل (13 ویژگی)",
        "mode_ni": "غربالگری غیرتهاجمی (11 ویژگی)",
        "presets_heading": "نمونه‌های بالینی آماده (پروفایل‌های نمایشی)",
        "btn_reset_profile": "پاک‌کردن همه و شروع پروفایل تازه",
        "select_placeholder": "انتخاب کنید...",
        "fresh_start_title": "پروفایل تازه — هنوز نتیجه‌ای محاسبه نشده است",
        "fresh_start_body": (
            "برای محاسبه، هر **۱۱ ورودی لازم** زیر را تکمیل کنید (و در صورت انجام، `ca` و `thal` را وارد کنید) "
            "یا یکی از **نمونه‌های نمایشی آماده** بالا را انتخاب کنید. آزمایش‌های تهاجمی به‌صورت پیش‌فرض روی «آزمایش نشده / نامشخص» هستند."
        ),
        "missing_required_fmt": "ورودی‌های لازم باقی‌مانده ({count}/11): {fields}",
        "sample_banner_clean": (
            "**پروفایل نمونه فعال است:** «{label}» — همهٔ مقادیر از این نمونهٔ نمایشی آمده‌اند و دادهٔ شخصی نیستند."
        ),
        "sample_banner_edited": (
            "**پروفایل نمونهٔ ویرایش‌شده («{label}»):** شما {edited} را تغییر دادید؛ سایر فیلدها همچنان مقادیر همین نمونهٔ نمایشی هستند."
        ),
        "inputs_heading": "اطلاعات بالینی بیمار",
        "non_invasive_omitted": "در حالت غربالگری غیرتهاجمی، آزمایش‌های فلوروسکوپی (`ca`) و اسکن تالیوم (`thal`) لحاظ نمی‌شوند.",
        "auto_route_fmt": (
            "**مسیریابی ایمن خودکار فعال شد:** به دلیل نامشخص بودن {missing_tests}، محاسبه به‌طور خودکار با مدل ۱۱ ویژگی "
            "**`non_invasive_11`** انجام شد. در مدل `full_13` جایگزینی ساده، مقدار `ca=0` (ضریب `{ca0:+.4f}`) و/یا `thal=3` (ضریب `{thal3:+.4f}`) "
            "را فرض می‌گرفت (این‌ها ضرایب دسته در `full_13` هستند، نه اختلاف ثابت دو مدل یا اثر فقدان تنها یک آزمایش)."
        ),
        "unknown_option": "آزمایش نشده / نامشخص",
        "result_heading": "نتیجه‌ی تخمینی و تفکیک سهم ویژگی‌ها",
        "prob_label": "احتمال تخمینی بیماری قلبی",
        "active_mode_label": "مدل فعال",
        "mode_badge_full": "بالینی کامل (13 ویژگی)",
        "mode_badge_ni": "غربالگری غیرتهاجمی (11 ویژگی)",
        "band_low_fmt": "ریسک کمتر (< {low}%)",
        "band_moderate_fmt": "ریسک متوسط ({low}% – {mod}%)",
        "band_high_fmt": "ریسک بالاتر (≥ {mod}%)",
        "band_note_fmt": (
            "بازه‌های نمایشی (<{low}% کمتر، {low}–{mod}% متوسط، ≥{mod}% بالاتر) از `model.json` خوانده می‌شوند، "
            "از آستانهٔ دسته‌بندی باینری 0.50 (50%) جدا هستند و آستانهٔ بالینی تأییدشده محسوب نمی‌شوند."
        ),
        "result_interp_fmt": (
            "**تفسیر آموزشی:** این عدد برآورد مدل از وجود بیماری در داده‌های مشابه UCI است و برای تشخیص پزشکی یا "
            "پیش‌بینی ابتلا در سال‌های آینده طراحی نشده است. مدل فعال: **{mode_badge}** ({omitted_note})."
        ),
        "omitted_note_full": "هر ۱۳ ویژگی شامل `ca` و `thal` لحاظ شده‌اند (ورودی‌های تست ورزش و نوار قلب نیز در مدل هستند)",
        "omitted_note_ni": "آزمایش‌های `ca` و `thal` کنار گذاشته شده‌اند (متغیرهای تست ورزش و نوار قلب مانند thalach/exang/oldpeak/slope/restecg همچنان در مدل هستند)",
        "validation_error_fmt": "به دلیل نامعتبر بودن یکی از ورودی‌ها محاسبه متوقف شد: {error}",
        "model_load_error_fmt": "بارگذاری یا اعتبارسنجی فایل `model.json` ناموفق بود: {error}",
        "card_optional_meta_missing": "متادیتای اختیاری اعتبارسنجی در این فایل حداقلی `model.json` وجود ندارد.",
        "eq_heading": "معادله‌ی دقیق لگاریتم شانس (Log-Odds)",
        "chart_heading": "سهم هر ویژگی در لگاریتم شانس (Δz)",
        "whatif_heading": "کاوشگر حساسیت «چه می‌شود اگر» (What-If)",
        "whatif_subtitle": "تغییر شاخص‌های کلیدی یا دسترس‌پذیری آزمایش‌های تهاجمی نسبت به پروفایل پایهٔ فعلی",
        "whatif_baseline": "پایهٔ فعلی",
        "whatif_simulated": "شبیه‌سازی What-If",
        "whatif_delta": "میزان تغییر",
        "whatif_pp_unit": "واحد درصد",
        "whatif_models_fmt": "مدل مبنا: **{base}** · مدل شبیه‌سازی: **{sim}**",
        "whatif_mode_diff_note": "توجه: مدل شبیه‌سازی با مدل مبنا متفاوت است؛ بخشی از اختلاف می‌تواند ناشی از تغییر خود مدل (`full_13` به `non_invasive_11`) باشد.",
        "whatif_mask_invasive": "نامشخص کردن `ca` و `thal` (ارزیابی با `non_invasive_11`)",
        "whatif_mask_disabled": "قفل‌شده روی `non_invasive_11` (`ca`/`thal` نامشخص است یا در حالت غیرتهاجمی حذف شده)؛ بازگشت به مدل کامل نیازمند حالت ۱۳ ویژگی و مقدار معتبر هر دو آزمایش است.",
        "whatif_reset": "بازنشانی اسلایدرهای What-If",
        "whatif_non_causal_note": (
            "توضیح توصیفی و غیرعلّی: تغییر این کنترل‌ها خروجی لگاریتم شانس (log-odds) رگرسیون لجستیک روی برچسب هم‌زمان کلیولند را تغییر می‌دهد و بیانگر اثر درمانی یا علّی نیست."
        ),
        "chart_x_title": "سهم در لگاریتم شانس / خروجی مدل (Δz)",
        "chart_caption": "▲ مقادیر مثبت Δz (قرمز) احتمال تخمینی را افزایش و ▼ مقادیر منفی Δz (سبز آبی) احتمال را کاهش می‌دهند.",
        "col_feature": "ویژگی",
        "col_value": "مقدار",
        "col_dz": "سهم Δz",
        "col_dir": "جهت اثر",
        "dir_risk": "▲ افزایش‌دهنده (+Δz)",
        "dir_prot": "▼ کاهش‌دهنده (-Δz)",
        "dir_neutral": "• خنثی (0)",
        "caveat_title": "توضیح ضرایب هم‌خطی و سوگیری ارجاع در داده‌ی کلیولند (age، fbs، cp=4)",
        "caveat_body_fmt": (
            "- **چرا ضریب `age` در `full_13` کمی منفی (`{age_full:+.4f}`) است؟** به‌صورت تک‌متغیره در کلیولند، سن بیشتر با برچسب بیماری "
            "همبستگی مثبت دارد (`r = +0.223`). اما سن با `ca` (`r = +0.363`) و کاهش `thalach` (`r = -0.394`) همبستگی دارد و پس از کنترل هم‌زمان "
            "این شاخص‌ها، ضریب باقیمانده در `full_13` برابر `{age_full:+.4f}` (و در `non_invasive_11` برابر `{age_ni:+.4f}`) است.\n"
            "- **چرا `fbs > 120` (`{fbs1:+.4f}`) نزدیک صفر است؟** تنها `45/303` بیمار قند ناشتای بالا داشته‌اند و شیوع بیماری در دو گروه "
            "تقریباً برابر است (`48.9%` در برابر `45.3%`, `p = 0.746`).\n"
            "- **چرا درد بدون علامت (`cp = 4`) وزن `{cp4:+.4f}` دارد؟** بیماران ارجاع‌شده به آنژیوگرافی بدون درد تیپیک معمولاً "
            "به علت ایسکمی خاموش یا تست ورزش غیرطبیعی ارجاع شده‌اند (سوگیری انتخاب مرکز ارجاع)."
        ),
        "age": "سن",
        "sex": "جنسیت",
        "cp": "نوع درد قفسه سینه",
        "trestbps": "فشار خون در حالت استراحت (mm Hg)",
        "chol": "کلسترول (mg/dl)",
        "fbs": "قند خون ناشتا",
        "restecg": "نوار قلب در حالت استراحت",
        "thalach": "حداکثر ضربان قلب",
        "exang": "آنژین ناشی از ورزش",
        "oldpeak": "افت قطعه ST (oldpeak)",
        "slope": "شیب قطعه ST",
        "ca": "تعداد رگ‌های اصلی رنگ‌شده در فلوروسکوپی (ca)",
        "thal": "نتیجه‌ی اسکن تالیوم (thal)",
        "card_arch_title": "معماری منبع واحد (`model.json` v2)",
        "card_arch_body": (
            "هر دو نسخهٔ وب و اپلیکیشن آفلاین اندروید (`BIOVANTA · HEART V2.0.0`، `ir.biovanta.heartrisk`) دقیقاً فرمول خطی و آستانه‌های "
            "یکسان `mobile_export/model.json` (اسکیمای `heart-risk-linear-formula/2`) را اجرا می‌کنند و `model.pkl` قدیمی کنار گذاشته شده است."
        ),
        "card_internal_heading": "اعتبارسنجی داخلی کلیولند (Nested 10×5 معیار اصلی، CV 10×5 ثابت و آزمون مستقل)",
        "card_out_features": "ویژگی رمزگذاری‌شده",
        "card_col_metric": "معیار",
        "card_col_nested_cv": "Nested 10×5 (N=303)",
        "card_col_rep_cv": "CV 10×5 ثابت (N=303)",
        "card_col_test61": "آزمون مستقل (N=61)",
        "card_metric_auc": "ROC-AUC",
        "card_metric_prauc": "AP (PR-AUC)",
        "card_metric_brier": "امتیاز Brier",
        "card_metric_ece": "خطای کالیبراسیون ECE",
        "card_metric_logloss": "Log-Loss",
        "card_th05_fmt": (
            "`@0.50` حساسیت `{sk}/{sn}` (`[{slo:.3f}, {shi:.3f}]`)، "
            "ویژگی `{pk}/{pn}` (`[{plo:.3f}, {phi:.3f}]`)، "
            "PPV `{ppvk}/{ppvn}`، NPV `{npvk}/{npvn}`"
        ),
        "card_fold_range_note": (
            "وزن‌های نهایی روی N=242 برازش شده‌اند و بازنمونه‌گیری روی N=303 انجام شده است؛ "
            "بازه‌های [2.5–97.5%] پراکندگی ۵۰ فولد هستند و فاصلهٔ اطمینان مستقل محسوب نمی‌شوند."
        ),
        "card_train_cv_fmt": "اعتبارسنجی ۵تایی روی داده‌ی آموزش (N=242): `{mean:.4f} ± {std:.4f}`",
        "card_external_heading": "اعتبارسنجی خارجی بدون بازآموزی (`non_invasive_11` در بیمارستان‌های UCI)",
        "card_ext_col_cohort": "گروه بیمارستانی",
        "card_ext_col_n_prev": "تعداد (شیوع)",
        "card_ext_col_raw_auc": "AUC/ECE خام",
        "card_ext_col_cln_auc": "AUC/ECE تمیز",
        "card_ext_col_elig": "واجدشرایط 11/11 (پوشش · AUC)",
        "card_ext_col_pred_obs": "میانگین پیش‌بینی در برابر مشاهده",
        "cohort_hungarian": "بیمارستان مجارستان (UCI Hungarian)",
        "cohort_switzerland": "بیمارستان سوئیس (UCI Switzerland)",
        "cohort_va": "بیمارستان لانگ‌بیچ (UCI VA)",
        "cohort_pooled_external": "تجمیع خارجی (Pooled)",
        "card_external_note": (
            "در سوئیس (`100% chol=0 ← 0/123 واجدشرایط`، تنها `8` بیمار منفی، پیش‌بینی میانگین `63.2%` در برابر شیوع `93.5%`) و لانگ‌بیچ (`24.5% chol=0`) "
            "تغییر شدید شیوع و فقدان داده باعث افت کالیبراسیون می‌شود؛ تفاوت AUC زیرگروه واجدشرایط ناشی از سوگیری انتخاب است نه اثر علّی جایگزینی."
        ),
        "card_attr": "منبع داده: UCI Machine Learning Repository — Heart Disease. فقط برای کاربرد آموزشی و پژوهشی.",
    },
}

UNKNOWN_SENTINEL = "unknown"

OPTION_LABELS: dict[str, dict[str, dict[int | str, str]]] = {
    "en": {
        "sex": {0: "Female", 1: "Male"},
        "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
        "fbs": {0: "No (≤ 120 mg/dl)", 1: "Yes (> 120 mg/dl)"},
        "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"},
        "exang": {0: "No", 1: "Yes"},
        "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
        "ca": {UNKNOWN_SENTINEL: "Not tested / Unknown", 0: "0", 1: "1", 2: "2", 3: "3"},
        "thal": {UNKNOWN_SENTINEL: "Not tested / Unknown", 3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    },
    "fa": {
        "sex": {0: "زن", 1: "مرد"},
        "cp": {1: "آنژین تیپیک", 2: "آنژین آتیپیک", 3: "درد غیرآنژینی", 4: "بدون علامت"},
        "fbs": {0: "خیر (≤ 120 mg/dl)", 1: "بله (> 120 mg/dl)"},
        "restecg": {0: "طبیعی", 1: "ناهنجاری ST-T", 2: "هیپرتروفی بطن چپ"},
        "exang": {0: "خیر", 1: "بله"},
        "slope": {1: "صعودی", 2: "تخت", 3: "نزولی"},
        "ca": {UNKNOWN_SENTINEL: "آزمایش نشده / نامشخص", 0: "0", 1: "1", 2: "2", 3: "3"},
        "thal": {UNKNOWN_SENTINEL: "آزمایش نشده / نامشخص", 3: "طبیعی", 6: "نقص ثابت", 7: "نقص برگشت‌پذیر"},
    },
}


def _fresh_profile() -> dict[str, Any]:
    return {col: None for col in ALL_13_COLS}


_LABEL_TO_CODE: dict[str, dict[str, int | None]] = {}
for _lang_code in ("en", "fa"):
    for _col_name, _code_map in OPTION_LABELS[_lang_code].items():
        _rev = _LABEL_TO_CODE.setdefault(_col_name, {})
        for _opt_code, _opt_label in _code_map.items():
            _rev[str(_opt_label)] = None if _opt_code == UNKNOWN_SENTINEL else int(_opt_code)

_MODE_LABEL_TO_CODE: dict[str, str] = {
    "full_13": "full_13",
    "non_invasive_11": "non_invasive_11",
    TEXT["en"]["mode_full"]: "full_13",
    TEXT["fa"]["mode_full"]: "full_13",
    TEXT["en"]["mode_ni"]: "non_invasive_11",
    TEXT["fa"]["mode_ni"]: "non_invasive_11",
}


def _canonical_mode(val: Any) -> str:
    if isinstance(val, str):
        mapped = _MODE_LABEL_TO_CODE.get(val)
        if mapped in ("full_13", "non_invasive_11"):
            return mapped
    return "non_invasive_11" if val == "non_invasive_11" else "full_13"


def _canonical_val(col: str, val: Any) -> Any:
    if val is None or val == UNKNOWN_SENTINEL:
        return None
    if isinstance(val, str) and val in _LABEL_TO_CODE.get(col, {}):
        return _LABEL_TO_CODE[col][val]
    if col == "oldpeak":
        return float(val)
    return int(val)


def _to_widget_val(col: str, val: Any) -> Any:
    if val is None:
        return UNKNOWN_SENTINEL if col in ("ca", "thal") else None
    if col == "oldpeak":
        return float(val)
    return int(val)


def _sync_widget_to_profile(col: str) -> None:
    """Persist widget edits into canonical non-widget profile_state."""
    profile = st.session_state.setdefault("profile_state", _fresh_profile())
    key = f"input_{col}"
    if key in st.session_state:
        canon = _canonical_val(col, st.session_state[key])
        profile[col] = canon
        if isinstance(st.session_state[key], str) and st.session_state[key] != UNKNOWN_SENTINEL:
            st.session_state[key] = _to_widget_val(col, canon)


def _on_mode_change() -> None:
    canon = _canonical_mode(st.session_state.get("mode_choice"))
    st.session_state["canonical_mode_choice"] = canon
    st.session_state["mode_choice"] = canon


def _on_lang_change() -> None:
    """Re-assign localized selectbox & radio widget keys so Streamlit re-serializes labels."""
    canon_mode = _canonical_mode(
        st.session_state.get("canonical_mode_choice", st.session_state.get("mode_choice", "full_13"))
    )
    st.session_state["canonical_mode_choice"] = canon_mode
    st.session_state["mode_choice"] = canon_mode
    profile = st.session_state.get("profile_state") or _fresh_profile()
    for col in ("sex", "cp", "fbs", "restecg", "exang", "slope"):
        st.session_state[f"input_{col}"] = _to_widget_val(col, profile.get(col))
    for col in ("ca", "thal"):
        if canon_mode == "full_13":
            st.session_state[f"input_{col}"] = _to_widget_val(col, profile.get(col))
        else:
            st.session_state.pop(f"input_{col}", None)


def _hydrate_widget(col: str) -> None:
    """Populate a widget's session key from profile_state when (re)mounted."""
    key = f"input_{col}"
    if key not in st.session_state:
        profile = st.session_state["profile_state"]
        st.session_state[key] = _to_widget_val(col, profile[col])


def _compute_edited_fields(
    profile: dict[str, Any], snapshot: dict[str, Any]
) -> list[str]:
    edited: list[str] = []
    for col in ALL_13_COLS:
        cur = profile.get(col)
        orig = _canonical_val(col, snapshot.get(col))
        if cur is None and orig is None:
            continue
        if (cur is None) != (orig is None):
            edited.append(col)
            continue
        if col == "oldpeak":
            if abs(float(cur) - float(orig)) > 1e-9:
                edited.append(col)
        elif int(cur) != int(orig):
            edited.append(col)
    return edited


def init_state() -> None:
    """Initialize Streamlit session state in fresh-start mode (zero prefilled personal risk)."""
    if "app_initialized" not in st.session_state:
        st.session_state["app_initialized"] = True
        st.session_state["lang"] = "en"
        st.session_state["mode_choice"] = "full_13"
        st.session_state["canonical_mode_choice"] = "full_13"
        st.session_state["profile_state"] = _fresh_profile()
        st.session_state["profile_origin"] = "fresh"
        st.session_state["active_preset_id"] = None
        st.session_state["sample_snapshot"] = None
        st.session_state["edited_sample_fields"] = []
        st.session_state["last_prediction_probability"] = None
        st.session_state["last_prediction_mode"] = None
        st.session_state["last_prediction_z"] = None
        st.session_state["last_whatif_probability"] = None
        st.session_state["last_whatif_inputs"] = None
        st.session_state["last_whatif_mode"] = None
        st.session_state["whatif_overrides"] = {}
        st.session_state["whatif_manual_mask_invasive"] = False
        st.session_state["whatif_baseline_values"] = {}
        st.session_state["whatif_can_toggle_invasive"] = False
    elif "profile_state" not in st.session_state:
        st.session_state["profile_state"] = _fresh_profile()
    for col in ALL_13_COLS:
        st.session_state["profile_state"].setdefault(col, None)
    st.session_state.setdefault("canonical_mode_choice", "full_13")
    st.session_state.setdefault("profile_origin", "fresh")
    st.session_state.setdefault("active_preset_id", None)
    st.session_state.setdefault("sample_snapshot", None)
    st.session_state.setdefault("edited_sample_fields", [])
    st.session_state.setdefault("last_whatif_probability", None)
    st.session_state.setdefault("last_whatif_inputs", None)
    st.session_state.setdefault("last_whatif_mode", None)
    st.session_state.setdefault("whatif_overrides", {})
    st.session_state.setdefault("whatif_manual_mask_invasive", False)
    st.session_state.setdefault("whatif_baseline_values", {})
    st.session_state.setdefault("whatif_can_toggle_invasive", False)


def apply_preset(preset_id: str) -> None:
    """Callback loading an illustrative clinical preset with explicit provenance."""
    preset = CLINICAL_PRESETS[preset_id]
    expected_mode = preset["expected_mode"]
    snapshot = {col: _canonical_val(col, val) for col, val in preset["inputs"].items()}
    st.session_state["profile_state"] = dict(snapshot)
    st.session_state["canonical_mode_choice"] = expected_mode
    st.session_state["mode_choice"] = expected_mode
    st.session_state["profile_origin"] = "sample"
    st.session_state["active_preset_id"] = preset_id
    st.session_state["sample_snapshot"] = snapshot
    st.session_state["edited_sample_fields"] = []
    _clear_whatif_state()
    for col in ALL_13_COLS:
        key = f"input_{col}"
        if expected_mode != "full_13" and col in ("ca", "thal"):
            st.session_state.pop(key, None)
        else:
            st.session_state[key] = _to_widget_val(col, snapshot[col])


def _clear_whatif_state() -> None:
    st.session_state["last_whatif_probability"] = None
    st.session_state["last_whatif_inputs"] = None
    st.session_state["last_whatif_mode"] = None
    st.session_state["whatif_overrides"] = {}
    st.session_state["whatif_manual_mask_invasive"] = False
    for key in (
        "whatif_trestbps",
        "whatif_chol",
        "whatif_thalach",
        "whatif_oldpeak",
        "whatif_mask_invasive",
    ):
        st.session_state.pop(key, None)


def _on_whatif_slider_change(col: str) -> None:
    """Record only deliberately changed What-If slider overrides; drop if back at baseline."""
    overrides = st.session_state.setdefault("whatif_overrides", {})
    val = st.session_state.get(f"whatif_{col}")
    base_vals = st.session_state.get("whatif_baseline_values") or {}
    base_val = base_vals.get(col)
    if val is None:
        overrides.pop(col, None)
        return
    if col == "oldpeak":
        norm: int | float = round(float(val), 1)
        is_same = base_val is not None and abs(norm - float(base_val)) < 1e-9
    else:
        norm = int(round(float(val)))
        is_same = base_val is not None and norm == int(round(float(base_val)))
    if is_same:
        overrides.pop(col, None)
    else:
        overrides[col] = norm


def _on_whatif_mask_change() -> None:
    if st.session_state.get("whatif_can_toggle_invasive", False):
        st.session_state["whatif_manual_mask_invasive"] = bool(
            st.session_state.get("whatif_mask_invasive", False)
        )


def _reset_whatif_sliders() -> None:
    """Callback scheduling What-If slider resync to the current baseline."""
    _clear_whatif_state()


def reset_profile() -> None:
    """Callback clearing all clinical inputs, sample provenance, and cached results."""
    st.session_state["profile_state"] = _fresh_profile()
    st.session_state["canonical_mode_choice"] = "full_13"
    st.session_state["mode_choice"] = "full_13"
    st.session_state["profile_origin"] = "fresh"
    st.session_state["active_preset_id"] = None
    st.session_state["sample_snapshot"] = None
    st.session_state["edited_sample_fields"] = []
    st.session_state["last_prediction_probability"] = None
    st.session_state["last_prediction_mode"] = None
    st.session_state["last_prediction_z"] = None
    _clear_whatif_state()
    for col in ALL_13_COLS:
        st.session_state[f"input_{col}"] = _to_widget_val(col, None)


def inject_rtl_css(lang: str) -> None:
    """Apply clean RTL layout when Persian is active while keeping charts/equations LTR."""
    if lang != "fa":
        return
    st.markdown(
        """
        <style>
        .stMarkdown, [data-testid="stAlert"], [data-testid="stExpander"],
        [data-testid="stMetric"], .stSelectbox label, .stNumberInput label,
        .stRadio label, h1, h2, h3, h4 {
            direction: rtl;
            text-align: right;
        }
        [data-testid="stVegaLiteChart"], .ltr-iso {
            direction: ltr;
            unicode-bidi: isolate;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_used_value(col: str, val: float, imputed: bool, lang: str) -> str:
    """Format feature value for human-readable charts and tables."""
    if imputed:
        return f"{val:g} ({TEXT[lang]['unknown_option']})"
    if col in OPTION_LABELS[lang]:
        int_val = int(round(val))
        label = OPTION_LABELS[lang][col].get(int_val, str(val))
        return f"{label} ({int_val})"
    if col == "oldpeak":
        return f"{val:.1f}"
    return f"{int(round(val))}"


def _stretch_kwargs(fn: Any) -> dict[str, Any]:
    """Pass width='stretch' on Streamlit >=1.50 and use_container_width=True on older releases."""
    if "width" in inspect.signature(fn).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


def render_contributions_chart(result: PredictionResult, lang: str) -> None:
    """Render horizontal diverging bar chart of per-feature delta_z via Vega-Lite."""
    t = TEXT[lang]
    rows: list[dict[str, Any]] = []
    for c in result.contributions:
        label = t.get(c.feature, c.feature)
        if c.delta_z > 1e-12:
            direction = t["dir_risk"]
        elif c.delta_z < -1e-12:
            direction = t["dir_prot"]
        else:
            direction = t["dir_neutral"]
        rows.append(
            {
                "feature": label,
                "code": c.feature,
                "delta_z": round(c.delta_z, 4),
                "abs_delta_z": abs(c.delta_z),
                "value": format_used_value(c.feature, c.used_value, c.imputed, lang),
                "direction": direction,
            }
        )
    rows.sort(key=lambda r: r["abs_delta_z"], reverse=True)

    spec = {
        "data": {"values": rows},
        "width": "container",
        "height": max(280, 26 * len(rows)),
        "layer": [
            {
                "mark": {"type": "bar", "cornerRadiusEnd": 3},
                "encoding": {
                    "y": {
                        "field": "feature",
                        "type": "nominal",
                        "sort": {"field": "abs_delta_z", "order": "descending"},
                        "title": None,
                        "axis": {"labelLimit": 240},
                    },
                    "x": {
                        "field": "delta_z",
                        "type": "quantitative",
                        "title": t["chart_x_title"],
                    },
                    "color": {
                        "field": "direction",
                        "type": "nominal",
                        "scale": {
                            "domain": [t["dir_risk"], t["dir_prot"], t["dir_neutral"]],
                            "range": ["#d62728", "#1b9e77", "#7f7f7f"],
                        },
                        "legend": {"orient": "bottom", "title": None},
                    },
                    "tooltip": [
                        {"field": "feature", "type": "nominal", "title": t["col_feature"]},
                        {"field": "value", "type": "nominal", "title": t["col_value"]},
                        {"field": "delta_z", "type": "quantitative", "format": "+.4f", "title": t["col_dz"]},
                        {"field": "direction", "type": "nominal", "title": t["col_dir"]},
                    ],
                },
            },
            {
                "mark": {"type": "rule", "color": "#555555", "strokeWidth": 1.2},
                "encoding": {"x": {"datum": 0}},
            },
        ],
    }
    st.vega_lite_chart(spec, **_stretch_kwargs(st.vega_lite_chart))


def render_model_card(engine_spec: dict[str, Any], lang: str) -> None:
    """Render Model Card & External Validation tab directly from model.json metadata."""
    t = TEXT[lang]
    st.subheader(t["card_arch_title"])
    st.info(t["card_arch_body"])

    def _f4(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.4f}"

    def _f3(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.3f}"

    def _fpct1(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.1%}"

    def _fmt_cv_cell(obj: dict[str, Any] | None) -> str:
        if not isinstance(obj, dict):
            return "N/A"
        return f"`{_f3(obj.get('mean'))} ± {_f3(obj.get('std'))}`"

    def _fmt_cv_rng_cell(obj: dict[str, Any] | None) -> str:
        if not isinstance(obj, dict):
            return "N/A"
        rng = obj.get("fold_range_95")
        if isinstance(rng, list) and len(rng) == 2 and rng[0] is not None and rng[1] is not None:
            return f"`{_f3(obj.get('mean'))} ± {_f3(obj.get('std'))}` (`[{float(rng[0]):.3f}, {float(rng[1]):.3f}]`)"
        return _fmt_cv_cell(obj)

    def _f4_boot(v: float | None, boot_block: dict[str, Any] | None, metric_key: str) -> str:
        if v is None:
            return "N/A"
        if isinstance(boot_block, dict):
            m_boot = boot_block.get(metric_key)
            ci = m_boot.get("ci_95") if isinstance(m_boot, dict) else boot_block.get(f"{metric_key}_ci_95")
            if isinstance(ci, list) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
                return f"{v:.4f}` `[{float(ci[0]):.3f}, {float(ci[1]):.3f}]"
        return f"{v:.4f}"

    st.subheader(t["card_internal_heading"])
    has_any_internal_meta = any(
        isinstance(engine_spec["models"][mk].get("metadata"), dict)
        and "cv_10x5_repeated" in engine_spec["models"][mk]["metadata"]
        and "test_61" in engine_spec["models"][mk]["metadata"]
        for mk in ("full_13", "non_invasive_11")
    )
    if not has_any_internal_meta:
        st.info(t["card_optional_meta_missing"])
    else:
        st.caption(t["card_fold_range_note"])
        cols = st.columns(2)
        for col_widget, (mode_key, title) in zip(
            cols,
            [("full_13", t["mode_badge_full"]), ("non_invasive_11", t["mode_badge_ni"])],
        ):
            m = engine_spec["models"][mode_key]
            meta = m.get("metadata") or {}
            rep = meta.get("cv_10x5_repeated")
            t61 = meta.get("test_61")
            if not isinstance(rep, dict) or not isinstance(t61, dict):
                with col_widget:
                    st.markdown(f"**{title}** (`{len(m['coef'])}` {t['card_out_features']})")
                    st.info(t["card_optional_meta_missing"])
                continue
            nested = meta.get("cv_10x5_nested")
            t61_boot = t61.get("bootstrap_ci")
            with col_widget:
                st.markdown(f"**{title}** — `C = {meta['C']}` (`{len(m['coef'])}` {t['card_out_features']})")
                ap_rep = resolve_ap_metric(rep, f"{mode_key}.cv_10x5_repeated", required=True)
                ap_nested = (
                    resolve_ap_metric(nested, f"{mode_key}.cv_10x5_nested", required=True)
                    if isinstance(nested, dict)
                    else None
                )
                ap_test = resolve_ap_metric(t61, f"{mode_key}.test_61", required=True)
                nested_col = f" {t['card_col_nested_cv']} |" if nested else ""
                sep_col = "---|" if nested else ""

                def _nested_cell(metric: str, *, _nested: dict[str, Any] | None = nested, _ap_nested: Any = ap_nested) -> str:
                    if not _nested:
                        return ""
                    src = _ap_nested if metric == "ap" else _nested.get(metric)
                    return f" {_fmt_cv_rng_cell(src)} |"

                st.markdown(
                    f"""
| {t['card_col_metric']} |{nested_col} {t['card_col_rep_cv']} | {t['card_col_test61']} |
|---|---|---|{sep_col}
| {t['card_metric_auc']} |{_nested_cell('roc_auc')} {_fmt_cv_rng_cell(rep.get('roc_auc'))} | `{_f4_boot(t61.get('roc_auc'), t61_boot, 'roc_auc')}` |
| {t['card_metric_prauc']} |{_nested_cell('ap')} {_fmt_cv_cell(ap_rep)} | `{_f4_boot(ap_test, t61_boot, 'average_precision')}` |
| {t['card_metric_brier']} |{_nested_cell('brier')} {_fmt_cv_cell(rep.get('brier'))} | `{_f4_boot(t61.get('brier'), t61_boot, 'brier')}` |
| {t['card_metric_ece']} |{_nested_cell('ece_10bin')} {_fmt_cv_cell(rep.get('ece_10bin'))} | `{_f4(t61.get('ece_10bin'))}` |
| {t['card_metric_logloss']} |{_nested_cell('log_loss')} {_fmt_cv_cell(rep.get('log_loss'))} | `{_f4(t61.get('log_loss'))}` |
"""
                )
                th05 = t61.get("threshold_0_5")
                if isinstance(th05, dict):
                    sens = th05["sensitivity"]
                    spec = th05["specificity"]
                    ppv = th05["ppv"]
                    npv = th05["npv"]
                    if sens.get("ci_95") and spec.get("ci_95"):
                        st.caption(
                            t["card_th05_fmt"].format(
                                sk=sens["numerator"],
                                sn=sens["denominator"],
                                slo=sens["ci_95"][0],
                                shi=sens["ci_95"][1],
                                pk=spec["numerator"],
                                pn=spec["denominator"],
                                plo=spec["ci_95"][0],
                                phi=spec["ci_95"][1],
                                ppvk=ppv["numerator"],
                                ppvn=ppv["denominator"],
                                npvk=npv["numerator"],
                                npvn=npv["denominator"],
                            )
                        )
                if "cv_5fold_train_auc" in meta and "cv_5fold_train_std" in meta:
                    st.caption(
                        t["card_train_cv_fmt"].format(
                            mean=meta["cv_5fold_train_auc"],
                            std=meta["cv_5fold_train_std"],
                        )
                    )

    ext = engine_spec.get("metadata", {}).get("external_validation")
    if ext:
        st.subheader(t["card_external_heading"])
        lines = [
            (
                f"| {t['card_ext_col_cohort']} | {t['card_ext_col_n_prev']} | "
                f"{t['card_ext_col_raw_auc']} | {t['card_ext_col_cln_auc']} | "
                f"{t['card_ext_col_elig']} | {t['card_ext_col_pred_obs']} |"
            ),
            "|---|---|---|---|---|---|",
        ]
        for key in ["hungarian", "switzerland", "va", "pooled_external"]:
            c = ext["cohorts"][key]
            raw = c["raw"]
            cln = c["impossible_zeros_as_nan"]
            elig = c.get("form_eligible_11")
            n_elig = c.get("n_eligible_11")
            cohort_name = t.get(f"cohort_{key}", c["label"])
            cln_auc = _f4_boot(cln.get("roc_auc"), cln.get("bootstrap_ci"), "roc_auc")
            if elig is not None and n_elig is not None:
                if elig.get("roc_auc") is None:
                    elig_str = f"`{n_elig}/{c['n']}` · `N/A`"
                else:
                    elig_auc = _f4_boot(elig.get("roc_auc"), elig.get("bootstrap_ci"), "roc_auc")
                    elig_str = f"`{n_elig}/{c['n']}` · `{elig_auc}`"
            else:
                elig_str = "N/A"
            lines.append(
                f"| {cohort_name} | {c['n']} (`{_fpct1(c.get('prevalence'))}`) | "
                f"`{_f4(raw.get('roc_auc'))}` / `{_f4(raw.get('ece_10bin'))}` | "
                f"`{cln_auc}` / `{_f4(cln.get('ece_10bin'))}` | "
                f"{elig_str} | `{_f3(cln.get('mean_pred_prob'))}` / `{_f3(c.get('prevalence'))}` |"
            )
        st.markdown("\n".join(lines))
        st.caption(t["card_external_note"])

    st.caption(t["card_attr"])


def _fmt_pct(prob_threshold: float) -> str:
    return f"{prob_threshold * 100:g}"


def _active_engine():
    override = os.environ.get("HEART_RISK_MODEL_PATH")
    if override:
        from heart_risk import HeartRiskEngine

        return HeartRiskEngine.from_json_file(override)
    return load_default_engine()


def main() -> None:
    init_state()

    top_left, top_right = st.columns([3, 1])
    with top_right:
        lang = st.radio(
            TEXT[st.session_state["lang"]]["lang_label"],
            options=["en", "fa"],
            format_func=lambda code: "English" if code == "en" else "فارسی",
            horizontal=True,
            key="lang",
            on_change=_on_lang_change,
        )

    inject_rtl_css(lang)
    t = TEXT[lang]
    opt_labels = OPTION_LABELS[lang]

    with top_left:
        st.title(f"🫀 {t['title']}")
        st.caption(t["subtitle"])

    st.warning(t["disclaimer"])

    try:
        engine = _active_engine()
    except (ValidationError, OSError, ValueError) as exc:
        st.session_state["last_prediction_probability"] = None
        st.session_state["last_prediction_mode"] = None
        st.session_state["last_prediction_z"] = None
        _clear_whatif_state()
        st.error(
            t["model_load_error_fmt"].format(error=exc),
            icon=":material/error:",
        )
        return

    tab_assess, tab_card = st.tabs([t["tab_assess"], t["tab_card"]])

    with tab_assess:
        st.subheader(t["presets_heading"])
        preset_cols = st.columns(4)
        for col_widget, (preset_id, preset) in zip(preset_cols, CLINICAL_PRESETS.items()):
            label = preset["label_en"] if lang == "en" else preset["label_fa"]
            help_text = preset["description_en"] if lang == "en" else preset["description_fa"]
            col_widget.button(
                label,
                key=f"preset_{preset_id}",
                help=help_text,
                on_click=apply_preset,
                args=(preset_id,),
                **_stretch_kwargs(col_widget.button),
            )
        st.button(
            t["btn_reset_profile"],
            key="btn_reset_profile",
            on_click=reset_profile,
        )

        mode_choice = st.radio(
            t["mode_label"],
            options=["full_13", "non_invasive_11"],
            format_func=lambda m: t["mode_full"] if m == "full_13" else t["mode_ni"],
            horizontal=True,
            key="mode_choice",
            on_change=_on_mode_change,
        )
        mode_choice = _canonical_mode(mode_choice)
        st.session_state["canonical_mode_choice"] = mode_choice

        st.subheader(t["inputs_heading"])
        profile = st.session_state["profile_state"]
        for col in (
            "age",
            "sex",
            "cp",
            "trestbps",
            "chol",
            "fbs",
            "restecg",
            "thalach",
            "exang",
            "oldpeak",
            "slope",
        ):
            _hydrate_widget(col)

        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input(
                t["age"],
                min_value=int(NUMERIC_BOUNDS["age"][0]),
                max_value=int(NUMERIC_BOUNDS["age"][1]),
                value=None,
                step=1,
                key="input_age",
                on_change=_sync_widget_to_profile,
                args=("age",),
            )
            sex = st.selectbox(
                t["sex"],
                options=[0, 1],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["sex"][v],
                key="input_sex",
                on_change=_sync_widget_to_profile,
                args=("sex",),
            )
            cp = st.selectbox(
                t["cp"],
                options=[1, 2, 3, 4],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["cp"][v],
                key="input_cp",
                on_change=_sync_widget_to_profile,
                args=("cp",),
            )
            trestbps = st.number_input(
                t["trestbps"],
                min_value=int(NUMERIC_BOUNDS["trestbps"][0]),
                max_value=int(NUMERIC_BOUNDS["trestbps"][1]),
                value=None,
                step=1,
                key="input_trestbps",
                on_change=_sync_widget_to_profile,
                args=("trestbps",),
            )
            chol = st.number_input(
                t["chol"],
                min_value=int(NUMERIC_BOUNDS["chol"][0]),
                max_value=int(NUMERIC_BOUNDS["chol"][1]),
                value=None,
                step=1,
                key="input_chol",
                on_change=_sync_widget_to_profile,
                args=("chol",),
            )
            fbs = st.selectbox(
                t["fbs"],
                options=[0, 1],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["fbs"][v],
                key="input_fbs",
                on_change=_sync_widget_to_profile,
                args=("fbs",),
            )
            restecg = st.selectbox(
                t["restecg"],
                options=[0, 1, 2],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["restecg"][v],
                key="input_restecg",
                on_change=_sync_widget_to_profile,
                args=("restecg",),
            )

        with c2:
            thalach = st.number_input(
                t["thalach"],
                min_value=int(NUMERIC_BOUNDS["thalach"][0]),
                max_value=int(NUMERIC_BOUNDS["thalach"][1]),
                value=None,
                step=1,
                key="input_thalach",
                on_change=_sync_widget_to_profile,
                args=("thalach",),
            )
            exang = st.selectbox(
                t["exang"],
                options=[0, 1],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["exang"][v],
                key="input_exang",
                on_change=_sync_widget_to_profile,
                args=("exang",),
            )
            oldpeak = st.number_input(
                t["oldpeak"],
                min_value=float(NUMERIC_BOUNDS["oldpeak"][0]),
                max_value=float(NUMERIC_BOUNDS["oldpeak"][1]),
                value=None,
                step=0.1,
                key="input_oldpeak",
                on_change=_sync_widget_to_profile,
                args=("oldpeak",),
            )
            slope = st.selectbox(
                t["slope"],
                options=[1, 2, 3],
                index=None,
                placeholder=t["select_placeholder"],
                format_func=lambda v: opt_labels["slope"][v],
                key="input_slope",
                on_change=_sync_widget_to_profile,
                args=("slope",),
            )
            if mode_choice == "full_13":
                _hydrate_widget("ca")
                _hydrate_widget("thal")
                ca_raw = st.selectbox(
                    t["ca"],
                    options=[0, 1, 2, 3, UNKNOWN_SENTINEL],
                    format_func=lambda v: opt_labels["ca"][v],
                    key="input_ca",
                    on_change=_sync_widget_to_profile,
                    args=("ca",),
                )
                thal_raw = st.selectbox(
                    t["thal"],
                    options=[3, 6, 7, UNKNOWN_SENTINEL],
                    format_func=lambda v: opt_labels["thal"][v],
                    key="input_thal",
                    on_change=_sync_widget_to_profile,
                    args=("thal",),
                )
                ca = _canonical_val("ca", ca_raw)
                thal = _canonical_val("thal", thal_raw)
                profile["ca"] = ca
                profile["thal"] = thal
            else:
                # Non-invasive mode ignores ca/thal in calculation while preserving
                # the user's stored profile_state['ca'] and ['thal'] values.
                ca = None
                thal = None
                st.info(t["non_invasive_omitted"])

        profile.update(
            {
                "age": _canonical_val("age", age),
                "sex": _canonical_val("sex", sex),
                "cp": _canonical_val("cp", cp),
                "trestbps": _canonical_val("trestbps", trestbps),
                "chol": _canonical_val("chol", chol),
                "fbs": _canonical_val("fbs", fbs),
                "restecg": _canonical_val("restecg", restecg),
                "thalach": _canonical_val("thalach", thalach),
                "exang": _canonical_val("exang", exang),
                "oldpeak": _canonical_val("oldpeak", oldpeak),
                "slope": _canonical_val("slope", slope),
            }
        )

        # Update sample provenance vs fresh/custom origin
        snapshot = st.session_state.get("sample_snapshot")
        active_preset_id = st.session_state.get("active_preset_id")
        if snapshot is not None and active_preset_id in CLINICAL_PRESETS:
            edited = _compute_edited_fields(profile, snapshot)
            st.session_state["edited_sample_fields"] = edited
            st.session_state["profile_origin"] = "sample_edited" if edited else "sample"
        else:
            has_any = any(profile.get(col) is not None for col in ALL_13_COLS)
            st.session_state["edited_sample_fields"] = []
            st.session_state["profile_origin"] = "custom" if has_any else "fresh"

        if active_preset_id in CLINICAL_PRESETS:
            preset_obj = CLINICAL_PRESETS[active_preset_id]
            preset_label = preset_obj["label_en"] if lang == "en" else preset_obj["label_fa"]
            edited_cols = st.session_state["edited_sample_fields"]
            if edited_cols:
                edited_labels = ", ".join(t.get(c, c) for c in edited_cols)
                st.info(
                    t["sample_banner_edited"].format(
                        label=preset_label, edited=edited_labels
                    )
                )
            else:
                st.info(t["sample_banner_clean"].format(label=preset_label))

        missing_core = [col for col in CORE_11_COLS if profile.get(col) is None]
        if missing_core:
            st.session_state["last_prediction_probability"] = None
            st.session_state["last_prediction_mode"] = None
            st.session_state["last_prediction_z"] = None
            _clear_whatif_state()
            st.divider()
            st.subheader(t["fresh_start_title"])
            st.info(t["fresh_start_body"])
            missing_labels = ", ".join(t.get(col, col) for col in missing_core)
            st.caption(
                t["missing_required_fmt"].format(
                    count=len(missing_core), fields=missing_labels
                )
            )
        else:
            inputs: dict[str, Any] = {col: profile[col] for col in CORE_11_COLS}
            inputs["ca"] = ca
            inputs["thal"] = thal

            requested_mode = "auto" if mode_choice == "full_13" else "non_invasive_11"
            try:
                result = engine.predict(inputs, mode=requested_mode, validate=True)
            except ValidationError as exc:
                st.session_state["last_prediction_probability"] = None
                st.session_state["last_prediction_mode"] = None
                st.session_state["last_prediction_z"] = None
                _clear_whatif_state()
                st.error(
                    t["validation_error_fmt"].format(error=exc),
                    icon=":material/error:",
                )
                result = None

            if result is not None:
                st.session_state["last_prediction_probability"] = result.probability
                st.session_state["last_prediction_mode"] = result.mode
                st.session_state["last_prediction_z"] = result.z

                if mode_choice == "full_13" and result.mode == "non_invasive_11":
                    missing_list = [c for c in ("ca", "thal") if inputs[c] is None]
                    missing_tests = " & ".join(f"`{c}`" for c in missing_list)
                    st.info(
                        t["auto_route_fmt"].format(
                            missing_tests=missing_tests,
                            ca0=engine.weight_for("full_13", "cat__ca_0.0"),
                            thal3=engine.weight_for("full_13", "cat__thal_3.0"),
                        )
                    )

                st.divider()
                st.subheader(t["result_heading"])

                m_col1, m_col2 = st.columns([2, 1])
                with m_col1:
                    st.metric(t["prob_label"], f"{result.probability:.1%}")
                    st.progress(float(result.probability))
                with m_col2:
                    mode_badge = (
                        t["mode_badge_full"] if result.mode == "full_13" else t["mode_badge_ni"]
                    )
                    st.metric(t["active_mode_label"], mode_badge)

                low_pct = _fmt_pct(engine.low_max)
                mod_pct = _fmt_pct(engine.moderate_max)
                if result.risk_band == "low":
                    st.success(
                        t["band_low_fmt"].format(low=low_pct),
                        icon=":material/check_circle:",
                    )
                elif result.risk_band == "moderate":
                    st.warning(
                        t["band_moderate_fmt"].format(low=low_pct, mod=mod_pct),
                        icon=":material/warning:",
                    )
                else:
                    st.error(
                        t["band_high_fmt"].format(mod=mod_pct),
                        icon=":material/error:",
                    )
                st.caption(t["band_note_fmt"].format(low=low_pct, mod=mod_pct))
                omitted_note = t["omitted_note_full"] if result.mode == "full_13" else t["omitted_note_ni"]
                st.info(
                    t["result_interp_fmt"].format(
                        mode_badge=mode_badge,
                        omitted_note=omitted_note,
                    )
                )

                dz_sum = sum(c.delta_z for c in result.contributions)
                eq_text = (
                    f"intercept ({result.intercept:+.4f}) + Σ Δz ({dz_sum:+.4f}) = "
                    f"z ({result.z:+.4f}) → sigmoid(z) = {result.probability:.4f} ({result.probability:.1%})"
                )
                st.markdown(f"**{t['eq_heading']}**")
                st.markdown(
                    f'<div class="ltr-iso"><code>{html.escape(eq_text)}</code></div>',
                    unsafe_allow_html=True,
                )

                st.markdown(f"**{t['chart_heading']}**")
                render_contributions_chart(result, lang)
                st.caption(t["chart_caption"])

                # Interactive What-If Sensitivity Explorer (shared override contract with Android)
                can_toggle_invasive = (
                    mode_choice == "full_13"
                    and inputs["ca"] is not None
                    and inputs["thal"] is not None
                )
                overrides: dict[str, int | float] = st.session_state.setdefault(
                    "whatif_overrides", {}
                )
                st.session_state["whatif_baseline_values"] = {
                    "trestbps": int(round(float(inputs["trestbps"]))),
                    "chol": int(round(float(inputs["chol"]))),
                    "thalach": int(round(float(inputs["thalach"]))),
                    "oldpeak": float(inputs["oldpeak"]),
                }
                st.session_state["whatif_can_toggle_invasive"] = can_toggle_invasive

                st.session_state["whatif_trestbps"] = int(
                    overrides["trestbps"]
                    if "trestbps" in overrides
                    else round(float(inputs["trestbps"]))
                )
                st.session_state["whatif_chol"] = int(
                    overrides["chol"]
                    if "chol" in overrides
                    else round(float(inputs["chol"]))
                )
                st.session_state["whatif_thalach"] = int(
                    overrides["thalach"]
                    if "thalach" in overrides
                    else round(float(inputs["thalach"]))
                )
                st.session_state["whatif_oldpeak"] = float(
                    overrides["oldpeak"]
                    if "oldpeak" in overrides
                    else float(inputs["oldpeak"])
                )
                st.session_state["whatif_mask_invasive"] = (
                    not can_toggle_invasive
                ) or bool(st.session_state.get("whatif_manual_mask_invasive", False))

                with st.expander(t["whatif_heading"], expanded=False):
                    st.caption(t["whatif_subtitle"])
                    wc1, wc2 = st.columns(2)
                    with wc1:
                        wi_trestbps = st.slider(
                            t["trestbps"],
                            min_value=int(NUMERIC_BOUNDS["trestbps"][0]),
                            max_value=int(NUMERIC_BOUNDS["trestbps"][1]),
                            step=1,
                            key="whatif_trestbps",
                            on_change=_on_whatif_slider_change,
                            args=("trestbps",),
                        )
                        wi_chol = st.slider(
                            t["chol"],
                            min_value=int(NUMERIC_BOUNDS["chol"][0]),
                            max_value=int(NUMERIC_BOUNDS["chol"][1]),
                            step=1,
                            key="whatif_chol",
                            on_change=_on_whatif_slider_change,
                            args=("chol",),
                        )
                    with wc2:
                        wi_thalach = st.slider(
                            t["thalach"],
                            min_value=int(NUMERIC_BOUNDS["thalach"][0]),
                            max_value=int(NUMERIC_BOUNDS["thalach"][1]),
                            step=1,
                            key="whatif_thalach",
                            on_change=_on_whatif_slider_change,
                            args=("thalach",),
                        )
                        wi_oldpeak = st.slider(
                            t["oldpeak"],
                            min_value=float(NUMERIC_BOUNDS["oldpeak"][0]),
                            max_value=float(NUMERIC_BOUNDS["oldpeak"][1]),
                            step=0.1,
                            key="whatif_oldpeak",
                            on_change=_on_whatif_slider_change,
                            args=("oldpeak",),
                        )
                    wi_mask = st.checkbox(
                        t["whatif_mask_invasive"],
                        disabled=not can_toggle_invasive,
                        key="whatif_mask_invasive",
                        on_change=_on_whatif_mask_change,
                    )
                    if not can_toggle_invasive:
                        st.caption(t["whatif_mask_disabled"])

                    sim_inputs = dict(inputs)
                    sim_inputs["trestbps"] = int(overrides["trestbps"]) if "trestbps" in overrides else int(inputs["trestbps"])
                    sim_inputs["chol"] = int(overrides["chol"]) if "chol" in overrides else int(inputs["chol"])
                    sim_inputs["thalach"] = int(overrides["thalach"]) if "thalach" in overrides else int(inputs["thalach"])
                    sim_inputs["oldpeak"] = float(overrides["oldpeak"]) if "oldpeak" in overrides else float(inputs["oldpeak"])
                    effective_mask = (not can_toggle_invasive) or bool(
                        st.session_state.get("whatif_manual_mask_invasive", False)
                    )
                    if effective_mask:
                        sim_inputs["ca"] = None
                        sim_inputs["thal"] = None
                        sim_req_mode = "non_invasive_11"
                    else:
                        sim_req_mode = (
                            "auto"
                            if mode_choice == "full_13"
                            and sim_inputs["ca"] is not None
                            and sim_inputs["thal"] is not None
                            else "non_invasive_11"
                        )
                    sim_result = engine.predict(sim_inputs, mode=sim_req_mode, validate=True)
                    st.session_state["last_whatif_probability"] = sim_result.probability
                    st.session_state["last_whatif_inputs"] = {
                        c.feature: c.used_value for c in sim_result.contributions
                    }
                    st.session_state["last_whatif_mode"] = sim_result.mode
                    delta_pct = (sim_result.probability - result.probability) * 100.0
                    sm1, sm2, sm3 = st.columns(3)
                    sm1.metric(t["whatif_baseline"], f"{result.probability:.1%}")
                    sm2.metric(
                        t["whatif_simulated"],
                        f"{sim_result.probability:.1%}",
                        delta=f"{delta_pct:+.1f} {t['whatif_pp_unit']}",
                    )
                    sm3.button(
                        t["whatif_reset"],
                        key="btn_whatif_reset",
                        on_click=_reset_whatif_sliders,
                    )
                    base_badge = t["mode_badge_full"] if result.mode == "full_13" else t["mode_badge_ni"]
                    sim_badge = t["mode_badge_full"] if sim_result.mode == "full_13" else t["mode_badge_ni"]
                    st.caption(t["whatif_models_fmt"].format(base=base_badge, sim=sim_badge))
                    if sim_result.mode != result.mode:
                        st.caption(t["whatif_mode_diff_note"])
                    st.caption(t["whatif_non_causal_note"])

                with st.expander(t["caveat_title"]):
                    st.markdown(
                        t["caveat_body_fmt"].format(
                            age_full=engine.weight_for("full_13", "num__age"),
                            age_ni=engine.weight_for("non_invasive_11", "num__age"),
                            fbs1=engine.weight_for("full_13", "cat__fbs_1.0"),
                            cp4=engine.weight_for("full_13", "cat__cp_4.0"),
                        )
                    )

    with tab_card:
        render_model_card(engine.raw_spec, lang)


if __name__ == "__main__":
    main()
