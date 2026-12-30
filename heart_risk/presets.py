"""Canonical defaults, physiological bounds, and clinical presets."""

from __future__ import annotations

from typing import Any

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (20.0, 100.0),
    "trestbps": (80.0, 220.0),
    "chol": (100.0, 600.0),
    "thalach": (60.0, 220.0),
    "oldpeak": (0.0, 7.0),
}
INTEGER_NUMERIC_COLS: tuple[str, ...] = ("age", "trestbps", "chol", "thalach")
DEFAULT_LOW_MAX: float = 0.35
DEFAULT_MODERATE_MAX: float = 0.65
DEFAULT_RISK_BANDS: dict[str, float] = {
    "low_max": DEFAULT_LOW_MAX,
    "moderate_max": DEFAULT_MODERATE_MAX,
}

CATEGORICAL_CODES: dict[str, tuple[int, ...]] = {
    "sex": (0, 1),
    "cp": (1, 2, 3, 4),
    "fbs": (0, 1),
    "restecg": (0, 1, 2),
    "exang": (0, 1),
    "slope": (1, 2, 3),
    "ca": (0, 1, 2, 3),
    "thal": (3, 6, 7),
}

# Canonical defaults shared across Streamlit and mobile clients (sex=1 Male).
DEFAULT_INPUTS: dict[str, float | int | None] = {
    "age": 55,
    "sex": 1,
    "cp": 1,
    "trestbps": 130,
    "chol": 240,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 1,
    "ca": 0,
    "thal": 3,
}

CLINICAL_PRESETS: dict[str, dict[str, Any]] = {
    "low_risk": {
        "id": "low_risk",
        "label_en": "Low-risk profile",
        "label_fa": "پروفایل کم‌ریسک",
        "description_en": "Younger asymptomatic-free adult, high exercise capacity, normal ca=0 & thal=3.",
        "description_fa": "بزرگسال جوان‌تر با ظرفیت ورزشی بالا و نتایج طبیعی ca=0 و thal=3.",
        "expected_mode": "full_13",
        "expected_band": "low",
        "inputs": {
            "age": 42,
            "sex": 0,
            "cp": 3,
            "trestbps": 118,
            "chol": 195,
            "fbs": 0,
            "restecg": 0,
            "thalach": 176,
            "exang": 0,
            "oldpeak": 0.0,
            "slope": 1,
            "ca": 0,
            "thal": 3,
        },
    },
    "moderate_risk": {
        "id": "moderate_risk",
        "label_en": "Moderate-risk profile",
        "label_fa": "پروفایل ریسک متوسط",
        "description_en": "Middle-aged male with mild hypertension, LVH, ST slope=2, and normal ca=0 & thal=3.",
        "description_fa": "مرد میانسال با فشار خون خفیف، هیپرتروفی بطن چپ، شیب ST=2 و نتایج طبیعی ca=0 و thal=3.",
        "expected_mode": "full_13",
        "expected_band": "moderate",
        "inputs": {
            "age": 58,
            "sex": 1,
            "cp": 2,
            "trestbps": 142,
            "chol": 255,
            "fbs": 0,
            "restecg": 2,
            "thalach": 145,
            "exang": 0,
            "oldpeak": 1.2,
            "slope": 2,
            "ca": 0,
            "thal": 3,
        },
    },
    "high_risk_full": {
        "id": "high_risk_full",
        "label_en": "High-risk (Full 13)",
        "label_fa": "پرریسک (کامل ۱۳ ویژگی)",
        "description_en": "Symptomatic ischemia markers plus invasive findings (ca=2, reversible thal=7).",
        "description_fa": "نشانگرهای ایسکمی همراه با یافته‌های تهاجمی (ca=2 و نقص برگشت‌پذیر thal=7).",
        "expected_mode": "full_13",
        "expected_band": "high",
        "inputs": {
            "age": 63,
            "sex": 1,
            "cp": 4,
            "trestbps": 155,
            "chol": 285,
            "fbs": 0,
            "restecg": 2,
            "thalach": 118,
            "exang": 1,
            "oldpeak": 2.4,
            "slope": 2,
            "ca": 2,
            "thal": 7,
        },
    },
    "high_risk_non_invasive": {
        "id": "high_risk_non_invasive",
        "label_en": "High-risk (Non-invasive 11)",
        "label_fa": "پرریسک (غیرتهاجمی ۱۱ ویژگی)",
        "description_en": "Same symptomatic profile without fluoroscopy/thallium tests (ca=None, thal=None).",
        "description_fa": "همان پروفایل علامت‌دار بدون آزمایش‌های فلوروسکوپی و اسکن تالیوم (ca و thal نامشخص).",
        "expected_mode": "non_invasive_11",
        "expected_band": "high",
        "inputs": {
            "age": 63,
            "sex": 1,
            "cp": 4,
            "trestbps": 155,
            "chol": 285,
            "fbs": 0,
            "restecg": 2,
            "thalach": 118,
            "exang": 1,
            "oldpeak": 2.4,
            "slope": 2,
            "ca": None,
            "thal": None,
        },
    },
}
