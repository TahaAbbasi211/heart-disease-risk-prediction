// strings.dart
//
// Bilingual English / Persian localization for BIOVANTA · HEART V2.0.0.
// Only display labels change with language; numeric model codes never change.

import 'package:flutter/widgets.dart';

/// Active runtime locale notifier (not persisted to disk: zero storage).
final ValueNotifier<Locale> appLocaleNotifier =
    ValueNotifier<Locale>(const Locale('en'));

const List<Locale> kSupportedLocales = <Locale>[
  Locale('en'),
  Locale('fa'),
];

const Map<String, String> kEnglishStrings = <String, String>{
  // --- Brand & shell ------------------------------------------------------
  'brandName': 'BIOVANTA · HEART',
  'appTitle': 'Heart Disease Risk Prediction',
  'launcherLabel': 'Heart Risk',
  'appVersion': 'V2.0.0',
  'languageToggle': 'فارسی',
  'themeTooltip': 'Switch Obsidian Dark / Clinical Paper',
  'languageTooltip': 'Switch English / فارسی',
  'navAssess': 'Assess',
  'navExplain': 'Explain',
  'navLabInfo': 'Lab & Info',

  // --- Permanent disclaimer ----------------------------------------------
  'disclaimer':
      'Educational project. NOT a medical diagnostic tool.\n'
          '100% offline on-device inference — zero internet permission or storage.',

  // --- Telemetry & mode ---------------------------------------------------
  'telemetryFmt': 'Offline · 2 Modes · {kb} KB · LogReg v2',
  'modeLabel': 'Inference Mode',
  'modeFull13': 'Full Clinical · 13',
  'modeNonInvasive11': 'Non-Invasive · 11',
  'modeBadgeFull': 'Full 13',
  'modeBadgeNi': 'Non-Invasive 11',
  'nonInvasiveOmitted':
      'Non-Invasive Screening mode excludes fluoroscopy (ca) and thallium scan (thal).',
  'autoRouteBanner':
      'Clinical safety auto-routing active: {missing} is marked "Not tested / Unknown", '
          'so inference automatically switched to non_invasive_11 instead of mode-imputing '
          'inside full_13 (where ca=0 has weight {ca0} and thal=3 has weight {thal3}; '
          'these are full_13 weights, not a fixed inter-model difference).',
  'unknownOption': 'Not tested / Unknown',

  // --- Presets ------------------------------------------------------------
  'presetsHeading': 'Clinical Presets (Illustrative Samples)',
  'presetsHint': 'Tap an illustrative sample profile, or enter your own 11+ inputs below',
  'btnClearProfile': 'Clear All & Start Fresh',
  'selectHint': 'Select...',
  'freshStartTitle': 'Fresh profile — no personal risk calculated yet',
  'freshStartBody':
      'Complete the 11 required clinical inputs below (ca and thal default to Not tested / Unknown) or choose an illustrative sample profile.',
  'missingRequiredFmt': 'Remaining required inputs ({count}/11): {fields}',
  'sampleBannerClean':
      'Illustrative sample active: {label} — demo preset values, not personal data.',
  'sampleBannerEdited':
      'Sample edited ({label}): you changed {edited}. Remaining fields still use this sample profile.',
  'presetLowTitle': 'Low-Risk Profile',
  'presetLowDesc': '42F · normal stress & ca=0, thal=3',
  'presetModerateTitle': 'Moderate-Risk Profile',
  'presetModerateDesc': '58M · mild HTN, LVH & slope=2',
  'presetHighFullTitle': 'High-Risk (Full 13)',
  'presetHighFullDesc': '63M · ischemia + ca=2, thal=7',
  'presetHighNiTitle': 'High-Risk (Non-Inv 11)',
  'presetHighNiDesc': '63M · symptomatic, ca/thal unknown',

  // --- Input groups & 13 features ----------------------------------------
  'groupDemographics': 'Demographics & Chest Pain',
  'groupVitalsLabs': 'Vitals & Laboratory',
  'groupStressTest': 'Exercise Stress Test',
  'groupSpecializedTests': 'Specialized / Invasive Tests',
  'age': 'Age',
  'sex': 'Sex',
  'sexFemale': 'Female',
  'sexMale': 'Male',
  'cp': 'Chest pain type',
  'cpTypical': 'Typical angina',
  'cpAtypical': 'Atypical angina',
  'cpNonAnginal': 'Non-anginal pain',
  'cpAsymptomatic': 'Asymptomatic',
  'trestbps': 'Resting blood pressure (mm Hg)',
  'chol': 'Cholesterol (mg/dl)',
  'fbs': 'Fasting blood sugar',
  'fbsNo': 'No (≤ 120 mg/dl)',
  'fbsYes': 'Yes (> 120 mg/dl)',
  'restecg': 'Resting ECG',
  'restecgNormal': 'Normal',
  'restecgStt': 'ST-T abnormality',
  'restecgLvh': 'LV hypertrophy',
  'thalach': 'Max heart rate achieved',
  'exang': 'Exercise-induced angina',
  'exangNo': 'No',
  'exangYes': 'Yes',
  'oldpeak': 'ST depression (oldpeak)',
  'slope': 'ST segment slope',
  'slopeUpsloping': 'Upsloping',
  'slopeFlat': 'Flat',
  'slopeDownsloping': 'Downsloping',
  'ca': 'Major vessels colored by fluoroscopy',
  'thal': 'Thallium test result',
  'thalNormal': 'Normal',
  'thalFixed': 'Fixed defect',
  'thalReversible': 'Reversible defect',
  'range': 'Range',
  'rangeHelper': 'Range: {min} - {max}',

  // --- Results & risk bands ----------------------------------------------
  'predict': 'Predict',
  'estimatedProbability': 'Estimated probability of heart disease',
  'activeModelLabel': 'Active Model',
  'bandLower': 'Lower risk band',
  'bandModerate': 'Moderate risk band',
  'bandHigher': 'Higher risk band',
  'bandLowerRangeFmt': 'Lower risk band (< {low}%)',
  'bandModerateRangeFmt': 'Moderate risk band ({low}%–{mod}%)',
  'bandHigherRangeFmt': 'Higher risk band (≥ {mod}%)',
  'bandNote':
      'Risk bands (<{low}% lower, {low}–{mod}% moderate, ≥{mod}% higher) are illustrative '
          'cut-offs from model.json, separate from the 50% (0.50) classification cutoff. Not for medical decisions.',
  'resultInterpFmt':
      'Educational estimate for the UCI concurrent label — not medical diagnosis or future-years risk prediction. Active: {mode} ({omitted}).',
  'omittedNoteFull': '13 inputs incl. ca & thal + stress/ECG',
  'omittedNoteNi': 'ca & thal excluded; stress/ECG inputs used',

  // --- Validation & loading ----------------------------------------------
  'errorNotANumber': '{field} must be a valid number.',
  'errorMustBeInteger': '{field} must be a whole number (no decimal point).',
  'errorOutOfRange': '{field} must be between {min} and {max}.',
  'errorPleaseEnter': 'Please enter a value for {field}.',
  'errorPleaseSelect': 'Please select a value for {field}.',
  'errorModelLoading': 'Loading on-device model...',
  'errorModelLoad': 'Could not load the model: {error}',
  'fixValidationPrompt': 'Fix the highlighted input values to compute risk.',
  'invalidInputTitle': 'Prediction paused — fix invalid inputs',
  'invalidInputExplainBody':
      'Return to the Assess tab and fix the highlighted fields to view the exact equation, Δz breakdown, and What-If sensitivity.',

  // --- Explain tab --------------------------------------------------------
  'explainTitle': 'Additive Log-Odds Explainability',
  'equationTitle': 'Exact Logistic Equation',
  'equationFormulaNote': 'intercept + Σ Δz = z → sigmoid(z) = probability',
  'contributionsTitle': 'Per-Feature Contributions (Δz)',
  'contributionsSubtitle': 'Sorted by |Δz| magnitude across active features',
  'dirRisk': 'Increases risk (+Δz)',
  'dirProtective': 'Lowers risk (-Δz)',
  'dirNeutral': 'Neutral (0)',
  'whatIfTitle': 'What-If Sensitivity Explorer',
  'whatIfSubtitle': 'Adjust key vitals or test availability vs current baseline',
  'whatIfBaseline': 'Baseline',
  'whatIfSimulated': 'What-If',
  'whatIfDelta': 'Delta',
  'whatIfInvasiveToggle': 'Mask ca & thal as Unknown (route to non_invasive_11)',
  'whatIfInvasiveDisabledNote':
      'Already running non_invasive_11 (ca/thal unavailable or excluded) — unmasking requires Full 13 with observed ca & thal.',
  'whatIfReset': 'Reset sliders',
  'caveatTitle': 'Understanding counter-intuitive weights (age, fbs, cp=4)',
  'caveatBody':
      '• Why age is {ageFull} in full_13: univariately in Cleveland, older age correlates '
          'positively with the label (r = +0.223), but age correlates with ca (r = +0.363) and lower thalach (r = -0.394). '
          'Conditioning on all markers gives partial slope {ageFull} in full_13 ({ageNi} in non_invasive_11).\n'
          '• Why fbs > 120 ({fbs1}) is near zero: only 45/303 patients had fbs=1 with similar '
          'prevalence (48.9% vs 45.3%, p = 0.746), reflecting sampling noise.\n'
          '• Why asymptomatic cp=4 carries weight {cp4}: patients referred for angiography '
          'without typical angina had silent ischemia or abnormal stress tests (72.9% prevalence).',

  // --- Lab & Info tab -----------------------------------------------------
  'labTitle': 'BIOVANTA · HEART',
  'labTagline': 'Single-source-of-truth dual-mode clinical probability instrument',
  'themeLabel': 'Appearance',
  'themeDark': 'Obsidian Dark',
  'themeLight': 'Clinical Paper',
  'themeSystem': 'System',
  'languageSectionLabel': 'Language',
  'labArchTitle': 'Single Source of Truth (model.json v2)',
  'labArchBody':
      'This Android app evaluates identical arithmetic formulas and risk thresholds from '
          'mobile_export/model.json as the web runtime — zero ML runtime libraries, zero network calls.',
  'labInternalTitle': 'Internal Cleveland Validation (N=303)',
  'labFoldRangeNote':
      'Primary benchmark: Nested 10×5 CV (inner C tuning). Final weights fit strictly on N=242; '
          '50-fold brackets [2.5–97.5%] show fold dispersion, NOT an independent population CI.',
  'labMetricCol': 'Metric',
  'labNestedCvCol': 'Nested 10×5',
  'labRepCvCol': '10×5 CV',
  'labTest61Col': 'Test (61)',
  'labSens05Label': '@0.50 Sensitivity',
  'labSpec05Label': '@0.50 Specificity',
  'labPpv05Label': '@0.50 PPV',
  'labNpv05Label': '@0.50 NPV',
  'labTrainCvFmt': '5-fold train CV ROC-AUC (N=242): {mean} ± {std} · C={c} · {dims} features',
  'labExternalTitle': 'Zero-Retraining UCI External Validation',
  'labExternalNote':
      'Switzerland (100% chol=0 -> 0/123 form-eligible, only 8 negatives, 63.2% mean pred vs 93.5% prevalence) and VA (24.5% chol=0) '
          'show severe prevalence/missingness shifts that degrade uncalibrated probabilities. Eligible AUC differences reflect cohort selection, not causal imputation benefit.',
  'labCohortCol': 'Cohort',
  'labNPrevCol': 'N (Prev)',
  'labRawAucEceCol': 'Raw AUC / ECE',
  'labCleanAucEceCol': 'Clean AUC / ECE',
  'labEligibleAucEceCol': 'Eligible 11/11',
  'labPredObsCol': 'Pred / Obs',
  'cohortHungarian': 'Hungarian',
  'cohortSwitzerland': 'Switzerland',
  'cohortVa': 'VA Long Beach',
  'cohortPooled': 'Pooled External',
  'labOfflineTitle': 'Verified Offline Privacy',
  'labOfflineBody':
      'Release APK declares zero INTERNET permission and zero persistent storage plugins. '
          'All numbers are computed ephemerally in RAM.',
  'labAttribution':
      'Dataset: UCI Machine Learning Repository — Heart Disease (Cleveland, Hungarian, Switzerland, VA Long Beach).',
};

const Map<String, String> kPersianStrings = <String, String>{
  // --- Brand & shell ------------------------------------------------------
  'brandName': 'BIOVANTA · HEART',
  'appTitle': 'ریسک بیماری قلبی',
  'launcherLabel': 'ریسک قلبی',
  'appVersion': 'V2.0.0',
  'languageToggle': 'English',
  'themeTooltip': 'تغییر تم تاریک / کاغذ بالینی',
  'languageTooltip': 'تغییر زبان فارسی / English',
  'navAssess': 'ارزیابی',
  'navExplain': 'تحلیل Δz',
  'navLabInfo': 'کارت مدل',

  // --- Permanent disclaimer ----------------------------------------------
  'disclaimer':
      'این برنامه یک پروژه‌ی آموزشی است و ابزار تشخیص پزشکی نیست؛ جایگزین مراجعه به پزشک نیست.\n'
          'اجرای ۱۰۰٪ آفلاین روی گوشی بدون دسترسی اینترنت و بدون ذخیره‌سازی.',

  // --- Telemetry & mode ---------------------------------------------------
  'telemetryFmt': 'آفلاین · 2 حالت · {kb} KB · LogReg v2',
  'modeLabel': 'حالت محاسبه',
  'modeFull13': 'بالینی کامل · 13',
  'modeNonInvasive11': 'غیرتهاجمی · 11',
  'modeBadgeFull': 'کامل 13',
  'modeBadgeNi': 'غیرتهاجمی 11',
  'nonInvasiveOmitted':
      'در حالت غربالگری غیرتهاجمی، آزمایش‌های فلوروسکوپی (ca) و اسکن تالیوم (thal) لحاظ نمی‌شوند.',
  'autoRouteBanner':
      'مسیریابی ایمن خودکار فعال شد: به دلیل نامشخص بودن {missing}، محاسبه با مدل ۱۱ ویژگی '
          'non_invasive_11 انجام شد؛ در مدل full_13 جایگزینی پیش‌فرض، ca=0 (ضریب {ca0}) و/یا thal=3 (ضریب {thal3}) '
          'را می‌گذاشت (این‌ها ضرایب دسته در full_13 هستند، نه اختلاف ثابت دو مدل یا اثر فقدان یک تست).',
  'unknownOption': 'آزمایش نشده / نامشخص',

  // --- Presets ------------------------------------------------------------
  'presetsHeading': 'نمونه‌های بالینی آماده (پروفایل‌های نمایشی)',
  'presetsHint': 'یک نمونهٔ نمایشی انتخاب کنید یا ۱۱ ورودی لازم زیر را پر کنید',
  'btnClearProfile': 'پاک‌کردن همه و شروع تازه',
  'selectHint': 'انتخاب کنید...',
  'freshStartTitle': 'پروفایل تازه — هنوز نتیجه‌ای محاسبه نشده است',
  'freshStartBody':
      'برای محاسبه، هر ۱۱ ورودی لازم زیر را تکمیل کنید (آزمایش‌های ca و thal به‌طور پیش‌فرض نامشخص هستند) یا یکی از نمونه‌های آماده را انتخاب کنید.',
  'missingRequiredFmt': 'ورودی‌های لازم باقی‌مانده ({count}/11): {fields}',
  'sampleBannerClean':
      'پروفایل نمونه فعال است: «{label}» — مقادیر نمایشی نمونه هستند، نه دادهٔ شخصی.',
  'sampleBannerEdited':
      'پروفایل نمونهٔ ویرایش‌شده («{label}»): شما {edited} را تغییر دادید؛ سایر فیلدها همچنان مقادیر همین نمونه هستند.',
  'presetLowTitle': 'پروفایل کم‌ریسک',
  'presetLowDesc': 'زن 42 ساله · آزمایش‌های طبیعی',
  'presetModerateTitle': 'پروفایل ریسک متوسط',
  'presetModerateDesc': 'مرد 58 ساله · فشار خفیف و LVH',
  'presetHighFullTitle': 'پرریسک (کامل 13)',
  'presetHighFullDesc': 'مرد 63 ساله · ایسکمی + ca=2, thal=7',
  'presetHighNiTitle': 'پرریسک (غیرتهاجمی 11)',
  'presetHighNiDesc': 'مرد 63 ساله · علامت‌دار، ca/thal نامشخص',

  // --- Input groups & 13 features ----------------------------------------
  'groupDemographics': 'اطلاعات پایه و درد قفسه سینه',
  'groupVitalsLabs': 'علائم حیاتی و آزمایش خون',
  'groupStressTest': 'آزمون ورزش و نوار قلب',
  'groupSpecializedTests': 'آزمایش‌های تخصصی / تهاجمی',
  'age': 'سن',
  'sex': 'جنسیت',
  'sexFemale': 'زن',
  'sexMale': 'مرد',
  'cp': 'نوع درد قفسه سینه',
  'cpTypical': 'آنژین تیپیک',
  'cpAtypical': 'آنژین آتیپیک',
  'cpNonAnginal': 'درد غیرآنژینی',
  'cpAsymptomatic': 'بدون علامت',
  'trestbps': 'فشار خون در حالت استراحت (mm Hg)',
  'chol': 'کلسترول (mg/dl)',
  'fbs': 'قند خون ناشتا',
  'fbsNo': 'خیر (≤ 120 mg/dl)',
  'fbsYes': 'بله (> 120 mg/dl)',
  'restecg': 'نوار قلب در حالت استراحت',
  'restecgNormal': 'طبیعی',
  'restecgStt': 'ناهنجاری ST-T',
  'restecgLvh': 'هیپرتروفی بطن چپ',
  'thalach': 'حداکثر ضربان قلب',
  'exang': 'آنژین ناشی از ورزش',
  'exangNo': 'خیر',
  'exangYes': 'بله',
  'oldpeak': 'افت قطعه ST (oldpeak)',
  'slope': 'شیب قطعه ST',
  'slopeUpsloping': 'صعودی',
  'slopeFlat': 'تخت',
  'slopeDownsloping': 'نزولی',
  'ca': 'تعداد رگ‌های اصلی رنگ‌شده در فلوروسکوپی',
  'thal': 'نتیجه‌ی اسکن تالیوم',
  'thalNormal': 'طبیعی',
  'thalFixed': 'نقص ثابت',
  'thalReversible': 'نقص برگشت‌پذیر',
  'range': 'بازه',
  'rangeHelper': 'بازه: {min} - {max}',

  // --- Results & risk bands ----------------------------------------------
  'predict': 'پیش‌بینی',
  'estimatedProbability': 'احتمال تخمینی بیماری قلبی',
  'activeModelLabel': 'مدل فعال',
  'bandLower': 'ریسک کمتر',
  'bandModerate': 'ریسک متوسط',
  'bandHigher': 'ریسک بالاتر',
  'bandLowerRangeFmt': 'ریسک کمتر (< {low}%)',
  'bandModerateRangeFmt': 'ریسک متوسط ({low}%–{mod}%)',
  'bandHigherRangeFmt': 'ریسک بالاتر (≥ {mod}%)',
  'bandNote':
      'بازه‌های نمایشی (<{low}% کمتر، {low}–{mod}% متوسط، ≥{mod}% بالاتر) از model.json خوانده می‌شوند، '
          'از آستانهٔ ۵۰٪ (0.50) دسته‌بندی جدا هستند و آستانهٔ بالینی نیستند. این یک پروژه‌ی آموزشی است.',
  'resultInterpFmt':
      'این عدد برآورد مدل از وجود بیماری در داده‌های مشابه UCI است. برای تشخیص پزشکی یا پیش‌بینی ابتلا در سال‌های آینده طراحی نشده است. فعال: {mode} ({omitted}).',
  'omittedNoteFull': '۱۳ ویژگی شامل ca و thal + تست ورزش و نوار قلب',
  'omittedNoteNi': 'ca و thal کنار گذاشته شدند؛ تست ورزش و نوار قلب لحاظ می‌شوند',

  // --- Validation & loading ----------------------------------------------
  'errorNotANumber': 'مقدار {field} باید یک عدد معتبر باشد.',
  'errorMustBeInteger': 'مقدار {field} باید یک عدد صحیح (بدون اعشار) باشد.',
  'errorOutOfRange': 'مقدار {field} باید بین {min} و {max} باشد.',
  'errorPleaseEnter': 'لطفاً مقدار {field} را وارد کنید.',
  'errorPleaseSelect': 'لطفاً گزینهٔ {field} را انتخاب کنید.',
  'errorModelLoading': 'مدل در حال بارگذاری است، لطفاً کمی صبر کنید...',
  'errorModelLoad': 'بارگذاری مدل ممکن نشد: {error}',
  'fixValidationPrompt': 'برای محاسبهٔ ریسک، مقادیر خطادار را اصلاح کنید.',
  'invalidInputTitle': 'محاسبه متوقف شد — ورودی‌ها را اصلاح کنید',
  'invalidInputExplainBody':
      'برای مشاهدهٔ معادلهٔ دقیق، نمودار Δz و تحلیل «چه می‌شود اگر»، به تب ارزیابی برگردید و مقادیر نامعتبر زیر را اصلاح کنید.',

  // --- Explain tab --------------------------------------------------------
  'explainTitle': 'توضیح‌پذیری دقیق لگاریتم شانس',
  'equationTitle': 'معادله‌ی دقیق لجستیک',
  'equationFormulaNote': 'intercept + Σ Δz = z → sigmoid(z) = احتمال',
  'contributionsTitle': 'سهم هر ویژگی (Δz)',
  'contributionsSubtitle': 'مرتب‌شده بر اساس بزرگی |Δz| در مدل فعال',
  'dirRisk': 'افزایش‌دهنده (+Δz)',
  'dirProtective': 'کاهش‌دهنده (-Δz)',
  'dirNeutral': 'خنثی (0)',
  'whatIfTitle': 'کاوشگر حساسیت «چه می‌شود اگر»',
  'whatIfSubtitle': 'تغییر شاخص‌های حیاتی یا وضعیت آزمایش‌ها نسبت به مقدار فعلی',
  'whatIfBaseline': 'پایه فعلی',
  'whatIfSimulated': 'شبیه‌سازی',
  'whatIfDelta': 'تغییر',
  'whatIfInvasiveToggle': 'نامشخص کردن ca و thal (مسیر non_invasive_11)',
  'whatIfInvasiveDisabledNote':
      'هم‌اکنون مدل غیرتهاجمی 11 فعال است (ca/thal نامشخص یا حذف شده‌اند)؛ برای بازگشت به مدل کامل باید هر دو تست در حالت ۱۳ ویژگی مقدار داشته باشند.',
  'whatIfReset': 'بازنشانی اسلایدرها',
  'caveatTitle': 'توضیح ضرایب هم‌خطی و سوگیری ارجاع (age، fbs، cp=4)',
  'caveatBody':
      '• چرا ضریب age در full_13 برابر {ageFull} است؟ به‌صورت تک‌متغیره سن با برچسب بیماری همبستگی مثبت دارد '
          '(r = +0.223)، اما با ca (r = +0.363) و کاهش thalach (r = -0.394) همبستگی دارد و با کنترل هم‌زمان همه، '
          'شیب باقیمانده در full_13 برابر {ageFull} (و در non_invasive_11 برابر {ageNi}) است.\n'
          '• چرا fbs > 120 ({fbs1}) نزدیک صفر است؟ تنها 45/303 بیمار قند ناشتای بالا داشته‌اند و شیوع دو گروه مشابه است '
          '(48.9% در برابر 45.3%, p = 0.746).\n'
          '• چرا درد بدون علامت (cp=4) وزن {cp4} دارد؟ بیماران بدون درد تیپیک در بخش آنژیوگرافی '
          'به دلیل ایسکمی خاموش یا تست ورزش غیرطبیعی ارجاع شده‌اند (شیوع 72.9%).',

  // --- Lab & Info tab -----------------------------------------------------
  'labTitle': 'BIOVANTA · HEART',
  'labTagline': 'ابزار ارزیابی احتمال بیماری قلبی دوحالته با منبع واحد',
  'themeLabel': 'ظاهر برنامه',
  'themeDark': 'تاریک ابسیدین',
  'themeLight': 'کاغذ بالینی',
  'themeSystem': 'همگام با سیستم',
  'languageSectionLabel': 'زبان',
  'labArchTitle': 'معماری منبع واحد (model.json v2)',
  'labArchBody':
      'نسخه‌ی اندروید دقیقاً فرمول‌های خطی و آستانه‌های فایل mobile_export/model.json را مشابه وب اجرا می‌کند؛ '
          'بدون کتابخانه‌ی ML و بدون هیچ دسترسی به اینترنت.',
  'labInternalTitle': 'اعتبارسنجی داخلی کلیولند (N=303)',
  'labFoldRangeNote':
      'معیار اصلی: Nested 10×5 CV (تنظیم C در فولد داخلی). وزن‌های نهایی فقط روی N=242 برازش شده‌اند؛ '
          'بازه‌های [2.5–97.5%] پراکندگی ۵۰ فولد هستند و فاصلهٔ اطمینان مستقل محسوب نمی‌شوند.',
  'labMetricCol': 'معیار',
  'labNestedCvCol': 'Nested 10×5',
  'labRepCvCol': 'CV 10×5',
  'labTest61Col': 'آزمون (61)',
  'labSens05Label': 'حساسیت @0.50',
  'labSpec05Label': 'ویژگی @0.50',
  'labPpv05Label': 'PPV @0.50',
  'labNpv05Label': 'NPV @0.50',
  'labTrainCvFmt': 'CV 5تایی آموزش (N=242): {mean} ± {std} · C={c} · {dims} ویژگی',
  'labExternalTitle': 'اعتبارسنجی خارجی UCI بدون بازآموزی',
  'labExternalNote':
      'سوئیس (100% کلسترول 0 ← 0/123 واجدشرایط، تنها 8 منفی، پیش‌بینی میانگین 63.2% در برابر شیوع 93.5%) و VA (24.5% کلسترول 0) '
          'دارای تغییر شدید شیوع و فقدان داده هستند؛ تفاوت AUC زیرگروه واجدشرایط ناشی از سوگیری انتخاب است نه اثر علّی جایگزینی.',
  'labCohortCol': 'گروه',
  'labNPrevCol': 'تعداد (شیوع)',
  'labRawAucEceCol': 'AUC/ECE خام',
  'labCleanAucEceCol': 'AUC/ECE تمیز',
  'labEligibleAucEceCol': 'واجدشرایط 11/11',
  'labPredObsCol': 'پیش‌بینی / واقعی',
  'cohortHungarian': 'مجارستان',
  'cohortSwitzerland': 'سوئیس',
  'cohortVa': 'لانگ‌بیچ VA',
  'cohortPooled': 'تجمیع خارجی',
  'labOfflineTitle': 'حریم خصوصی و آفلاین بودن',
  'labOfflineBody':
      'فایل نصبی فاقد مجوز INTERNET و فاقد افزونه‌ی ذخیره‌سازی است؛ همه‌ی اعداد فقط در حافظه‌ی موقت محاسبه می‌شوند.',
  'labAttribution':
      'منبع داده: UCI Machine Learning Repository — Heart Disease (Cleveland, Hungarian, Switzerland, VA Long Beach).',
};

class AppStrings {
  const AppStrings(this.locale);

  final Locale locale;

  bool get isFa => locale.languageCode == 'fa';

  Map<String, String> get _map => mapFor(locale);

  static Map<String, String> mapFor(Locale locale) =>
      locale.languageCode == 'fa' ? kPersianStrings : kEnglishStrings;

  static AppStrings of(BuildContext context) {
    final loc = Localizations.maybeLocaleOf(context) ?? appLocaleNotifier.value;
    return AppStrings(loc);
  }

  static String fill(String template, Map<String, Object> values) {
    var out = template;
    values.forEach((key, value) {
      out = out.replaceAll('{$key}', '$value');
    });
    return out;
  }

  String s(String key) => _map[key] ?? kEnglishStrings[key] ?? key;

  String sf(String key, Map<String, Object> values) => fill(s(key), values);

  String featureLabel(String code) => s(code);
}

class AppStringsDelegate extends LocalizationsDelegate<AppStrings> {
  const AppStringsDelegate();

  @override
  bool isSupported(Locale locale) =>
      kSupportedLocales.any((l) => l.languageCode == locale.languageCode);

  @override
  Future<AppStrings> load(Locale locale) async => AppStrings(locale);

  @override
  bool shouldReload(AppStringsDelegate old) => false;
}
