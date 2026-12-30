# Heart Disease Risk Prediction

End-to-end machine learning project on the UCI Heart Disease datasets: exploratory analysis, leakage-free dual-mode preprocessing (`full_13` and `non_invasive_11`), nested and repeated stratified cross-validation, calibration and finite-sample uncertainty analysis, zero-retraining external evaluation across three independent UCI hospital cohorts, a pure-Python runtime engine (`heart_risk/`), a bilingual (English / فارسی) Streamlit web app (`app.py`), and an offline bilingual Flutter Android client (`android_app/`, `ir.biovanta.heartrisk`, `V2.0.0+3`) backed by a single-source-of-truth JSON artifact (`mobile_export/model.json` v2).

> **Research & Educational Prototype — Critical Limitations:**
> - **Concurrent UCI Label Only:** Estimates statistical probability of a *concurrent* angiographic stenosis label (`num > 0`) in referred cardiac catheterization cohorts at evaluation time. It contains **no temporal follow-up horizon** and is **not** designed for medical diagnosis or predicting future heart-disease onset.
> - **Feature Availability:** `non_invasive_11` omits only fluoroscopy (`ca`) and thallium scintigraphy (`thal`); it **still requires exercise stress-test & ECG predictors** (`thalach`, `exang`, `oldpeak`, `slope`, `restecg`).
> - **Non-Causal & Uncalibrated Out-of-Domain:** Coefficients, `Δz` breakdowns, and What-If sliders describe conditional statistical associations inside Cleveland (`N=303`, `45.9%` prevalence), not causal intervention effects. Uncalibrated external hospital probabilities diverge sharply under base-rate shifts (`93.5%` Switzerland, `74.5%` VA Long Beach), and `0/123` Switzerland records qualify under strict 11-feature form bounds (`100% chol == 0`).

---

## Quickstart & Testing

### 1. Lightweight Web App (Zero ML Runtime Dependencies)

```bash
pip install -r requirements.txt
streamlit run app.py
```

`heart_risk/` and `app.py` use only Python standard library modules (`streamlit` for UI) and never import `scikit-learn`, `numpy`, `pandas`, `scipy`, `joblib`, `shap`, `matplotlib`, or `seaborn`.

### 2. Unified Verification, Asset Sync & Tests (Offline-Safe)

```bash
pip install -r requirements-dev.txt
python scripts/verify_project.py --offline          # fast non-mutating check (Python + Flutter)
python scripts/verify_project.py --full --offline   # adds clean-temp repro, model compare & debug APK build
```

Individual non-mutating / reproduction commands used in CI:

```bash
python mobile_export/sync_mobile_assets.py --check
python scripts/sync_readme_metrics.py --check
python mobile_export/verify_formula.py
python -m pytest -q
git diff --check
```

To regenerate the full scientific report (`docs/heart_v2_evaluation_report.md` and `docs/evaluation_metrics.json`), re-export `mobile_export/model.json` & `golden_cases.json` (with provenance lock), sync `android_app/` & `README.md`, and compare against a reference model:

```bash
python scripts/evaluate_heart.py                    # pass --offline if data/external/ is pre-cached
python mobile_export/export_model.py
python mobile_export/compare_models.py <ref_model.json> mobile_export/model.json --heart-csv data/heart.csv
python mobile_export/sync_mobile_assets.py
python scripts/sync_readme_metrics.py
python mobile_export/verify_formula.py
```

### 3. Offline Android App (`ir.biovanta.heartrisk`, `2.0.0+3`)

```bash
cd android_app
flutter pub get
flutter analyze
flutter test
flutter build apk --debug
```

See [android_app/README.md](android_app/README.md) and [android_app/android/SIGNING.md](android_app/android/SIGNING.md) for offline architecture, fail-closed release signing, and verification details.

---

## Architecture: Single Source of Truth (`model.json` v2)

In **v2** (retiring legacy runtime `model.pkl` completely):
- **`mobile_export/model.json`** (`heart-risk-linear-formula/2`, provenance-bound to `docs/evaluation_metrics.json` & shared config in `scripts/ml_common.py`) is the single source of truth shared identically across Python (`heart_risk/engine.py`), Streamlit (`app.py`), and Android (`android_app/lib/heart_model.dart`, synced byte-for-byte via `mobile_export/sync_mobile_assets.py`).
- **Strict Interactive vs. Research Paths:**
  - `predict(...)` rejects empty `{}` requests, missing/`null` core-11 fields, unknown keys, out-of-bounds values, invalid category codes, and `validate=False` (fresh UI starts empty with zero prefilled personal risk).
  - `predict_research(...)` / `predictResearch(...)` is the explicit opt-in API for notebook/golden-case reproduction and controlled imputation benchmarks.
- **Dual-Mode Clinical Auto-Routing (`mode="auto"`):**
  - `full_13`: all `13` inputs (`5` numeric + `8` categorical, `28` encoded features, `C = 1.0`).
  - `non_invasive_11`: `11` non-fluoroscopy/non-thallium features (`5` numeric + `6` categorical, `21` encoded features, `C = 0.1`), excluding `ca` and `thal`.
  - Marking either `ca` or `thal` as Unknown routes `mode="auto"` safely to `non_invasive_11` instead of silently assuming `ca=0` & `thal=3` inside `full_13` (`-2.0389` log-odds shift on missing `ca`/`thal`), preserving recall on symptomatic held-out positives (`0.8571` vs naive mode-imputed `0.5714`).
- **Shared Dynamic UI Contract:** Illustrative display bands (`<35%` lower, `35–65%` moderate, `≥65%` higher) are read strictly from `risk_bands` in `model.json` (kept separate from the `0.50` binary classification threshold), paired with non-color icons, semantic labels, interactive descriptive What-If explorers, and `@0.50` operating summaries in both English and Persian (`en` / `fa`). Android declares `android:allowBackup="false"` and zero `INTERNET` / storage permissions.

---

## Validation Summary

Full statistical details — including `B=2000` (`seed=42`) record-level bootstrap 95% CIs, `@0.50` confusion matrices and Wilson 95% intervals with exact numerators/denominators, exact 10-bin ECE bin edges, mutually exclusive missing/out-of-bounds exclusion breakdowns, collinearity analyses, calibration slope/CITL & prior-odds recalibration, multi-threshold Decision Curve Net Benefit, 4-center Leave-One-Center-Out (`LOCO-CV`), imputation sensitivity, and spline/ElasticNet nested CV benchmarks — are published in [docs/heart_v2_evaluation_report.md](docs/heart_v2_evaluation_report.md) and [docs/evaluation_metrics.json](docs/evaluation_metrics.json).

<!-- BEGIN:AUTO_METRICS_INTERNAL -->
### 1. Primary Internal Benchmark — Nested `10×5` Repeated Stratified CV (`N = 303`)

Final exported weights are fitted strictly on **`X_train` (`N=242`, `random_state=42`)** after 5-fold CV hyperparameter selection (`C=1.0` for `full_13`, `C=0.1` for `non_invasive_11`). **Nested `10×5` CV** (inner 5-fold `C` tuning inside each of 50 outer splits across all `N=303` rows, with in-fold imputation/scaling/encoding) serves as the primary internal generalization benchmark; brackets `[2.5%, 97.5%]` show cross-fold empirical dispersion across 50 overlapping splits (**not** an independent confidence interval):

| Model (Nested `10×5`, Inner `C` Tuned) | ROC-AUC (Mean ± SD `[50-fold range]`) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |
|---|---|---|---|---|---|
| Logistic Regression (`full_13`) | `0.912 ± 0.033` `[0.850, 0.968]` | `0.910 ± 0.033` | `0.118 ± 0.022` | `0.119 ± 0.025` | `0.382 ± 0.056` |
| Logistic Regression (`non_invasive_11`) | `0.875 ± 0.037` `[0.799, 0.940]` | `0.869 ± 0.040` | `0.145 ± 0.021` | `0.120 ± 0.025` | `0.449 ± 0.054` |

Held-out **`test_61` (`N = 61`, `28` positive, evaluated once using `X_train` weights):**
- `full_13`: ROC-AUC `0.9665` (`[0.923, 0.996]`), AP `0.9634`, Brier `0.0797` (`[0.045, 0.121]`), ECE `0.0825`, Sensitivity `26/28`, Specificity `28/33`.
- `non_invasive_11`: ROC-AUC `0.9589` (`[0.903, 0.995]`), AP `0.9462`, Brier `0.1036` (`[0.075, 0.136]`), ECE `0.1632`, Sensitivity `24/28`, Specificity `30/33`.
- `auto route (57 full_13 / 4 non_invasive_11)`: ROC-AUC `0.9686` (`[0.927, 0.997]`), AP `0.9653`, Brier `0.0785` (`[0.045, 0.119]`), ECE `0.1018`, Sensitivity `26/28`, Specificity `29/33`. *(routing sanity check only; too few redirected rows for superiority claims)*
<!-- END:AUTO_METRICS_INTERNAL -->

<!-- BEGIN:AUTO_METRICS_EXTERNAL -->
### 2. Zero-Retraining External Evaluation & Pre-Imputation Form Coverage (`non_invasive_11`)

External hospitals (`data/external/`, identity- and format-validated before label construction via `scripts/data_validation.py`) are reported across three distinct protocols: (1) **Raw** (`? -> NaN`), (2) **Cleaned** (`chol/trestbps == 0 -> NaN`), and (3) **Form-Eligible 11/11** (complete & in-bounds before imputation, `0%` imputation):

| Cohort | Total N (Prev) | Form-Eligible 11/11 (Pos / Neg) | Cleaned ROC-AUC `[95% Boot CI]` | Cleaned ECE | Eligible 11/11 ROC-AUC | Mean Pred vs Obs (Cleaned) |
|---|---|---|---|---|---|---|
| UCI Hungarian | `294` (`36.1%`) | `94 / 294` (`67+ / 27-`) | `0.8913` (`[0.851, 0.929]`) | `0.0793` | `0.8596` (`[0.770, 0.934]`) | `0.410` vs `0.361` |
| UCI Switzerland | `123` (`93.5%`, `8-`) | `0 / 123` (`100% chol=0`) | `0.7620` (`[0.585, 0.913]`) | `0.3044` | `N/A` (empty) | `0.632` vs `0.935` |
| UCI VA Long Beach | `200` (`74.5%`) | `64 / 200` (`54+ / 10-`) | `0.7442` (`[0.658, 0.818]`) | `0.1243` | `0.6778` (`[0.458, 0.877]`) | `0.621` vs `0.745` |
| Pooled External | `617` (`60.0%`) | `158 / 617` (`121+ / 37-`) | `0.8649` (`[0.835, 0.893]`) | `0.0914` | `0.8186` (`[0.728, 0.899]`) | `0.522` vs `0.600` |

*Note:* The difference between cleaned (`0.8649`) and form-eligible (`0.8186`) pooled ROC-AUC reflects **selection bias and hospital dropout** (Switzerland `0/123` excluded completely; Hungarian drops mostly lower-risk missing-`slope` rows), not a causal effect of imputation.
<!-- END:AUTO_METRICS_EXTERNAL -->

---

## Data Attribution & Licensing

- **Dataset Citation & License:** **UCI Machine Learning Repository — Heart Disease Dataset (#45)** by **Andras Janosi, William Steinbrunn, Matthias Pfisterer, and Robert Detrano** ([DOI: 10.24432/C52P4X](https://doi.org/10.24432/C52P4X)), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
  - **Dataset modifications in this repository:** `data/processed.cleveland.data` (`303` rows, `14` raw columns with `?` missing markers) is transformed into `data/heart.csv` by converting `num in {0..4}` to binary `target = int(num > 0)` and dropping `num`. In external evaluation (`scripts/data_validation.py` and `scripts/evaluate_heart.py`), `?` is parsed as `NaN` and impossible `chol == 0` / `trestbps == 0` entries are optionally converted to `NaN` alongside a strict pre-imputation `form_eligible_11` audit.
- **Code License:** Source code in this repository is licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Font License (kept separate from code):** Bundled Vazirmatn fonts (`android_app/assets/fonts/Vazirmatn-Regular.ttf`, `Vazirmatn-Bold.ttf`) are licensed under the **SIL Open Font License 1.1** ([android_app/assets/fonts/OFL.txt](android_app/assets/fonts/OFL.txt)).

---

## Project Structure

```text
heart_risk/                Pure-Python dual-mode strict/research engine, presets & Δz logic
app.py                     Bilingual (EN / فارسی) Streamlit app powered strictly by heart_risk
scripts/
  ml_common.py             Shared dev config (PIPELINE_SPEC_CONFIG), LF hashing, ECE & content_sha256
  data_validation.py       Official UCI manifest identity checks, Cleveland reproduction & coverage
  evaluate_heart.py        Nested/fixed CV, test_61 auto route, cross-fitted calib, DCA, LOCO & external
  sync_readme_metrics.py   Generates & verifies (--check) numerical README tables from evaluation_metrics.json
  verify_project.py        Unified non-mutating (--offline / --full) Python + Flutter verifier
mobile_export/
  export_model.py          Provenance/report-guarded atomic export of model.json v2 & golden_cases.json v2
  compare_models.py        Structural + numerical model.json comparator (catches swaps/truncation)
  sync_mobile_assets.py    Stdlib asset sync & --check parity verifier for android_app/
  verify_formula.py        Exact arithmetic (<1e-12), cross-OS refit & golden-case verification
  contract_fixtures.json   Cross-platform JSON fixtures executed identically by pytest and flutter test
tests/                     Strict contract, parity, offline data validation, sync & AppTest suite
docs/                      Evaluation report, metrics JSON, translation notes & Persian guide
notebooks/                 EDA, preprocessing, benchmark notebooks & shared common.py
data/                      processed.cleveland.data & heart.csv (external UCI files in data/external/)
android_app/               Offline bilingual Flutter Android client (ir.biovanta.heartrisk, V2.0.0+3)
```
