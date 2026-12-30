# Heart Disease Risk Prediction v2 — Scientific Evaluation & External Validation Report

> **Educational / Research Scope:** This model estimates the probability of a **concurrent UCI angiographic heart-disease label (`num > 0`) at evaluation time** in referred clinical cohorts. It contains **no follow-up time horizon** for predicting incident disease years in the future, provides **no treatment recommendations**, and carries **no clinical safety or accuracy guarantee**.

## 0. Scope, Feature Availability & Evaluation Design

- **Outcome definition (cross-sectional):** Both `full_13` and `non_invasive_11` model the concurrent Cleveland binary label (`num > 0` on cardiac catheterization at workup), not prospective longitudinal incidence.
- **Predictor availability (`non_invasive_11` still uses exercise stress testing):** `non_invasive_11` omits only coronary fluoroscopy (`ca`) and thallium scintigraphy (`thal`). It **still requires exercise-stress & ECG measurements** (`thalach`, `exang`, `oldpeak`, `slope`, `restecg`), so its availability outside a stress-testing clinic depends on whether stress/ECG workup has already been performed.
- **Fit vs. Resampling vs. Hold-Out Separation:** Exported production model weights are fitted **strictly on `X_train` (`N=242`)** using hyperparameters tuned inside `X_train` (`5`-fold CV). Repeated & Nested `10×5` CV resampling protocols evaluate stability across all **`N=303`** Cleveland rows, whereas `test_61` (`N=61`) and the three external UCI cohorts are strictly evaluation-only (never used to choose `C`, thresholds, or calibrators).
- **Exact Metric Definitions:** `AP` denotes `sklearn.metrics.average_precision_score` (retained as JSON key `average_precision`, with legacy alias `pr_auc`). `10-Bin ECE` uses `10 equal-width bins over [0.0, 1.0]: bin 0 is [0.0, 0.1] inclusive; bins 1..9 are (lo, hi]; weighted average of |observed_freq - mean_pred_prob| by bin_count / N.`
- **`processed.cleveland.data` -> `data/heart.csv` Integrity:** `303` rows, `14` raw columns, `0` duplicate rows, `num` missing = `0`, `num` counts = `{'0': 164, '1': 55, '2': 36, '3': 35, '4': 13}`, exact CSV reproduction diff = `0.0e+00` (`SHA-256: e81973d3356c...`).

## 1. Training Hyperparameter Selection (Cleveland `X_train`, N=242)

Regularization strength `C` for final exported weights was selected strictly inside the stratified 80% training split (`N=242`, `random_state=42`) using 5-fold stratified CV (`ROC-AUC`) over `C in [0.01, 0.1, 1.0, 10.0]` before touching `test_61` (`N=61`):

| Mode | Input Features | Output Features | Selected `C` | 5-Fold Train CV ROC-AUC |
|---|---|---|---|---|
| Full Clinical (`full_13`) | 13 | 28 | `1.0` | `0.9025 ± 0.0144` |
| Non-Invasive (`non_invasive_11`) | 11 | 21 | `0.1` | `0.8602 ± 0.0402` |

## 2. Internal Cleveland Validation (`N=303`): Primary Nested `10×5` CV vs Fixed-`C` `10×5` CV

**Primary Internal Generalization Benchmark — Nested `10×5` Repeated Stratified CV:** Inside every one of the `50` outer training splits (`RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)`), preprocessing (`median`/`mode` imputation, scaling, one-hot encoding) and inner 5-fold `GridSearchCV` selection of `C` were refitted independently without touching the outer held-out fold.

> **Interpretation Note on 50-Fold Intervals:** Brackets `[2.5%, 97.5%]` report empirical **fold dispersion** across 50 overlapping splits on `N=303`, **not** an independent confidence interval around population performance.

### 2a. Nested `10×5` CV (Primary Internal Comparison)

| Model (Inner `C` Tuned) | Selected `C` Counts | ROC-AUC (Mean ± SD [50-fold range]) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |
|---|---|---|---|---|---|---|
| Logistic Regression (`full_13`) | `{'0.01': 0, '0.1': 28, '1.0': 22, '10.0': 0}` | 0.912 ± 0.033 [0.850, 0.968] | 0.910 ± 0.033 [0.849, 0.966] | 0.118 ± 0.022 [0.082, 0.156] | 0.119 ± 0.025 [0.079, 0.170] | 0.382 ± 0.056 [0.279, 0.485] |
| Logistic Regression (`non_invasive_11`) | `{'0.01': 1, '0.1': 32, '1.0': 17, '10.0': 0}` | 0.875 ± 0.037 [0.799, 0.940] | 0.869 ± 0.040 [0.780, 0.933] | 0.145 ± 0.021 [0.116, 0.189] | 0.120 ± 0.025 [0.077, 0.163] | 0.449 ± 0.054 [0.355, 0.556] |

### 2b. Fixed-`C` `10×5` CV Comparison (`C` Selected on `X_train` 242, Benchmark Including RF)

| Model | ROC-AUC (Mean ± SD [50-fold range]) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |
|---|---|---|---|---|---|
| Logistic Regression (`full_13`, C=1.0) | 0.914 ± 0.032 [0.847, 0.964] | 0.913 ± 0.034 [0.852, 0.966] | 0.115 ± 0.024 [0.076, 0.160] | 0.113 ± 0.022 [0.071, 0.152] | 0.373 ± 0.067 [0.260, 0.504] |
| Random Forest (`full_13`, tuned benchmark) | 0.912 ± 0.034 [0.837, 0.965] | 0.909 ± 0.037 [0.835, 0.962] | 0.123 ± 0.018 [0.097, 0.162] | 0.124 ± 0.028 [0.074, 0.181] | 0.395 ± 0.044 [0.330, 0.493] |
| Logistic Regression (`non_invasive_11`, C=0.1) | 0.879 ± 0.035 [0.815, 0.940] | 0.873 ± 0.039 [0.800, 0.933] | 0.143 ± 0.019 [0.113, 0.173] | 0.119 ± 0.023 [0.079, 0.158] | 0.444 ± 0.046 [0.367, 0.515] |

## 3. Held-Out Cleveland Test Set (`test_61`, N=61) — Uncertainty & Calibration

Evaluated once using the final models fitted strictly on `X_train` (`N=242`). Record-level percentile bootstrap (`B=2000`, `seed=42`) quantifies finite-sample uncertainty on `N=61` alongside exact Wilson 95% score CIs at the `0.50` binary cutoff.

### 3a. Discrimination & Calibration (`B=2000`, `seed=42` Bootstrap 95% CI)

| Model | Valid Resamples (AUC / Brier) | ROC-AUC [95% Boot CI] | AP (`average_precision`) [95% Boot CI] | Brier [95% Boot CI] | 10-Bin ECE | Log-Loss |
|---|---|---|---|---|---|---|
| Logistic Regression (`full_13`) | `2000` / `2000` | 0.9665 `[0.923, 0.996]` | 0.9634 `[0.910, 0.995]` | 0.0797 `[0.045, 0.121]` | 0.0825 | 0.2595 |
| Random Forest (`full_13`) | `2000` / `2000` | 0.9545 `[0.901, 0.991]` | 0.9463 `[0.873, 0.991]` | 0.1023 `[0.072, 0.136]` | 0.1042 | 0.3475 |
| Logistic Regression (`non_invasive_11`) | `2000` / `2000` | 0.9589 `[0.903, 0.995]` | 0.9462 `[0.870, 0.994]` | 0.1036 `[0.075, 0.136]` | 0.1632 | 0.3548 |

### 3b. Held-Out `test_61` Binary Threshold (`0.50`) Confusion Matrix & Wilson 95% CIs

| Model | Confusion Matrix (`TN / FP / FN / TP`) | Sensitivity (`TP/(TP+FN)`) [Wilson 95% CI] | Specificity (`TN/(TN+FP)`) [Wilson 95% CI] | PPV (`TP/(TP+FP)`) [Wilson 95% CI] | NPV (`TN/(TN+FN)`) [Wilson 95% CI] |
|---|---|---|---|---|---|
| Logistic Regression (`full_13`) | `28 / 5 / 2 / 26` | 0.929 (`26/28`) `[0.774, 0.980]` | 0.848 (`28/33`) `[0.691, 0.933]` | 0.839 (`26/31`) `[0.674, 0.929]` | 0.933 (`28/30`) `[0.787, 0.982]` |
| Random Forest (`full_13`) | `27 / 6 / 3 / 25` | 0.893 (`25/28`) `[0.728, 0.963]` | 0.818 (`27/33`) `[0.656, 0.914]` | 0.806 (`25/31`) `[0.637, 0.908]` | 0.900 (`27/30`) `[0.744, 0.965]` |
| Logistic Regression (`non_invasive_11`) | `30 / 3 / 4 / 24` | 0.857 (`24/28`) `[0.685, 0.943]` | 0.909 (`30/33`) `[0.764, 0.969]` | 0.889 (`24/27`) `[0.719, 0.961]` | 0.882 (`30/34`) `[0.734, 0.953]` |

### 3c. Held-Out `test_61` 10-Bin Reliability Table (`logreg_full_13` & `logreg_non_invasive_11`)

Bin definition: `10 equal-width bins over [0.0, 1.0]: bin 0 is [0.0, 0.1] inclusive; bins 1..9 are (lo, hi]; weighted average of |observed_freq - mean_pred_prob| by bin_count / N.`

| Prob Bin | Full-13 Count | Full-13 Mean Pred | Full-13 Obs Freq | Non-Inv Count | Non-Inv Mean Pred | Non-Inv Obs Freq |
|---|---|---|---|---|---|---|
| `0.0-0.1` | 17 | 0.041 | 0.000 | 4 | 0.086 | 0.000 |
| `0.1-0.2` | 4 | 0.148 | 0.000 | 14 | 0.150 | 0.000 |
| `0.2-0.3` | 3 | 0.237 | 0.333 | 4 | 0.255 | 0.000 |
| `0.3-0.4` | 4 | 0.339 | 0.000 | 5 | 0.371 | 0.000 |
| `0.4-0.5` | 2 | 0.462 | 0.500 | 7 | 0.443 | 0.571 |
| `0.5-0.6` | 2 | 0.520 | 0.500 | 5 | 0.577 | 0.800 |
| `0.6-0.7` | 3 | 0.664 | 0.333 | 4 | 0.625 | 0.750 |
| `0.7-0.8` | 4 | 0.731 | 0.750 | 6 | 0.742 | 0.833 |
| `0.8-0.9` | 5 | 0.844 | 0.800 | 8 | 0.842 | 1.000 |
| `0.9-1.0` | 17 | 0.959 | 1.000 | 4 | 0.922 | 1.000 |

### 3d. Held-Out `test_61` Interactive `mode="auto"` Routing Sanity Check

- **Routing Coverage & Counts:** `61/61` rows complete across core-11 fields (`0` excluded for missing core-11 — zero silent core-11 imputation). Routed paths: **`57`** -> `full_13` (`both observed: 57`), **`4`** -> `non_invasive_11` (`ca missing only: 3`, `thal missing only: 1`, `both missing: 0`).
- **Overall Routed Metrics (`N=61`):** ROC-AUC = 0.9686 `[0.927, 0.997]`, AP = 0.9653 `[0.912, 0.996]`, Brier = 0.0785 `[0.045, 0.119]`, 10-Bin ECE = `0.1018`, Log-Loss = `0.2611`, CM (`TN/FP/FN/TP`) = `29 / 4 / 2 / 26`.
- **Threshold `@0.50` Wilson Ratios:** Sensitivity = 0.929 (`26/28`) `[0.774, 0.980]`, Specificity = 0.879 (`29/33`) `[0.727, 0.952]`, PPV = 0.867 (`26/30`) `[0.703, 0.947]`, NPV = 0.935 (`29/31`) `[0.793, 0.982]`.

| Subset | N | Auto ROC-AUC / Brier | Standalone `full_13` ROC-AUC / Brier | Standalone `non_invasive_11` ROC-AUC / Brier |
|---|---|---|---|---|
| Both `ca` & `thal` observed | 57 | `0.9655` / `0.0803` | `0.9655` / `0.0803` | `0.9532` / `0.1072` |
| `ca` or `thal` missing (redirected slice) | 4 | `N/A` / `0.0533` | `N/A` / `0.0715` | `N/A` / `0.0533` |
| All core-11-complete rows | 61 | `0.9686` / `0.0785` | `0.9665` / `0.0797` | `0.9589` / `0.1036` |

> Interactive mode='auto' routing sanity check on held-out records using pipelines fit strictly on X_train (N=242), excluding any row missing core-11 fields rather than silently imputing them. Only a tiny minority lacks ca/thal (4/61 in test_61), so small differences vs standalone full_13 are sanity checks, not evidence of significant superiority.

## 4. Split-Brain Discrepancy Analysis (`RandomForest` vs `LogisticRegression`)

- On `test_61`: mean `|p_RF - p_LR| = 0.0988`, max `|p_RF - p_LR| = 0.3478`, class flips (`@0.5`) = `2/61`, risk-band flips = `12/61`.
- Across all `N=303` Cleveland patients: mean `|p_RF - p_LR| = 0.0813`, max `|p_RF - p_LR| = 0.3705`, class flips (`@0.5`) = `19/303`, risk-band flips = `49/303`.
- Canonical default patient (male, 55): `LogReg full_13 = 0.0561` vs `Random Forest = 0.1769`. Retiring `model.pkl` and routing all runtimes through `model.json` v2 eliminates this cross-platform divergence.

## 5. Mode-Imputation False-Reassurance Trap (`ca`/`thal` Missing)

In `full_13`, mode imputation fills missing `ca` with `0.0` (`coef = -1.4986`) and missing `thal` with `3.0` (`coef = -0.5402`). Their sum inside `full_13` is **`-2.0389`** (multiplying implied odds by `0.130x` when `ca=0` & `thal=3` are silently assumed; note this is the sum of category weights inside `full_13`, not a fixed constant offset between `full_13` and `non_invasive_11`).

- On the `28` positive patients in `test_61` when `ca` and `thal` are masked (`NaN`):
  - True `full_13` (observed `ca`/`thal`): recall = `0.9286` (FN = `2`), mean prob = `0.8492`
  - Naive `full_13` (mode-imputing missing `ca=0, thal=3`): recall = `0.5714` (FN = `12`), mean prob = `0.5129`
  - Safe `non_invasive_11` (auto-routed when `ca`/`thal` missing): recall = `0.8571` (FN = `4`), mean prob = `0.7141`
- Symptomatic high-risk profile (`high_risk_non_invasive` preset): naive mode-imputed `full_13` drops to **`90.1%`**, whereas auto-routed `non_invasive_11` retains **`94.5%`** (and with confirmed `ca=2, thal=7`, `full_13` gives `99.7%`).

## 6. Descriptive Associations, Collinearity & Referral Bias (Non-Causal)

> **Descriptive Non-Causal Interpretation:** Coefficients, `Δz` breakdowns, and What-If sliders describe statistical associations inside Cleveland's referred catheterization sample; changing a feature in What-If moves the **model's statistical output**, **not** a clinical intervention outcome or causal risk reduction.

- **Conditional association of `num__age` (`-0.0609` in `full_13`):** Univariately, older age correlates positively with the disease label in Cleveland (`Pearson r = +0.2231`, `p = 8.96e-05`, univariate standardized `LogReg` coef = `+0.4301`). However, age also correlates positively with `ca` (`r = +0.363`), `trestbps` (`r = +0.285`), and `oldpeak` (`r = +0.204`), and negatively with `thalach` (`r = -0.394`). When fluoroscopy (`ca`), thallium scan (`thal`), resting BP, and exercise stress markers are held constant in `N=242` training rows, the residual partial slope on age is `-0.0609` (`+0.1344` in `non_invasive_11`) — purely an artifact of multivariable conditioning, never evidence that aging is protective.
- **Descriptive slope on `cat__fbs_1.0` (`-0.1033`):** Only `45/303` Cleveland patients had `fbs > 120 mg/dl`, with nearly equal disease prevalence (`fbs=0`: `0.453`, `fbs=1`: `0.489`, Fisher `p = 0.746`), reflecting sampling noise rather than any clinical effect of blood glucose.
- **Referral-cohort chest pain (`cp=4`) association:**

| `cp` Code | Description | Cleveland N | Disease Cases | Prevalence | `full_13` coef | `non_invasive_11` coef |
|---|---|---|---|---|---|---|
| `1` | Typical angina | 23 | 7 | 0.304 | `-0.6192` | `-0.2179` |
| `2` | Atypical angina | 50 | 9 | 0.180 | `+0.1529` | `-0.1420` |
| `3` | Non-anginal pain | 86 | 18 | 0.209 | `-0.5748` | `-0.3266` |
| `4` | Asymptomatic | 144 | 105 | 0.729 | `+1.0306` | `+0.6861` |

Asymptomatic patients (`cp=4`) in this angiography cohort were selected for catheterization via abnormal non-pain findings (silent ischemia / positive stress test), elevating sample disease prevalence and model weight — an institutional ascertainment property.

## 7. Zero-Retraining External Validation (UCI Hungarian, Switzerland, VA Long Beach)

Cleveland-trained `non_invasive_11` (`C=0.1`) was applied **with zero retraining** to three external UCI hospitals across three distinct protocols: (1) **Raw** (`? -> NaN`, Cleveland median/mode imputed), (2) **Cleaned** (`chol/trestbps == 0 -> NaN`, imputed), and (3) **Form-Eligible 11/11** (all 11 required features observed & within form bounds pre-imputation, `0%` imputation).

### 7a. Cohort Profiles, Missingness & Pre-Imputation Form-Eligible Coverage

| Cohort | Total N (Pos / Neg / Prev) | Complete 11/11 | Form-Eligible 11/11 (Pos / Neg / Prev) | Excl: Missing-11 Only | Excl: Bounds/Cat Only | Excl: Both | `chol == 0` | `trestbps == 0` |
|---|---|---|---|---|---|---|---|---|
| UCI Hungarian | 294 (106+ / 188- / 0.361) | 95 (32.3%) | 94/294 (32.0% · 67+ / 27- · 0.713) | 198 | 1 | 1 | 0 (0.0%) | 0 (0.0%) |
| UCI Switzerland | 123 (115+ / 8- / 0.935) | 0 (0.0%) | 0/123 (0.0% · 0+ / 0- · N/A) | 112 | 0 | 11 | 123 (100.0%) | 0 (0.0%) |
| UCI VA Long Beach | 200 (149+ / 51- / 0.745) | 64 (32.0%) | 64/200 (32.0% · 54+ / 10- · 0.844) | 135 | 0 | 1 | 49 (24.5%) | 1 (0.5%) |
| Pooled External | 617 (370+ / 247- / 0.600) | 159 (25.8%) | 158/617 (25.6% · 121+ / 37- · 0.766) | 445 | 1 | 13 | 172 (27.9%) | 1 (0.2%) |

### 7b. Feature Imputation Rates Under Each External Evaluation Variant

| Cohort | Variant | `trestbps` imp | `chol` imp | `fbs` imp | `restecg` imp | `thalach` imp | `exang` imp | `oldpeak` imp | `slope` imp |
|---|---|---|---|---|---|---|---|---|---|
| UCI Hungarian | Raw | 0.3% | 7.8% | 2.7% | 0.3% | 0.3% | 0.3% | 0.0% | 64.6% |
| UCI Hungarian | Cleaned (`0->NaN`) | 0.3% | 7.8% | 2.7% | 0.3% | 0.3% | 0.3% | 0.0% | 64.6% |
| UCI Hungarian | Form-Eligible (11/11) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| UCI Switzerland | Raw | 1.6% | 0.0% | 61.0% | 0.8% | 0.8% | 0.8% | 4.9% | 13.8% |
| UCI Switzerland | Cleaned (`0->NaN`) | 1.6% | 100.0% | 61.0% | 0.8% | 0.8% | 0.8% | 4.9% | 13.8% |
| UCI Switzerland | Form-Eligible (11/11) | N/A (empty) | N/A (empty) | N/A (empty) | N/A (empty) | N/A (empty) | N/A (empty) | N/A (empty) | N/A (empty) |
| UCI VA Long Beach | Raw | 28.0% | 3.5% | 3.5% | 0.0% | 26.5% | 26.5% | 28.0% | 51.0% |
| UCI VA Long Beach | Cleaned (`0->NaN`) | 28.5% | 28.0% | 3.5% | 0.0% | 26.5% | 26.5% | 28.0% | 51.0% |
| UCI VA Long Beach | Form-Eligible (11/11) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Pooled External | Raw | 9.6% | 4.9% | 14.6% | 0.3% | 8.9% | 8.9% | 10.0% | 50.1% |
| Pooled External | Cleaned (`0->NaN`) | 9.7% | 32.7% | 14.6% | 0.3% | 8.9% | 8.9% | 10.0% | 50.1% |
| Pooled External | Form-Eligible (11/11) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### 7c. Zero-Retraining Discrimination & Calibration (`non_invasive_11`, `B=2000`, `seed=42`)

| Cohort | Variant | N (Pos/Neg) | Valid Boot (AUC / Brier) | ROC-AUC [95% Boot CI] | AP [95% Boot CI] | Brier [95% Boot CI] | 10-Bin ECE | Log-Loss | Mean Pred vs True Prev |
|---|---|---|---|---|---|---|---|---|---|
| UCI Hungarian | Raw (`?` -> NaN) | 294 (106+ / 188-) | `2000` / `2000` | 0.8913 `[0.851, 0.929]` | 0.8531 `[0.791, 0.909]` | 0.1259 `[0.107, 0.145]` | 0.0793 | 0.4074 | 0.410 vs 0.361 |
| UCI Hungarian | Cleaned (`chol/trestbps=0` -> NaN) | 294 (106+ / 188-) | `2000` / `2000` | 0.8913 `[0.851, 0.929]` | 0.8531 `[0.791, 0.909]` | 0.1259 `[0.107, 0.145]` | 0.0793 | 0.4074 | 0.410 vs 0.361 |
| UCI Hungarian | Form-Eligible (11/11 valid) | 94 (67+ / 27-) | `2000` / `2000` | 0.8596 `[0.770, 0.934]` | 0.9323 `[0.866, 0.978]` | 0.1344 `[0.099, 0.176]` | 0.0478 | 0.4253 | 0.686 vs 0.713 |
| UCI Switzerland | Raw (`?` -> NaN) | 123 (115+ / 8-) | `2000` / `2000` | 0.7620 `[0.585, 0.913]` | 0.9790 `[0.954, 0.996]` | 0.2711 `[0.233, 0.310]` | 0.4347 | 0.7573 | 0.500 vs 0.935 |
| UCI Switzerland | Cleaned (`chol/trestbps=0` -> NaN) | 123 (115+ / 8-) | `2000` / `2000` | 0.7620 `[0.585, 0.913]` | 0.9790 `[0.954, 0.996]` | 0.1708 `[0.140, 0.203]` | 0.3044 | 0.5131 | 0.632 vs 0.935 |
| UCI Switzerland | Form-Eligible (11/11 valid) | 0 (0+ / 0-) | `0` / `0` | N/A | N/A | N/A | N/A | N/A | N/A (empty subset) |
| UCI VA Long Beach | Raw (`?` -> NaN) | 200 (149+ / 51-) | `2000` / `2000` | 0.7284 `[0.647, 0.804]` | 0.8764 `[0.815, 0.928]` | 0.1996 `[0.172, 0.228]` | 0.1585 | 0.5832 | 0.586 vs 0.745 |
| UCI VA Long Beach | Cleaned (`chol/trestbps=0` -> NaN) | 200 (149+ / 51-) | `2000` / `2000` | 0.7442 `[0.658, 0.818]` | 0.8813 `[0.819, 0.932]` | 0.1836 `[0.159, 0.210]` | 0.1243 | 0.5446 | 0.621 vs 0.745 |
| UCI VA Long Beach | Form-Eligible (11/11 valid) | 64 (54+ / 10-) | `2000` / `2000` | 0.6778 `[0.458, 0.877]` | 0.9087 `[0.813, 0.981]` | 0.1169 `[0.069, 0.171]` | 0.0468 | 0.3939 | 0.810 vs 0.844 |
| Pooled External | Raw (`?` -> NaN) | 617 (370+ / 247-) | `2000` / `2000` | 0.8302 `[0.797, 0.862]` | 0.8717 `[0.836, 0.904]` | 0.1787 `[0.163, 0.194]` | 0.1145 | 0.5341 | 0.485 vs 0.600 |
| Pooled External | Cleaned (`chol/trestbps=0` -> NaN) | 617 (370+ / 247-) | `2000` / `2000` | 0.8649 `[0.835, 0.893]` | 0.8947 `[0.862, 0.924]` | 0.1536 `[0.139, 0.168]` | 0.0914 | 0.4729 | 0.522 vs 0.600 |
| Pooled External | Form-Eligible (11/11 valid) | 158 (121+ / 37-) | `2000` / `2000` | 0.8186 `[0.728, 0.899]` | 0.9228 `[0.867, 0.968]` | 0.1273 `[0.098, 0.159]` | 0.0473 | 0.4126 | 0.736 vs 0.766 |

### 7d. External `@0.50` Classification Ratios & Wilson 95% CIs

| Cohort | Variant | TN / FP / FN / TP | Sensitivity (`TP/(TP+FN)`) [Wilson CI] | Specificity (`TN/(TN+FP)`) [Wilson CI] | PPV [Wilson CI] | NPV [Wilson CI] |
|---|---|---|---|---|---|---|
| UCI Hungarian | Raw | `168 / 20 / 27 / 79` | 0.745 (`79/106`) `[0.655, 0.819]` | 0.894 (`168/188`) `[0.841, 0.930]` | 0.798 (`79/99`) `[0.708, 0.865]` | 0.862 (`168/195`) `[0.806, 0.903]` |
| UCI Hungarian | Cleaned | `168 / 20 / 27 / 79` | 0.745 (`79/106`) `[0.655, 0.819]` | 0.894 (`168/188`) `[0.841, 0.930]` | 0.798 (`79/99`) `[0.708, 0.865]` | 0.862 (`168/195`) `[0.806, 0.903]` |
| UCI Hungarian | Form-Eligible (11/11) | `16 / 11 / 7 / 60` | 0.896 (`60/67`) `[0.800, 0.948]` | 0.593 (`16/27`) `[0.407, 0.755]` | 0.845 (`60/71`) `[0.743, 0.911]` | 0.696 (`16/23`) `[0.491, 0.844]` |
| UCI Switzerland | Raw | `7 / 1 / 50 / 65` | 0.565 (`65/115`) `[0.474, 0.652]` | 0.875 (`7/8`) `[0.529, 0.978]` | 0.985 (`65/66`) `[0.919, 0.997]` | 0.123 (`7/57`) `[0.061, 0.232]` |
| UCI Switzerland | Cleaned | `5 / 3 / 28 / 87` | 0.757 (`87/115`) `[0.671, 0.826]` | 0.625 (`5/8`) `[0.306, 0.863]` | 0.967 (`87/90`) `[0.907, 0.989]` | 0.152 (`5/33`) `[0.067, 0.309]` |
| UCI Switzerland | Form-Eligible (11/11) | N/A | N/A (`0/0`) | N/A (`0/0`) | N/A (`0/0`) | N/A (`0/0`) |
| UCI VA Long Beach | Raw | `33 / 18 / 41 / 108` | 0.725 (`108/149`) `[0.648, 0.790]` | 0.647 (`33/51`) `[0.510, 0.764]` | 0.857 (`108/126`) `[0.785, 0.908]` | 0.446 (`33/74`) `[0.338, 0.559]` |
| UCI VA Long Beach | Cleaned | `31 / 20 / 28 / 121` | 0.812 (`121/149`) `[0.742, 0.867]` | 0.608 (`31/51`) `[0.471, 0.730]` | 0.858 (`121/141`) `[0.791, 0.906]` | 0.525 (`31/59`) `[0.400, 0.647]` |
| UCI VA Long Beach | Form-Eligible (11/11) | `2 / 8 / 1 / 53` | 0.981 (`53/54`) `[0.902, 0.997]` | 0.200 (`2/10`) `[0.057, 0.510]` | 0.869 (`53/61`) `[0.762, 0.932]` | 0.667 (`2/3`) `[0.208, 0.939]` |
| Pooled External | Raw | `208 / 39 / 118 / 252` | 0.681 (`252/370`) `[0.632, 0.727]` | 0.842 (`208/247`) `[0.791, 0.882]` | 0.866 (`252/291`) `[0.822, 0.900]` | 0.638 (`208/326`) `[0.585, 0.688]` |
| Pooled External | Cleaned | `204 / 43 / 83 / 287` | 0.776 (`287/370`) `[0.730, 0.815]` | 0.826 (`204/247`) `[0.774, 0.868]` | 0.870 (`287/330`) `[0.829, 0.902]` | 0.711 (`204/287`) `[0.656, 0.760]` |
| Pooled External | Form-Eligible (11/11) | `18 / 19 / 8 / 113` | 0.934 (`113/121`) `[0.875, 0.966]` | 0.486 (`18/37`) `[0.334, 0.641]` | 0.856 (`113/132`) `[0.786, 0.906]` | 0.692 (`18/26`) `[0.500, 0.835]` |

### 7e. Interpretation of Switzerland Gap, Data Scarcity, Pooling Limits & Selection Bias

- **Calibration vs. Ranking Discrimination in Switzerland (`N=123`, `115+ / 8-`):** In Switzerland, ranking discrimination (`ROC-AUC = 0.7620`, wide bootstrap CI due to having only **`8` negative patients**) is distinct from probability calibration: the uncalibrated mean model output is **`63.2%`** whereas the observed positive label share is **`93.5%`** (a gap exceeding 30 percentage points). Zero rows (`0/123`) qualify under `form_eligible_11` because `100%` record `chol = 0` (`-> NaN`), and `11` rows also carry negative `oldpeak`. Candidate contributors include severe referral base-rate shift (`93.5%` vs Cleveland `45.9%`), `100%` cholesterol missingness/imputation, potential site-specific measurement/coding differences, and applying Cleveland's prior intercept without local recalibration — **these observational findings do not isolate a single causal factor without targeted sensitivity experiments**.
- **Small Negative-Class Sizes & Scarcity:** Small negative counts (`8` in Switzerland, `10` in VA `form_eligible_11`, `27` in Hungarian `form_eligible_11`, and empty `0/123` in Switzerland eligible) inflate confidence-interval widths on Specificity, NPV, and bootstrap ROC-AUC. Undefined cells (`0/0` or single-class/empty slices) are reported explicitly as `N/A`.
- **Non-Causality of Coverage/Variant Differences & Pooling Limits:** Pooling three heterogeneous referral centers (`36.1%` Hungarian, `93.5%` Switzerland, `74.5%` VA) can artificially raise pooled ROC-AUC (`0.8649` cleaned vs `0.8913` / `0.7620` / `0.7442`) via between-hospital prevalence separation. Likewise, restricting to `158/617` form-eligible rows shifts pooled ROC-AUC from `0.8649` to `0.8186` due to **differential hospital dropout and case-mix selection** (Switzerland drops out `0/123`; Hungarian loses mostly lower-risk missing-`slope` rows), **not** as a causal measure of imputation efficacy.

## 8. Calibration Slope, CITL & Intercept Recalibration Diagnostics

Decomposes probability miscalibration into **calibration slope**, **Calibration-in-the-Large (`CITL`, slope=1 intercept shift)**, and **analytic prior-odds intercept adjustment** (`delta_logit = log((p_target/(1-p_target)) / (p_train/(1-p_train)))`). Intercept shifts preserve rank-ordering (`ROC-AUC` unchanged); unchanged ranking never proves a single causal mechanism behind calibration drift.

### 8a. In-Sample Descriptive Decomposition (Labels Used In-Sample; NOT Independent Validation)

> **In-Sample Descriptive Warning:** Parameters below (`delta_logit_prior_odds`, `CITL alpha`) use target outcome labels from the **same cohort** and evaluate on that same sample. For example, Switzerland's descriptive ECE drop (`0.3044 -> 0.0286`) under prior-odds shift is **not** independent out-of-sample recalibration validation.

| Slice | Type | N (Prev) | Mean Pred | Slope | CITL alpha | Uncal ECE -> Prior-Odds ECE -> CITL ECE | Uncal Brier -> Prior-Odds Brier | Residual CITL after Prior Shift |
|---|---|---|---|---|---|---|---|---|
| Cleveland `test_61` (`full_13`) | `in_sample_descriptive` | 61 (`45.9%`) | `0.504` | `1.507` | `-0.435` | `0.0825` -> `0.0825` -> `0.0735` | `0.0797` -> `0.0798` | `-0.437` |
| Cleveland `test_61` (`non_invasive_11`) | `in_sample_descriptive` | 61 (`45.9%`) | `0.470` | `2.507` | `-0.065` | `0.1632` -> `0.1632` -> `0.1659` | `0.1036` -> `0.1036` | `-0.067` |
| Hungarian (Cleaned) | `in_sample_descriptive` | 294 (`36.1%`) | `0.410` | `1.389` | `-0.315` | `0.0793` -> `0.0557` -> `0.0604` | `0.1259` -> `0.1234` | `+0.092` |
| Hungarian (Eligible 11/11) | `in_sample_descriptive` | 94 (`71.3%`) | `0.686` | `1.270` | `+0.172` | `0.0478` -> `0.1181` -> `0.0660` | `0.1344` -> `0.1585` | `-0.903` |
| Switzerland (Cleaned) | `in_sample_descriptive` | 123 (`93.5%`) | `0.632` | `0.989` | `+2.501` | `0.3044` -> `0.0286` -> `0.0344` | `0.1708` -> `0.0545` | `-0.330` |
| Switzerland (Eligible 11/11) | `in_sample_descriptive` | 0 (`N/A`) | N/A | N/A | N/A | N/A (Empty cohort (n == 0).) | N/A | N/A |
| VA Long Beach (Cleaned) | `in_sample_descriptive` | 200 (`74.5%`) | `0.621` | `0.828` | `+0.727` | `0.1243` -> `0.0720` -> `0.0812` | `0.1836` -> `0.1679` | `-0.511` |
| VA Long Beach (Eligible 11/11) | `in_sample_descriptive` | 64 (`84.4%`) | `0.810` | `1.027` | `+0.265` | `0.0468` -> `0.1155` -> `0.0712` | `0.1169` -> `0.1351` | `-1.587` |
| Pooled External (Cleaned) | `in_sample_descriptive` | 617 (`60.0%`) | `0.522` | `1.296` | `+0.449` | `0.0914` -> `0.0487` -> `0.0590` | `0.1536` -> `0.1468` | `-0.121` |
| Pooled External (Eligible 11/11) | `in_sample_descriptive` | 158 (`76.6%`) | `0.736` | `1.202` | `+0.205` | `0.0473` -> `0.1246` -> `0.0528` | `0.1273` -> `0.1532` | `-1.146` |

### 8b. Within-Center Stratified Cross-Fitted Recalibration (Base Model Fixed; Never Exported to `model.json`)

> **Within-Center Out-of-Fold Protocol:** Holding Cleveland's fitted weights completely fixed, each center is split via stratified `k`-fold CV (`k = min(5, n_pos, n_neg)`). Prior-odds and CITL intercepts are estimated strictly inside training folds and evaluated out-of-fold on the held-out subset. This measures overfitting of the intercept shift within a cohort, **is not independent validation on an unseen hospital**, and **zero recalibration parameters are transferred to app models**.

| Slice | Type (Folds) | N (Prev) | Mean Prior Shift | Uncal ECE -> CV Prior ECE -> CV CITL ECE | Uncal Brier -> CV Prior Brier -> CV CITL Brier |
|---|---|---|---|---|---|
| Cleveland `test_61` (`full_13`) | `within_center_cross_fitted` (`k=5`) | 61 (`45.9%`) | `+0.001` | `0.0825` -> `0.0806` -> `0.0701` | `0.0797` -> `0.0805` -> `0.0777` |
| Cleveland `test_61` (`non_invasive_11`) | `within_center_cross_fitted` (`k=5`) | 61 (`45.9%`) | `+0.001` | `0.1632` -> `0.1634` -> `0.1665` | `0.1036` -> `0.1040` -> `0.1052` |
| Hungarian (Cleaned) | `within_center_cross_fitted` (`k=5`) | 294 (`36.1%`) | `-0.407` | `0.0793` -> `0.0558` -> `0.0575` | `0.1259` -> `0.1234` -> `0.1232` |
| Switzerland (Cleaned) | `within_center_cross_fitted` (`k=5`) | 123 (`93.5%`) | `+2.834` | `0.3044` -> `0.0333` -> `0.0403` | `0.1708` -> `0.0547` -> `0.0548` |
| VA Long Beach (Cleaned) | `within_center_cross_fitted` (`k=5`) | 200 (`74.5%`) | `+1.238` | `0.1243` -> `0.0720` -> `0.0639` | `0.1836` -> `0.1680` -> `0.1639` |
| Pooled External (Cleaned) | `within_center_cross_fitted` (`k=5`) | 617 (`60.0%`) | `+0.570` | `0.0914` -> `0.0506` -> `0.0588` | `0.1536` -> `0.1469` -> `0.1464` |

## 9. Multi-Threshold Operating Ratios & Decision Curve Net Benefit

Reports operating characteristics with Wilson 95% score CIs and Decision Curve Analysis **Net Benefit** (`TP/N - (FP/N) * (p_t / (1 - p_t))`) across exploratory cutoffs `{0.20, 0.35, 0.50, 0.65}` (educational benchmarking only; **none of these cutoffs is a clinical treatment recommendation**).

| Cohort / Model | Cutoff | Sens (k/n) | Spec (k/n) | PPV | NPV | NB Model | NB Treat-All | NB vs Best Default |
|---|---|---|---|---|---|---|---|---|
| Cleveland `test_61` (`full_13`) | `0.20` | 1.000 (`28/28`) | 0.636 (`21/33`) | 0.700 | 1.000 | `+0.410` | `+0.324` | `+0.086` |
| Cleveland `test_61` (`full_13`) | `0.35` | 0.964 (`27/28`) | 0.818 (`27/33`) | 0.818 | 0.964 | `+0.390` | `+0.168` | `+0.222` |
| Cleveland `test_61` (`full_13`) | `0.50` | 0.929 (`26/28`) | 0.848 (`28/33`) | 0.839 | 0.933 | `+0.344` | `-0.082` | `+0.344` |
| Cleveland `test_61` (`full_13`) | `0.65` | 0.893 (`25/28`) | 0.909 (`30/33`) | 0.893 | 0.909 | `+0.319` | `-0.546` | `+0.319` |
| Cleveland `test_61` (`non_invasive_11`) | `0.20` | 1.000 (`28/28`) | 0.545 (`18/33`) | 0.651 | 1.000 | `+0.398` | `+0.324` | `+0.074` |
| Cleveland `test_61` (`non_invasive_11`) | `0.35` | 1.000 (`28/28`) | 0.667 (`22/33`) | 0.718 | 1.000 | `+0.362` | `+0.168` | `+0.194` |
| Cleveland `test_61` (`non_invasive_11`) | `0.50` | 0.857 (`24/28`) | 0.909 (`30/33`) | 0.889 | 0.882 | `+0.344` | `-0.082` | `+0.344` |
| Cleveland `test_61` (`non_invasive_11`) | `0.65` | 0.643 (`18/28`) | 0.970 (`32/33`) | 0.947 | 0.762 | `+0.265` | `-0.546` | `+0.265` |
| Hungarian (Cleaned) | `0.20` | 0.943 (`100/106`) | 0.479 (`90/188`) | 0.505 | 0.938 | `+0.257` | `+0.201` | `+0.056` |
| Hungarian (Cleaned) | `0.35` | 0.849 (`90/106`) | 0.745 (`140/188`) | 0.652 | 0.897 | `+0.218` | `+0.016` | `+0.202` |
| Hungarian (Cleaned) | `0.50` | 0.745 (`79/106`) | 0.894 (`168/188`) | 0.798 | 0.862 | `+0.201` | `-0.279` | `+0.201` |
| Hungarian (Cleaned) | `0.65` | 0.642 (`68/106`) | 0.936 (`176/188`) | 0.850 | 0.822 | `+0.155` | `-0.827` | `+0.155` |
| Switzerland (Cleaned) | `0.20` | 0.991 (`114/115`) | 0.250 (`2/8`) | 0.950 | 0.667 | `+0.915` | `+0.919` | `-0.004` |
| Switzerland (Cleaned) | `0.35` | 0.887 (`102/115`) | 0.375 (`3/8`) | 0.953 | 0.188 | `+0.807` | `+0.900` | `-0.093` |
| Switzerland (Cleaned) | `0.50` | 0.757 (`87/115`) | 0.625 (`5/8`) | 0.967 | 0.152 | `+0.683` | `+0.870` | `-0.187` |
| Switzerland (Cleaned) | `0.65` | 0.574 (`66/115`) | 0.750 (`6/8`) | 0.971 | 0.109 | `+0.506` | `+0.814` | `-0.308` |
| VA Long Beach (Cleaned) | `0.20` | 0.987 (`147/149`) | 0.078 (`4/51`) | 0.758 | 0.667 | `+0.676` | `+0.681` | `-0.005` |
| VA Long Beach (Cleaned) | `0.35` | 0.872 (`130/149`) | 0.392 (`20/51`) | 0.807 | 0.513 | `+0.567` | `+0.608` | `-0.041` |
| VA Long Beach (Cleaned) | `0.50` | 0.812 (`121/149`) | 0.608 (`31/51`) | 0.858 | 0.525 | `+0.505` | `+0.490` | `+0.015` |
| VA Long Beach (Cleaned) | `0.65` | 0.544 (`81/149`) | 0.725 (`37/51`) | 0.853 | 0.352 | `+0.275` | `+0.271` | `+0.004` |

> **High-Prevalence Utility Failure in Switzerland (Cleaned, `93.5%` positive):** Across all four exploratory cutoffs, uncalibrated `non_invasive_11` scores **below Treat-All** (`NB vs Best Default`: `0.20: -0.0041`, `0.35: -0.0926`, `0.50: -0.1870`, `0.65: -0.3078`). At this extreme base-rate shift, the uncalibrated model harms net clinical utility compared with treating all patients.

## 10. Leave-One-Center-Out Cross-Validation (`LOCO-CV`, 4 UCI Hospitals)

Each iteration trains `non_invasive_11` (cleaned `chol/trestbps=0 -> NaN`, inner 5-fold CV `C` selection on 3 training hospitals with zero target leakage) and evaluates on the held-out 4th center:

| Held-Out Center | Train N (Prev) | Selected `C` | Held-Out N (Prev) | ROC-AUC `[95% Boot CI]` | Brier | 10-Bin ECE | Slope / CITL |
|---|---|---|---|---|---|---|---|
| `cleveland` | 617 (`60.0%`) | `0.1` | 303 (`45.9%`) | 0.8683 `[0.827, 0.907]` | 0.1587 | 0.0960 | `1.250 / -0.548` |
| `hungarian` | 626 (`64.4%`) | `0.1` | 294 (`36.1%`) | 0.8924 `[0.853, 0.930]` | 0.1644 | 0.1824 | `1.301 / -1.150` |
| `switzerland` | 797 (`49.4%`) | `0.1` | 123 (`93.5%`) | 0.7446 `[0.524, 0.945]` | 0.1973 | 0.3288 | `0.858 / +2.785` |
| `va` | 720 (`50.0%`) | `0.1` | 200 (`74.5%`) | 0.7510 `[0.662, 0.824]` | 0.1630 | 0.0835 | `0.726 / +0.185` |

Summary across 4 held-out centers: mean `ROC-AUC = 0.8141 ± 0.0669` (range `[0.7446, 0.8924]`), mean `Brier = 0.1708`, mean `ECE = 0.1727` (Held-out centers span wide baseline prevalence and small minority counts (e.g. Switzerland has only 8 negative patients); cross-center averages summarize dispersion rather than a homogeneous population.).

## 11. Imputation Strategy Sensitivity (Offline Benchmark Only)

Cleveland has missingness only in ca/thal (4 and 2 rows); numeric vitals/labs are complete in Cleveland but heavily missing after zero-cleaning in external hospitals (chol=0: 100% Switzerland, 24.5% VA) and in multi-center LOCO-CV. These offline experiments do not replace the deployed linear model in `model.json`.

| Context | Strategy | ROC-AUC | Brier | ECE |
|---|---|---|---|---|
| Cleveland Nested `10×5` (`full_13`) | Simple Median/Mode (production baseline) | `0.9121 ± 0.0327` | `0.1177` | `0.1191` |
| Cleveland Nested `10×5` (`full_13`) | Simple Median/Mode + Missingness Indicator | `0.9117 ± 0.0318` | `0.1184` | `0.1162` |
| Cleveland Nested `10×5` (`non_invasive_11`) | Simple Median/Mode (production baseline) (0/303 missing) | `0.8750 ± 0.0374` | `0.1452` | `0.1202` |
| External `hungarian` (fit Cleveland 242) | Simple Median/Mode (production baseline) (`C=0.1`) | `0.8913` | `0.1259` | `0.0793` |
| External `switzerland` (fit Cleveland 242) | Simple Median/Mode (production baseline) (`C=0.1`) | `0.7620` | `0.1708` | `0.3044` |
| External `va` (fit Cleveland 242) | Simple Median/Mode (production baseline) (`C=0.1`) | `0.7442` | `0.1836` | `0.1243` |
| External `pooled_external` (fit Cleveland 242) | Simple Median/Mode (production baseline) (`C=0.1`) | `0.8649` | `0.1536` | `0.0914` |
| External `hungarian` (fit Cleveland 242) | Simple Median/Mode + Missingness Indicator (`C=0.1`) | `0.8913` | `0.1259` | `0.0793` |
| External `switzerland` (fit Cleveland 242) | Simple Median/Mode + Missingness Indicator (`C=0.1`) | `0.7620` | `0.1708` | `0.3044` |
| External `va` (fit Cleveland 242) | Simple Median/Mode + Missingness Indicator (`C=0.1`) | `0.7442` | `0.1836` | `0.1243` |
| External `pooled_external` (fit Cleveland 242) | Simple Median/Mode + Missingness Indicator (`C=0.1`) | `0.8649` | `0.1536` | `0.0914` |
| External `hungarian` (fit Cleveland 242) | IterativeImputer (numeric vitals) + Mode Categorical (`C=0.1`) | `0.8914` | `0.1259` | `0.0792` |
| External `switzerland` (fit Cleveland 242) | IterativeImputer (numeric vitals) + Mode Categorical (`C=0.1`) | `0.7598` | `0.1694` | `0.3002` |
| External `va` (fit Cleveland 242) | IterativeImputer (numeric vitals) + Mode Categorical (`C=0.1`) | `0.7475` | `0.1763` | `0.1084` |
| External `pooled_external` (fit Cleveland 242) | IterativeImputer (numeric vitals) + Mode Categorical (`C=0.1`) | `0.8671` | `0.1509` | `0.0808` |
| 4-Center `LOCO-CV` Mean | Simple Median/Mode (production baseline) | `0.8141` | `0.1708` | `0.1727` |
| 4-Center `LOCO-CV` Mean | Simple Median/Mode + Missingness Indicator | `0.8121` | `0.1566` | `0.1453` |
| 4-Center `LOCO-CV` Mean | IterativeImputer (numeric vitals) + Mode Categorical | `0.8175` | `0.1704` | `0.1674` |

## 12. Interpretable Model Complexity Benchmark (Nested `10×5` CV, N=303; Offline Research Only)

Compares exported linear `LogisticRegression` (L2) against smooth quadratic splines (`SplineTransformer`) and sparse/elastic-net (`ElasticNet` via `saga`) inside the identical 50 outer splits (separate from the production linear `model.json` deployment):

| Mode | Model | Conv Warnings | ROC-AUC (Mean ± SD [50-fold range]) | AP | Brier | 10-Bin ECE |
|---|---|---|---|---|---|---|
| `full_13` | Exported L2 Linear LogReg | `0` | 0.912 ± 0.033 [0.850, 0.968] | 0.910 ± 0.033 [0.849, 0.966] | 0.118 ± 0.022 [0.082, 0.156] | 0.119 ± 0.025 [0.079, 0.170] |
| `full_13` | Quadratic Spline LogReg | `0` | 0.917 ± 0.032 [0.856, 0.967] | 0.915 ± 0.034 [0.848, 0.966] | 0.134 ± 0.028 [0.095, 0.181] | 0.155 ± 0.048 [0.087, 0.249] |
| `full_13` | ElasticNet LogReg (`saga`) | `0` | 0.912 ± 0.033 [0.852, 0.968] | 0.910 ± 0.032 [0.853, 0.966] | 0.118 ± 0.022 [0.082, 0.160] | 0.114 ± 0.023 [0.076, 0.152] |
| `non_invasive_11` | Exported L2 Linear LogReg | `0` | 0.875 ± 0.037 [0.799, 0.940] | 0.869 ± 0.040 [0.780, 0.933] | 0.145 ± 0.021 [0.116, 0.189] | 0.120 ± 0.025 [0.077, 0.163] |
| `non_invasive_11` | Quadratic Spline LogReg | `0` | 0.874 ± 0.044 [0.791, 0.942] | 0.863 ± 0.047 [0.764, 0.941] | 0.158 ± 0.026 [0.118, 0.203] | 0.136 ± 0.043 [0.072, 0.227] |
| `non_invasive_11` | ElasticNet LogReg (`saga`) | `0` | 0.876 ± 0.038 [0.799, 0.938] | 0.869 ± 0.040 [0.778, 0.937] | 0.144 ± 0.022 [0.107, 0.186] | 0.115 ± 0.030 [0.062, 0.168] |
