# mobile_export — Dual-Mode Plain-Formula Export (`v2`)

This folder exports the project's **two Logistic Regression models** into a single self-contained arithmetic specification (`model.json`, schema `heart-risk-linear-formula/2`) so Python web (`heart_risk/`) and offline Android (`android_app/`) runtimes execute identical predictions without `scikit-learn`, `numpy`, or `.pkl` files.

---

## 1. Dual-Mode Specification (`schema_version: 2`)

1. **`models.full_13`** (`C = 1.0`, `13` input features -> `28` encoded features):
   Uses all `5` numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`) and `8` categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`).
2. **`models.non_invasive_11`** (`C = 0.1`, `11` input features -> `21` encoded features):
   Uses the `5` numeric features and `6` categorical features (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`), excluding `ca` and `thal`. Note that `non_invasive_11` still uses exercise stress-test & ECG predictors (`thalach`, `exang`, `oldpeak`, `slope`, `restecg`).

### Clinical Auto-Routing & Strict vs. Research Contracts
- **Strict interactive inference (`predict`):** Rejects empty `{}` payloads, missing/`null` core-11 fields, unknown keys, out-of-bounds numbers, invalid category codes, and `validate=False`. When `ca` or `thal` is marked Unknown (`null`), `mode="auto"` routes safely to **`non_invasive_11`** instead of assuming `ca=0` (`-1.4986`) and `thal=3` (`-0.5402`) inside `full_13` (`-2.0389` combined `full_13` mode-category sum).
- **Research / parity inference (`predict_research` / `predictResearch`):** Explicitly opts in to median/mode imputation (`train_median` / `train_mode`) and zeroing unseen one-hot blocks for reproducing `sklearn` benchmarks and the `27` golden vectors.

---

## 2. Exact Inference & Additive Explainability (`Δz`)

```text
1. NUMERIC (in numeric_cols order):
      val = raw (strict)  or  numeric[col].median if missing (research)
      x = (val - numeric[col].mean) / numeric[col].scale
      delta_z[col] = coef[offset] * x

2. CATEGORICAL (in categorical_cols order):
      val = raw (strict)  or  categorical[col].mode if missing (research)
      match val == categorical[col].categories[j] -> delta_z[col] = coef[offset + j]
      (unseen category matches nothing -> delta_z[col] = 0.0 in research path)

3. z    = intercept + sum(delta_z.values())
4. prob = sigmoid(z)   # two-branch stable exp(-z) for z >= 0, exp(z)/(1+exp(z)) for z < 0
```

At model load time, both Python (`heart_risk/engine.py`) and Dart (`android_app/lib/heart_model.dart`) validate `schema_version`, mandatory `risk_bands` (`0 < low_max < moderate_max < 1`), unique disjoint feature sets, finite `scale > 0`, `mode` membership in `categories`, finite `coef`/`intercept`, and exact positional equality of `output_features`.

---

## 3. Files, Provenance Lock & Sync Workflow

| File | Purpose |
|---|---|
| `export_model.py` | Uses `scripts/ml_common.py` (`PIPELINE_SPEC_CONFIG`, pipelines, ECE, extractor, `content_sha256`), strictly validates `docs/evaluation_metrics.json` **provenance** (LF-normalized `heart_csv_sha256`, `config_fingerprint`, `sklearn_version`, `best_c_map`, `model_evaluated`, official `external_cohorts`) and metrics consistency, and atomically writes `model.json` v2 & `golden_cases.json` v2 (`tolerance: 1e-12`) |
| `compare_models.py` | Structural-first (modes, feature order/swap, preprocessing stats, category codes, `coef` length, `risk_bands`) and numerical (`< 1e-5` refit / `< 1e-12` exact) comparator for two `model.json` v2 files |
| `sync_mobile_assets.py` | Pure-stdlib script copying `model.json` -> `android_app/assets/model.json` & `golden_cases.json` -> `android_app/test/golden_cases.json`; `--check` verifies byte-identity cleanly for CI |
| `verify_formula.py` | Verifies exact in-memory arithmetic parity (`< 1e-12`), cross-OS refit (`< 1e-5`, `303/303` @0.5), and `27/27` golden vectors (`tolerance: 1e-12`) via `predict_research` |
| `model.json` | Single-source-of-truth schema `heart-risk-linear-formula/2` (`full_13` & `non_invasive_11`, `scikit-learn==1.6.1`, nested/external validation metadata) |
| `golden_cases.json` | Schema `heart-risk-golden-cases/2` (`27` cases with `"tolerance": 1e-12`, exact `probability`, `z`, `intercept`, and per-input `contributions`) |
| `contract_fixtures.json` | Cross-platform JSON contract fixtures verified identically by both `pytest` and `flutter test` |

Run from the project root (`scikit-learn==1.6.1`):

```bash
python mobile_export/sync_mobile_assets.py --check
python scripts/evaluate_heart.py --offline
python mobile_export/export_model.py
python mobile_export/compare_models.py <baseline_model.json> mobile_export/model.json --heart-csv data/heart.csv
python mobile_export/sync_mobile_assets.py
python mobile_export/sync_mobile_assets.py --check
python mobile_export/verify_formula.py
```
