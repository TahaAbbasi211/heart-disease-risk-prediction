# BIOVANTA · HEART (`ir.biovanta.heartrisk`) — Offline Android App `2.0.0+3`

A native Flutter clinical probability instrument (`version: 2.0.0+3` in `pubspec.yaml`, `applicationId = "ir.biovanta.heartrisk"` in `android/app/build.gradle.kts`) that evaluates UCI Cleveland logistic-regression equations **100% offline on the device**. There is no server, no API, no analytics, no persistent storage, and no `INTERNET` permission in release builds: the app bundles `assets/model.json` (`heart-risk-linear-formula/2`, synced byte-for-byte from `../mobile_export/model.json`) and computes predictions ephemerally in RAM.

> **Disclaimer:** Educational / research project estimating statistical presence of the UCI concurrent heart-disease label in similar referred cohorts. It is **not** medical diagnosis and **not** designed to predict developing heart disease in future years. Display risk bands (`<35%` lower, `35–65%` moderate, `≥65%` higher — read dynamically from `risk_bands` in `model.json`) are illustrative cut-offs distinct from the `0.50` binary cutoff.

---

## Architecture & File Map

| Path | What it is |
|---|---|
| `lib/main.dart` | `HeartRiskApp` root wiring `appThemeModeNotifier`, `appLocaleNotifier`, RTL directionality, and `Vazirmatn` font (`fa` only) |
| `lib/heart_model.dart` | Dependency-free schema v2 inference engine (`full_13` 28 features, `non_invasive_11` 21 features, strict structural load checks, `predict` vs `predictResearch`, dynamic `risk_bands`, two-branch `stableSigmoid`, nullable external `form_eligible_11` & Nested `10×5` CV metadata) |
| `lib/presets.dart` | Canonical clinical preset profiles matching `heart_risk/presets.py` |
| `lib/l10n/strings.dart` | Complete English & Persian (`en` / `fa`) UI string tables (`AppStrings` & `AppStringsDelegate`) with invariant numeric codes |
| `lib/input_parsing.dart` | Strict localized parser (Latin `0-9`, Persian `۰-۹`, Arabic-Indic `٠-٩`, `.` / `٫` / single `,`; explicit integer vs. decimal policies; rejects thousands grouping & malformed strings without silent stripping) |
| `lib/ui/theme.dart` | BioVanta **Obsidian Dark** & **Clinical Paper Light** dual theme + tabular numerals |
| `lib/ui/heart_controller.dart` | Reactive `ChangeNotifier` starting in **fresh-start mode** (null core-11, Unknown `ca`/`thal`, zero prefilled probability), tracking sample provenance/edits, clearing stale results & What-If immediately on error |
| `lib/ui/instrument_shell.dart` | 3-destination Floating Glass Dock shell (`Assess`, `Explain`, `Lab & Info`) |
| `lib/ui/assess_tab.dart` | Live gauge hero card with non-color icons, `Semantics`, educational interpretation copy, fresh-start/invalid guidance, sample provenance & auto-route banners, preset deck, Clear All button, dual-mode toggle & grouped inputs |
| `lib/ui/explain_tab.dart` | Exact logistic equation card, diverging `Δz` chart with directional icons & `Semantics` (`widgets/delta_z_chart.dart`), interactive What-If sensitivity explorer, descriptive collinearity caveats |
| `lib/ui/lab_info_tab.dart` | Theme/language controls, Nested `10×5` CV & Fixed-C `10×5` CV + `test_61` tables (`AP`, bootstrap CI, `@0.50` Sensitivity/Specificity/PPV/NPV with Wilson CIs), zero-retraining external UCI validation with `Eligible 11/11` coverage (`N/A` for Switzerland `0/123`), offline privacy & attribution |
| `assets/model.json` | Byte-for-byte copy of `../mobile_export/model.json` (verified via `../mobile_export/sync_mobile_assets.py --check`) |
| `assets/fonts/` | `Vazirmatn-Regular.ttf` and `Vazirmatn-Bold.ttf` under **SIL OFL 1.1** (`assets/fonts/OFL.txt`, separate from MIT app code) |
| `test/golden_cases.json` | Byte-for-byte copy of `../mobile_export/golden_cases.json` (`27` golden vectors) |
| `test/` | Model parity & negative contract tests, controller & strict parsing suites, localization/privacy guards (`allowBackup="false"` & zero `INTERNET`), responsive EN/FA dark/light widget tests (`360×640` at `1.3×` scale) |
| `android/` | Kotlin wrapper (`ir.biovanta.heartrisk`), adaptive launcher icon, R8 rules (`proguard-rules.pro`), fail-closed release signing (`SIGNING.md`, `signing_setup.ps1`) |

---

## Clinical Safety & Input Contract

1. **Fresh Start & Explicit Sample Provenance:** Launches with all `11` required inputs blank and `ca`/`thal` set to **Not tested / Unknown**, displaying no personal risk until all `11` required fields are valid. Selecting any illustrative sample shows a persistent provenance banner and tracks edited fields cleanly; **Clear All & Start Fresh** resets everything.
2. **Strict `predict` vs. Research `predictResearch`:** Interactive UI code uses `model.predict(...)` only (verified by automated test guard), rejecting empty inputs, `null` core fields, invalid ranges, and `validate: false`. `predictResearch(...)` is restricted to `heart_model_test.dart` for reproducing the `27` golden vectors (`< 1e-12`).
3. **Auto-Routing (`mode: "auto"`):** If `ca` or `thal` is `null` (Unknown), `predict` routes automatically to **`non_invasive_11`** rather than assuming `ca=0` & `thal=3` inside `full_13`.
4. **Immediate Invalid-State Invalidation:** Entering invalid or incomplete text clears any previous probability, gauge, `Δz`, auto-route flag, and What-If customization simultaneously across both **Assess** and **Explain**, showing field-specific localized correction guidance instead of a model-loading error.

---

## Requirements, Syncing & Running Tests

Configuration read directly from `pubspec.yaml` and `android/app/build.gradle.kts`:
- **Package / Version:** `ir.biovanta.heartrisk`, `version: 2.0.0+3` (`versionName = 2.0.0`, `versionCode = 3`)
- **Toolchains:** Flutter `3.47.9` (`stable`), Dart `^3.13.7`, `JavaVersion.VERSION_17` (JDK 17 for Gradle/AGP), `compileSdk`/`minSdk`/`targetSdk` driven by Flutter Gradle Plugin.

```bash
# Sync & verify single-source-of-truth assets from repo root
python mobile_export/sync_mobile_assets.py --check

# Analyze, test, and build debug APK from android_app/
cd android_app
flutter pub get
flutter analyze
flutter test
flutter build apk --debug
```

Tracked Gradle files (`android/build.gradle.kts`, `android/settings.gradle.kts`) use **only** official `google()` / `mavenCentral()` repositories.

---

## Release Builds, Split-ABI, R8 & Signing

Release APKs enable R8 code shrinking (`isMinifyEnabled = true`), resource shrinking (`isShrinkResources = true`), and **fail-closed release signing**:

* **Without `android/key.properties`:** `flutter build apk --release` fails intentionally with:
  `Release build requires android_app/android/key.properties (see android_app/android/SIGNING.md).`
* **Production signed release:** Generate a local keystore via `android/signing_setup.ps1` (see [`android/SIGNING.md`](android/SIGNING.md)), keeping `key.properties` and `*.jks` out of git, then run:
  ```bash
  cd android_app
  flutter build apk --release --split-per-abi
  ```
* **Local debug-signed preview build (for personal sideloading only):**
  ```bash
  cd android_app
  flutter build apk --release --split-per-abi --android-project-arg allowDebugRelease=true
  ```

Inspect permissions on any built APK with `aapt dump permissions <apk-path>` (release builds strip `android.permission.INTERNET`, whereas debug builds retain Flutter VM tooling `INTERNET`). Note that any pre-existing staged binaries under `../releases/` correspond to earlier snapshots unless explicitly rebuilt from the current commit.
