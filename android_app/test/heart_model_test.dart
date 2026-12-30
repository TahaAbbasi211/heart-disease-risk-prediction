// heart_model_test.dart
//
// Proves exact parity between Dart HeartModel v2, Python heart_risk/engine.py,
// scikit-learn golden cases v2 (< 1e-12), clinical auto-routing safety, and validation.

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:heart_risk_offline/heart_model.dart';
import 'package:heart_risk_offline/presets.dart';

void main() {
  late HeartModel model;
  late Map<String, dynamic> golden;

  setUpAll(() {
    model = HeartModel.fromJsonString(
      File('assets/model.json').readAsStringSync(),
    );
    golden = jsonDecode(File('test/golden_cases.json').readAsStringSync())
        as Map<String, dynamic>;
  });

  Map<String, double?> inputOf(Map<String, dynamic> c) {
    final raw = c['input'] as Map<String, dynamic>;
    return <String, double?>{
      for (final entry in raw.entries)
        entry.key:
            entry.value == null ? null : (entry.value as num).toDouble(),
    };
  }

  test('assets/model.json and test/golden_cases.json match mobile_export byte-for-byte', () {
    expect(
      File('assets/model.json').readAsBytesSync(),
      orderedEquals(File('../mobile_export/model.json').readAsBytesSync()),
    );
    expect(
      File('test/golden_cases.json').readAsBytesSync(),
      orderedEquals(File('../mobile_export/golden_cases.json').readAsBytesSync()),
    );
  });

  test('schema v2 exposes full_13 (28), non_invasive_11 (21), risk_bands & external validation', () {
    expect(model.schemaVersion, 2);
    expect(model.format, kExpectedFormat);
    expect(model.lowMax, 0.35);
    expect(model.moderateMax, 0.65);

    expect(model.full13.nInputFeatures, 13);
    expect(model.full13.coef.length, 28);
    expect(model.full13.outputFeatures.length, 28);
    expect(model.full13.metadata?.sklearnVersion, '1.6.1');

    expect(model.nonInvasive11.nInputFeatures, 11);
    expect(model.nonInvasive11.coef.length, 21);
    expect(model.nonInvasive11.outputFeatures.length, 21);
    expect(model.nonInvasive11.categoricalCols.contains('ca'), isFalse);
    expect(model.nonInvasive11.categoricalCols.contains('thal'), isFalse);
    expect(model.nonInvasive11.metadata?.sklearnVersion, '1.6.1');

    expect(model.externalValidation, isNotNull);
    expect(
      model.externalValidation!.cohorts.keys,
      containsAll(<String>['hungarian', 'switzerland', 'va', 'pooled_external']),
    );
  });

  test('all 27 golden cases match probability, z, intercept, and deltaZ within 1e-12', () {
    expect(golden['schema_version'], 2);
    expect(golden['format'], 'heart-risk-golden-cases/2');
    expect((golden['tolerance'] as num).toDouble(), 1e-12);
    final cases = golden['cases'] as List<dynamic>;
    expect(cases.length, 27);

    final modesSeen = <String>{};
    for (final item in cases) {
      final c = item as Map<String, dynamic>;
      final name = c['name'] as String;
      final mode = c['mode'] as String;
      modesSeen.add(mode);

      final res = model.predictResearch(inputOf(c), mode: mode);
      expect(res.evaluationPath, 'research');
      final expProb = (c['probability'] as num).toDouble();
      final expZ = (c['z'] as num).toDouble();
      final expIntercept = (c['intercept'] as num).toDouble();
      final expContrib = c['contributions'] as Map<String, dynamic>;

      expect((res.probability - expProb).abs(), lessThan(1e-12), reason: name);
      expect((res.z - expZ).abs(), lessThan(1e-12), reason: name);
      expect((res.intercept - expIntercept).abs(), lessThan(1e-12), reason: name);

      var reconstructedZ = res.intercept;
      for (final fc in res.contributions) {
        reconstructedZ += fc.deltaZ;
      }
      expect((reconstructedZ - res.z).abs(), lessThan(1e-12), reason: name);

      final actualMap = res.contributionMap();
      expect(actualMap.keys.toSet(), equals(expContrib.keys.toSet()), reason: name);
      for (final entry in expContrib.entries) {
        final diff = (actualMap[entry.key]! - (entry.value as num).toDouble()).abs();
        expect(diff, lessThan(1e-12), reason: '$name:${entry.key}');
      }
    }
    expect(modesSeen, equals(<String>{kModeFull13, kModeNonInvasive11}));
  });

  test('auto-routing prevents healthy-mode false-reassurance trap (including row 292)', () {
    final fullRes = model.predict(kDefaultInputs, mode: kModeAuto);
    expect(fullRes.mode, kModeFull13);
    expect(fullRes.probability, closeTo(0.0561, 1e-3));

    expect(
      model.predict({...kDefaultInputs, 'ca': null}, mode: kModeAuto).mode,
      kModeNonInvasive11,
    );
    expect(
      model.predict({...kDefaultInputs, 'thal': null}, mode: kModeAuto).mode,
      kModeNonInvasive11,
    );

    // Real positive Cleveland row 292: missing ca/thal keeps high risk (71.4%)
    // via auto-routing, whereas naive mode-imputation drops below 50% (44.5%).
    const row292Masked = <String, double?>{
      'age': 44,
      'sex': 1,
      'cp': 4,
      'trestbps': 120,
      'chol': 169,
      'fbs': 0,
      'restecg': 0,
      'thalach': 144,
      'exang': 1,
      'oldpeak': 2.8,
      'slope': 3,
      'ca': null,
      'thal': null,
    };
    final safeRes = model.predict(row292Masked, mode: kModeAuto);
    final naiveRes = model.predictResearch(row292Masked, mode: kModeFull13);
    expect(safeRes.evaluationPath, 'strict');
    expect(safeRes.mode, kModeNonInvasive11);
    expect(safeRes.riskBand, RiskBand.high);
    expect(safeRes.predClass, 1);
    expect(naiveRes.evaluationPath, 'research');
    expect(naiveRes.predClass, 0);
    expect(naiveRes.imputedCols, equals(<String>['ca', 'thal']));
    expect(
      naiveRes.imputationMethods,
      equals(<String, String>{'ca': 'train_mode', 'thal': 'train_mode'}),
    );
    expect(
      () => model.predict(row292Masked, mode: kModeFull13),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('validate:true rejects NaN, Infinity, out-of-bounds, and invalid categoricals', () {
    final invalidPatches = <Map<String, double?>>[
      {'age': double.nan},
      {'age': double.infinity},
      {'oldpeak': double.negativeInfinity},
      {'age': 19},
      {'age': 101},
      {'trestbps': 79},
      {'trestbps': 221},
      {'chol': 99},
      {'chol': 601},
      {'thalach': 59},
      {'thalach': 221},
      {'oldpeak': -0.1},
      {'oldpeak': 7.1},
      {'ca': 99},
      {'thal': 5},
      {'ca': 99, 'thal': null},
      {'ca': null, 'thal': 5},
      {'cp': 9},
      {'sex': 2},
      {'slope': 9},
    ];

    for (final patch in invalidPatches) {
      expect(
        () => model.predict({...kDefaultInputs, ...patch}, mode: kModeAuto),
        throwsA(isA<HeartValidationException>()),
        reason: 'Expected HeartValidationException for $patch',
      );
    }

    expect(
      () => model.predict({...kDefaultInputs, 'cp': 9}, mode: kModeNonInvasive11),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('predictResearch supports unseen category and documented imputation parity', () {
    final resFull = model.predictResearch(
      {...kDefaultInputs, 'thal': 5.0},
      mode: kModeFull13,
    );
    expect(resFull.evaluationPath, 'research');
    expect(resFull.unseenCols, equals(<String>['thal']));
    expect(resFull.contributionMap()['thal'], 0.0);

    final resNi = model.predictResearch(
      {...kDefaultInputs, 'cp': 9.0, 'chol': null, 'ca': null, 'thal': null},
      mode: kModeAuto,
    );
    expect(resNi.mode, kModeNonInvasive11);
    expect(resNi.unseenCols, equals(<String>['cp']));
    expect(resNi.imputedCols, equals(<String>['chol']));
    expect(resNi.imputationMethods, equals(<String, String>{'chol': 'train_median'}));
    expect(resNi.contributionMap()['cp'], 0.0);
  });

  test('strict non_invasive_11 ignores valid ca/thal and accepts zero ca=0', () {
    final resZero = model.predict(kDefaultInputs, mode: kModeFull13);
    expect(resZero.probability, closeTo(0.056116, 1e-5));
    expect(resZero.imputedCols, isEmpty);

    final niNull = model.predict(
      {...kDefaultInputs, 'ca': null, 'thal': null},
      mode: kModeNonInvasive11,
    );
    final niExplicit = model.predict(
      {...kDefaultInputs, 'ca': 3.0, 'thal': 7.0},
      mode: kModeNonInvasive11,
    );
    expect(niNull.probability, closeTo(niExplicit.probability, 1e-12));
  });

  test('UI files never call predictResearch or validate: false', () {
    for (final path in const [
      'lib/ui/heart_controller.dart',
      'lib/ui/assess_tab.dart',
      'lib/ui/explain_tab.dart',
      'lib/ui/lab_info_tab.dart',
      'lib/ui/instrument_shell.dart',
    ]) {
      final src = File(path).readAsStringSync();
      expect(src.contains('predictResearch'), isFalse, reason: path);
      expect(src.contains('validate: false'), isFalse, reason: path);
    }
  });

  test('risk_bands thresholds are read from JSON and validated', () {
    final raw = jsonDecode(File('assets/model.json').readAsStringSync())
        as Map<String, dynamic>;
    raw['risk_bands'] = <String, dynamic>{
      'low_max': 0.04,
      'moderate_max': 0.05,
    };
    final strictModel = HeartModel.fromJson(raw);
    expect(
      strictModel.predict(kDefaultInputs, mode: kModeAuto).riskBand,
      RiskBand.high,
    );

    raw['risk_bands'] = <String, dynamic>{
      'low_max': 0.70,
      'moderate_max': 0.50,
    };
    expect(
      () => HeartModel.fromJson(raw),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('stableSigmoid handles extreme z without overflow and rejects non-finite', () {
    expect(stableSigmoid(-1000.0), 0.0);
    expect(stableSigmoid(1000.0), 1.0);
    expect(stableSigmoid(0.0), 0.5);
    expect(stableSigmoid(-12.5), closeTo(1.0 - stableSigmoid(12.5), 1e-12));
    expect(() => stableSigmoid(double.nan), throwsA(isA<HeartValidationException>()));
    expect(() => stableSigmoid(double.infinity), throwsA(isA<HeartValidationException>()));
  });

  test('canonical defaults and all 4 presets match expected modes and risk bands', () {
    expect(kDefaultInputs['sex'], 1.0);
    for (final preset in kClinicalPresets) {
      final res = model.predict(preset.inputs, mode: kModeAuto);
      expect(res.mode, preset.expectedMode, reason: preset.id);
      expect(res.riskBand, preset.expectedBand, reason: preset.id);
    }
  });

  test('strict predict rejects empty, missing core-11, unknown keys, partial full_13, and validate:false', () {
    expect(
      () => model.predict(const <String, double?>{}),
      throwsA(isA<HeartValidationException>()),
    );

    const core11 = <String>[
      'age',
      'trestbps',
      'chol',
      'thalach',
      'oldpeak',
      'sex',
      'cp',
      'fbs',
      'restecg',
      'exang',
      'slope',
    ];
    for (final col in core11) {
      final missing = Map<String, double?>.from(kDefaultInputs)..remove(col);
      expect(
        () => model.predict(missing, mode: kModeAuto),
        throwsA(isA<HeartValidationException>()),
        reason: 'Missing key $col must throw',
      );
      final withNull = Map<String, double?>.from(kDefaultInputs)..[col] = null;
      expect(
        () => model.predict(withNull, mode: kModeAuto),
        throwsA(isA<HeartValidationException>()),
        reason: 'Null $col must throw',
      );
    }

    expect(
      () => model.predict({...kDefaultInputs, 'unknown_col': 1.0}),
      throwsA(isA<HeartValidationException>()),
    );

    expect(
      () => model.predict({...kDefaultInputs, 'ca': null}, mode: kModeFull13),
      throwsA(isA<HeartValidationException>()),
    );

    expect(
      () => model.predict(kDefaultInputs, mode: kModeAuto, validate: false),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('rejects swapped equal-length output_features, invalid mode category, and non-finite coef', () {
    Map<String, dynamic> loadMutated() => jsonDecode(
          File('assets/model.json').readAsStringSync(),
        ) as Map<String, dynamic>;

    // 1. Missing risk_bands
    final noBands = loadMutated()..remove('risk_bands');
    expect(
      () => HeartModel.fromJson(noBands),
      throwsA(isA<HeartValidationException>()),
    );

    // 2. Equal-length swap cat__sex_0.0 <-> cat__fbs_0.0
    final swapped = loadMutated();
    final feats = (swapped['models']['full_13']['output_features'] as List).cast<String>();
    final iSex = feats.indexOf('cat__sex_0.0');
    final iFbs = feats.indexOf('cat__fbs_0.0');
    expect(feats[iSex].length, feats[iFbs].length);
    final tmp = feats[iSex];
    feats[iSex] = feats[iFbs];
    feats[iFbs] = tmp;
    expect(
      () => HeartModel.fromJson(swapped),
      throwsA(isA<HeartValidationException>()),
    );

    // 3. Equal-length swap cat__cp_1.0 <-> cat__cp_2.0
    final swappedCp = loadMutated();
    final featsCp = (swappedCp['models']['full_13']['output_features'] as List).cast<String>();
    final iCp1 = featsCp.indexOf('cat__cp_1.0');
    final iCp2 = featsCp.indexOf('cat__cp_2.0');
    final tmpCp = featsCp[iCp1];
    featsCp[iCp1] = featsCp[iCp2];
    featsCp[iCp2] = tmpCp;
    expect(
      () => HeartModel.fromJson(swappedCp),
      throwsA(isA<HeartValidationException>()),
    );

    // 4. Categorical mode not in categories
    final badMode = loadMutated();
    (badMode['models']['full_13']['categorical']['thal'] as Map<String, dynamic>)['mode'] = 99.0;
    expect(
      () => HeartModel.fromJson(badMode),
      throwsA(isA<HeartValidationException>()),
    );

    // 5. Duplicate numeric_cols / non-finite coef
    final badCoef = loadMutated();
    (badCoef['models']['full_13']['coef'] as List)[0] = double.nan;
    expect(
      () => HeartModel.fromJson(badCoef),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('classifyRiskBand enforces exact half-open boundaries across threshold sets', () {
    for (final pair in const [(0.35, 0.65), (0.25, 0.75)]) {
      final low = pair.$1;
      final mod = pair.$2;
      expect(classifyRiskBand(low - 1e-9, lowMax: low, moderateMax: mod), RiskBand.low);
      expect(classifyRiskBand(low, lowMax: low, moderateMax: mod), RiskBand.moderate);
      expect(classifyRiskBand(mod - 1e-9, lowMax: low, moderateMax: mod), RiskBand.moderate);
      expect(classifyRiskBand(mod, lowMax: low, moderateMax: mod), RiskBand.high);
    }
  });

  test('LinearModeSpec.weightFor returns exact weights and throws on unknown features', () {
    for (final feat in const ['num__age', 'cat__ca_0.0', 'cat__thal_3.0', 'cat__fbs_1.0', 'cat__cp_4.0']) {
      final idx = model.full13.outputFeatures.indexOf(feat);
      expect(model.full13.weightFor(feat), closeTo(model.full13.coef[idx], 1e-12));
    }
    final niAgeIdx = model.nonInvasive11.outputFeatures.indexOf('num__age');
    expect(
      model.nonInvasive11.weightFor('num__age'),
      closeTo(model.nonInvasive11.coef[niAgeIdx], 1e-12),
    );
    expect(
      () => model.nonInvasive11.weightFor('cat__ca_0.0'),
      throwsA(isA<HeartValidationException>()),
    );
  });

  test('Stage 6 metadata parses nested 10x5 CV, AP, test_61 CI, and nullable form_eligible_11', () {
    final fullMeta = model.full13.metadata!;
    expect(fullMeta.cv10x5Nested, isNotNull);
    expect(fullMeta.cv10x5Nested!.rocAuc.mean, inInclusiveRange(0.85, 0.95));
    expect(fullMeta.test61.averagePrecision, closeTo(fullMeta.test61.prAuc, 1e-12));
    expect(fullMeta.test61.rocAucCi95, isNotNull);
    expect(fullMeta.test61.rocAucCi95!.length, 2);
    expect(fullMeta.test61.averagePrecisionCi95, isNotNull);
    expect(fullMeta.test61.threshold05, isNotNull);
    expect(fullMeta.test61.threshold05!.sensitivity.numerator, 26);
    expect(fullMeta.test61.threshold05!.sensitivity.denominator, 28);
    expect(fullMeta.test61.threshold05!.specificity.numerator, 28);
    expect(fullMeta.test61.threshold05!.specificity.denominator, 33);

    final ext = model.externalValidation!;
    final swz = ext.cohorts['switzerland']!;
    expect(swz.nEligible11, 0);
    expect(swz.formEligible11, isNotNull);
    expect(swz.formEligible11!.n, 0);
    expect(swz.formEligible11!.rocAuc, isNull);
    expect(swz.formEligible11!.meanPredProb, isNull);

    final hun = ext.cohorts['hungarian']!;
    expect(hun.nEligible11, 94);
    expect(hun.formEligible11?.rocAuc, isNotNull);
  });

  test('shared contract_fixtures.json input and model cases match Python contract identically', () {
    dynamic decodeVal(dynamic v) {
      if (v == '__NaN__') return double.nan;
      if (v == '__Inf__') return double.infinity;
      if (v == '__-Inf__') return double.negativeInfinity;
      return (v as num?)?.toDouble();
    }

    Map<String, dynamic> mutateModel(
      Map<String, dynamic> base,
      String mutation,
    ) {
      final s = jsonDecode(jsonEncode(base)) as Map<String, dynamic>;
      switch (mutation) {
        case 'schema_version_float':
          s['schema_version'] = 2.0;
          break;
        case 'default_mode_null':
          s['default_mode'] = null;
          break;
        case 'positive_class_zero':
          s['positive_class'] = 0;
          break;
        case 'positive_class_bool':
          s['positive_class'] = true;
          break;
        case 'positive_class_label_healthy':
          s['positive_class_label'] = 'healthy';
          break;
        case 'disallowed_sex_category_9':
          final full = s['models']['full_13'] as Map<String, dynamic>;
          ((full['categorical'] as Map)['sex'] as Map)['categories'] = [0.0, 9.0];
          final feats = (full['output_features'] as List).cast<String>();
          feats[feats.indexOf('cat__sex_1.0')] = 'cat__sex_9.0';
          break;
        case 'strip_optional_metadata':
          s.remove('metadata');
          s.remove('positive_class');
          s.remove('positive_class_label');
          for (final m in (s['models'] as Map).values) {
            (m as Map).remove('metadata');
          }
          break;
        case 'ap_standard_only':
        case 'pr_auc_legacy_only':
        case 'ap_and_pr_auc_equal':
          final dropKey = mutation == 'ap_standard_only'
              ? 'pr_auc'
              : 'average_precision';
          for (final m in (s['models'] as Map).values) {
            final meta = (m as Map)['metadata'] as Map<String, dynamic>;
            for (final sec in const [
              'cv_10x5_repeated',
              'cv_10x5_nested',
              'test_61',
            ]) {
              final blk = meta[sec] as Map<String, dynamic>?;
              if (blk != null) {
                if (mutation == 'ap_and_pr_auc_equal') {
                  blk['pr_auc'] ??= jsonDecode(jsonEncode(blk['average_precision']));
                } else {
                  if (dropKey == 'average_precision' && blk['pr_auc'] == null) {
                    blk['pr_auc'] = jsonDecode(jsonEncode(blk['average_precision']));
                  }
                  blk.remove(dropKey);
                }
              }
            }
          }
          final ext = ((s['metadata'] as Map)['external_validation'] as Map)['cohorts'] as Map;
          for (final c in ext.values) {
            for (final vname in const ['raw', 'impossible_zeros_as_nan', 'form_eligible_11']) {
              final vblk = (c as Map)[vname] as Map?;
              if (vblk != null && mutation != 'ap_and_pr_auc_equal') {
                vblk.remove(dropKey);
              }
            }
          }
          break;
        case 'ap_and_pr_auc_contradictory':
          final rep = (((s['models'] as Map)['full_13'] as Map)['metadata'] as Map)['cv_10x5_repeated'] as Map;
          rep['pr_auc'] = jsonDecode(jsonEncode(rep['average_precision']));
          (rep['pr_auc'] as Map)['mean'] = ((rep['average_precision'] as Map)['mean'] as num).toDouble() - 0.1;
          break;
        default:
          fail('Unknown mutation $mutation');
      }
      return s;
    }

    final fixtures = jsonDecode(
      File('../mobile_export/contract_fixtures.json').readAsStringSync(),
    ) as Map<String, dynamic>;

    for (final rawCase in fixtures['input_cases'] as List<dynamic>) {
      final c = rawCase as Map<String, dynamic>;
      final id = c['id'] as String;
      final inputsRaw = c['inputs'] as Map<String, dynamic>;
      final inputs = <String, double?>{
        for (final entry in inputsRaw.entries) entry.key: decodeVal(entry.value) as double?,
      };
      final mode = c['mode'] as String;
      final validate = c['validate'] as bool;
      if (c['expect_accept'] as bool) {
        final res = model.predict(inputs, mode: mode, validate: validate);
        expect(res.mode, c['expected_mode'], reason: id);
      } else {
        expect(
          () => model.predict(inputs, mode: mode, validate: validate),
          throwsA(isA<HeartValidationException>()),
          reason: id,
        );
      }
    }

    final resResearch = model.predictResearch({...kDefaultInputs, 'age': 55.5});
    expect(resResearch.evaluationPath, 'research');

    final baseSpec = jsonDecode(File('assets/model.json').readAsStringSync())
        as Map<String, dynamic>;
    for (final rawMc in fixtures['model_contract_cases'] as List<dynamic>) {
      final mc = rawMc as Map<String, dynamic>;
      final id = mc['id'] as String;
      final mutated = mutateModel(baseSpec, mc['mutation'] as String);
      if (mc['expect_accept'] as bool) {
        final parsed = HeartModel.fromJson(mutated);
        expect(parsed.full13.coef.length, 28, reason: id);
      } else {
        expect(
          () => HeartModel.fromJson(mutated),
          throwsA(isA<HeartValidationException>()),
          reason: id,
        );
      }
    }
  });
}
