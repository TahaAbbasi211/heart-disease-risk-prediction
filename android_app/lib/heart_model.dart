// heart_model.dart
//
// Pure dependency-free Dart implementation of the dual-mode Logistic Regression
// heart risk formula exported in assets/model.json (schema heart-risk-linear-formula/2).
//
// Mirrors Python heart_risk/engine.py identically:
//   * Supports two modes: full_13 (28 encoded features) and non_invasive_11 (21 encoded features)
//   * Shared decision table between strict interactive predict() and research predictResearch()
//   * Auto-routes to non_invasive_11 whenever ca == null or thal == null
//   * Enforces required core-11 presence, physiological bounds, and valid codes in predict()
//   * Reads risk_bands (low_max, moderate_max) directly from model.json
//   * Returns exact additive log-odds contributions (intercept + sum(deltaZ) == z)

import 'dart:convert';
import 'dart:math' as math;

const String kExpectedFormat = 'heart-risk-linear-formula/2';
const int kExpectedSchemaVersion = 2;

const String kModeAuto = 'auto';
const String kModeFull13 = 'full_13';
const String kModeNonInvasive11 = 'non_invasive_11';
const List<String> kValidModes = <String>[
  kModeAuto,
  kModeFull13,
  kModeNonInvasive11,
];

const List<String> kCore11Cols = <String>[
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
const List<String> kInvasive2Cols = <String>['ca', 'thal'];
const List<String> kAll13Cols = <String>[...kCore11Cols, ...kInvasive2Cols];

const Map<String, ({double min, double max})> kNumericBounds =
    <String, ({double min, double max})>{
  'age': (min: 20.0, max: 100.0),
  'trestbps': (min: 80.0, max: 220.0),
  'chol': (min: 100.0, max: 600.0),
  'thalach': (min: 60.0, max: 220.0),
  'oldpeak': (min: 0.0, max: 7.0),
};

const Set<String> kIntegerNumericCols = <String>{
  'age',
  'trestbps',
  'chol',
  'thalach',
};

const Map<String, List<double>> kCategoricalCodes = <String, List<double>>{
  'sex': <double>[0.0, 1.0],
  'cp': <double>[1.0, 2.0, 3.0, 4.0],
  'fbs': <double>[0.0, 1.0],
  'restecg': <double>[0.0, 1.0, 2.0],
  'exang': <double>[0.0, 1.0],
  'slope': <double>[1.0, 2.0, 3.0],
  'ca': <double>[0.0, 1.0, 2.0, 3.0],
  'thal': <double>[3.0, 6.0, 7.0],
};

class HeartValidationException implements Exception {
  HeartValidationException(this.message);

  final String message;

  @override
  String toString() => 'HeartValidationException: $message';
}

enum RiskBand { low, moderate, high }

/// Numerically stable two-branch logistic sigmoid avoiding overflow for large |z|.
double stableSigmoid(double z) {
  if (!z.isFinite) {
    throw HeartValidationException('Log-odds z must be finite, got $z.');
  }
  if (z >= 0.0) {
    return 1.0 / (1.0 + math.exp(-z));
  }
  final ez = math.exp(z);
  return ez / (1.0 + ez);
}

RiskBand classifyRiskBand(
  double probability, {
  required double lowMax,
  required double moderateMax,
}) {
  if (probability < lowMax) return RiskBand.low;
  if (probability < moderateMax) return RiskBand.moderate;
  return RiskBand.high;
}

double _requireFiniteDouble(Object? raw, String context) {
  if (raw is! num) {
    throw HeartValidationException('$context must be numeric, got $raw.');
  }
  final out = raw.toDouble();
  if (!out.isFinite) {
    throw HeartValidationException('$context must be finite, got $raw.');
  }
  return out;
}

List<String> _requireUniqueStringList(Object? raw, String context) {
  if (raw is! List || raw.isEmpty) {
    throw HeartValidationException('$context must be a non-empty list of strings.');
  }
  final seen = <String>{};
  final out = <String>[];
  for (var i = 0; i < raw.length; i++) {
    final item = raw[i];
    if (item is! String || item.isEmpty) {
      throw HeartValidationException('$context[$i] must be a non-empty string.');
    }
    if (!seen.add(item)) {
      throw HeartValidationException('$context contains duplicate entry "$item".');
    }
    out.add(item);
  }
  return out;
}

const Set<String> _kExpectedNumericSet = <String>{
  'age',
  'trestbps',
  'chol',
  'thalach',
  'oldpeak',
};

const Map<String, Set<String>> _kExpectedCategoricalSets = <String, Set<String>>{
  kModeFull13: <String>{
    'sex',
    'cp',
    'fbs',
    'restecg',
    'exang',
    'slope',
    'ca',
    'thal',
  },
  kModeNonInvasive11: <String>{
    'sex',
    'cp',
    'fbs',
    'restecg',
    'exang',
    'slope',
  },
};

class NumericStats {
  const NumericStats({
    required this.median,
    required this.mean,
    required this.scale,
  });

  final double median;
  final double mean;
  final double scale;

  factory NumericStats.fromJson(String col, Object? rawJson) {
    if (rawJson is! Map<String, dynamic>) {
      throw HeartValidationException('Numeric "$col" must be an object.');
    }
    final median = _requireFiniteDouble(rawJson['median'], 'numeric.$col.median');
    final mean = _requireFiniteDouble(rawJson['mean'], 'numeric.$col.mean');
    final scale = _requireFiniteDouble(rawJson['scale'], 'numeric.$col.scale');
    if (scale <= 0.0) {
      throw HeartValidationException(
        'Invalid numeric stats for "$col": scale must be finite and > 0.',
      );
    }
    return NumericStats(median: median, mean: mean, scale: scale);
  }
}

class CategoricalStats {
  const CategoricalStats({
    required this.mode,
    required this.categories,
  });

  final double mode;
  final List<double> categories;

  factory CategoricalStats.fromJson(String col, Object? rawJson) {
    if (rawJson is! Map<String, dynamic>) {
      throw HeartValidationException('Categorical "$col" must be an object.');
    }
    final rawCats = rawJson['categories'];
    if (rawCats is! List || rawCats.isEmpty) {
      throw HeartValidationException(
        'Categorical "$col" must define a non-empty categories list.',
      );
    }
    final seen = <double>{};
    final allowedDomain = kCategoricalCodes[col];
    final parsedCats = <double>[];
    for (var i = 0; i < rawCats.length; i++) {
      final cv = _requireFiniteDouble(rawCats[i], 'categorical.$col.categories[$i]');
      if (allowedDomain != null && !allowedDomain.contains(cv)) {
        throw HeartValidationException(
          'Categorical "$col" contains disallowed code $cv; allowed: $allowedDomain.',
        );
      }
      if (!seen.add(cv)) {
        throw HeartValidationException(
          'Categorical "$col" has duplicate category $cv.',
        );
      }
      parsedCats.add(cv);
    }
    final mode = _requireFiniteDouble(rawJson['mode'], 'categorical.$col.mode');
    if (!seen.contains(mode)) {
      throw HeartValidationException(
        'Categorical "$col" mode=$mode is not in categories $parsedCats.',
      );
    }
    return CategoricalStats(
      mode: mode,
      categories: parsedCats,
    );
  }
}

class MetricSummary {
  const MetricSummary({
    required this.mean,
    required this.std,
    required this.foldRange95,
  });

  final double mean;
  final double std;
  final List<double> foldRange95;

  factory MetricSummary.fromJson(Map<String, dynamic> json) {
    final rangeRaw = (json['fold_range_95'] as List)
        .map((e) => (e as num).toDouble())
        .toList();
    return MetricSummary(
      mean: (json['mean'] as num).toDouble(),
      std: (json['std'] as num).toDouble(),
      foldRange95: rangeRaw,
    );
  }
}

double? _optionalDouble(Object? raw) {
  if (raw == null) return null;
  if (raw is! num) {
    throw HeartValidationException('Expected numeric or null, got $raw.');
  }
  final out = raw.toDouble();
  return out.isFinite ? out : null;
}

List<double>? _optionalDoublePair(Object? raw) {
  if (raw is! List || raw.length != 2) return null;
  final a = _optionalDouble(raw[0]);
  final b = _optionalDouble(raw[1]);
  if (a == null || b == null) return null;
  return <double>[a, b];
}

class RepeatedCvMetadata {
  const RepeatedCvMetadata({
    required this.rocAuc,
    required this.prAuc,
    required this.brier,
    required this.ece10Bin,
    required this.logLoss,
    this.averagePrecision,
    this.selectedCCounts,
  });

  final MetricSummary rocAuc;
  final MetricSummary prAuc;
  final MetricSummary brier;
  final MetricSummary ece10Bin;
  final MetricSummary logLoss;
  final MetricSummary? averagePrecision;
  final Map<String, int>? selectedCCounts;

  factory RepeatedCvMetadata.fromJson(Map<String, dynamic> json) {
    final apRaw = json['average_precision'];
    final prRaw = json['pr_auc'];
    MetricSummary? apSummary;
    MetricSummary? prSummary;
    if (apRaw != null) {
      if (apRaw is! Map<String, dynamic>) {
        throw HeartValidationException('average_precision must be a metric summary object.');
      }
      apSummary = MetricSummary.fromJson(apRaw);
    }
    if (prRaw != null) {
      if (prRaw is! Map<String, dynamic>) {
        throw HeartValidationException('pr_auc must be a metric summary object.');
      }
      prSummary = MetricSummary.fromJson(prRaw);
    }
    if (apSummary == null && prSummary == null) {
      throw HeartValidationException('Repeated CV missing both average_precision and pr_auc.');
    }
    if (apSummary != null && prSummary != null) {
      if ((apSummary.mean - prSummary.mean).abs() > 1e-12 ||
          (apSummary.std - prSummary.std).abs() > 1e-12) {
        throw HeartValidationException(
          'Contradictory average_precision (${apSummary.mean}) vs pr_auc (${prSummary.mean}).',
        );
      }
    }
    final canonicalAp = apSummary ?? prSummary!;
    final rawCounts = json['selected_c_counts'];
    return RepeatedCvMetadata(
      rocAuc: MetricSummary.fromJson(json['roc_auc'] as Map<String, dynamic>),
      prAuc: prSummary ?? canonicalAp,
      brier: MetricSummary.fromJson(json['brier'] as Map<String, dynamic>),
      ece10Bin:
          MetricSummary.fromJson(json['ece_10bin'] as Map<String, dynamic>),
      logLoss: MetricSummary.fromJson(json['log_loss'] as Map<String, dynamic>),
      averagePrecision: canonicalAp,
      selectedCCounts: rawCounts is Map<String, dynamic>
          ? <String, int>{
              for (final e in rawCounts.entries) e.key: (e.value as num).toInt(),
            }
          : null,
    );
  }
}

class WilsonRatioMetadata {
  const WilsonRatioMetadata({
    required this.numerator,
    required this.denominator,
    this.estimate,
    this.ci95,
  });

  final int numerator;
  final int denominator;
  final double? estimate;
  final List<double>? ci95;

  factory WilsonRatioMetadata.fromJson(Map<String, dynamic> json) {
    return WilsonRatioMetadata(
      numerator: (json['numerator'] as num).toInt(),
      denominator: (json['denominator'] as num).toInt(),
      estimate: _optionalDouble(json['estimate']),
      ci95: _optionalDoublePair(json['ci_95']),
    );
  }
}

class Threshold05Metadata {
  const Threshold05Metadata({
    required this.sensitivity,
    required this.specificity,
    required this.ppv,
    required this.npv,
  });

  final WilsonRatioMetadata sensitivity;
  final WilsonRatioMetadata specificity;
  final WilsonRatioMetadata ppv;
  final WilsonRatioMetadata npv;

  factory Threshold05Metadata.fromJson(Map<String, dynamic> json) {
    return Threshold05Metadata(
      sensitivity: WilsonRatioMetadata.fromJson(
        json['sensitivity'] as Map<String, dynamic>,
      ),
      specificity: WilsonRatioMetadata.fromJson(
        json['specificity'] as Map<String, dynamic>,
      ),
      ppv: WilsonRatioMetadata.fromJson(
        json['ppv'] as Map<String, dynamic>,
      ),
      npv: WilsonRatioMetadata.fromJson(
        json['npv'] as Map<String, dynamic>,
      ),
    );
  }
}

class Test61Metadata {
  const Test61Metadata({
    required this.n,
    required this.rocAuc,
    required this.prAuc,
    required this.brier,
    required this.ece10Bin,
    required this.logLoss,
    required this.recall,
    required this.precision,
    this.averagePrecision,
    this.rocAucCi95,
    this.averagePrecisionCi95,
    this.brierCi95,
    this.threshold05,
  });

  final int n;
  final double rocAuc;
  final double prAuc;
  final double brier;
  final double ece10Bin;
  final double logLoss;
  final double recall;
  final double precision;
  final double? averagePrecision;
  final List<double>? rocAucCi95;
  final List<double>? averagePrecisionCi95;
  final List<double>? brierCi95;
  final Threshold05Metadata? threshold05;

  factory Test61Metadata.fromJson(Map<String, dynamic> json) {
    final ap = _optionalDouble(json['average_precision']);
    final pr = _optionalDouble(json['pr_auc']);
    if (ap == null && pr == null) {
      throw HeartValidationException('test_61 missing both average_precision and pr_auc.');
    }
    if (ap != null && pr != null && (ap - pr).abs() > 1e-12) {
      throw HeartValidationException(
        'test_61 average_precision ($ap) contradicts pr_auc ($pr).',
      );
    }
    final canonicalAp = ap ?? pr!;
    final boot = json['bootstrap_ci'];
    List<double>? aucCi;
    List<double>? apCi;
    List<double>? brierCi;
    if (boot is Map<String, dynamic>) {
      final aucMap = boot['roc_auc'];
      if (aucMap is Map<String, dynamic>) {
        aucCi = _optionalDoublePair(aucMap['ci_95']);
      }
      final apMap = boot['average_precision'];
      if (apMap is Map<String, dynamic>) {
        apCi = _optionalDoublePair(apMap['ci_95']);
      }
      final brMap = boot['brier'];
      if (brMap is Map<String, dynamic>) {
        brierCi = _optionalDoublePair(brMap['ci_95']);
      }
    }
    final thRaw = json['threshold_0_5'];
    return Test61Metadata(
      n: (json['n'] as num).toInt(),
      rocAuc: (json['roc_auc'] as num).toDouble(),
      prAuc: pr ?? canonicalAp,
      brier: (json['brier'] as num).toDouble(),
      ece10Bin: (json['ece_10bin'] as num).toDouble(),
      logLoss: (json['log_loss'] as num).toDouble(),
      recall: (json['recall'] as num).toDouble(),
      precision: (json['precision'] as num).toDouble(),
      averagePrecision: canonicalAp,
      rocAucCi95: aucCi,
      averagePrecisionCi95: apCi,
      brierCi95: brierCi,
      threshold05: thRaw is Map<String, dynamic>
          ? Threshold05Metadata.fromJson(thRaw)
          : null,
    );
  }
}

class ModeMetadata {
  const ModeMetadata({
    required this.c,
    required this.cv5FoldTrainAuc,
    required this.cv5FoldTrainStd,
    required this.cv10x5Repeated,
    required this.test61,
    required this.sklearnVersion,
    this.cv10x5Nested,
  });

  final double c;
  final double cv5FoldTrainAuc;
  final double cv5FoldTrainStd;
  final RepeatedCvMetadata cv10x5Repeated;
  final Test61Metadata test61;
  final String sklearnVersion;
  final RepeatedCvMetadata? cv10x5Nested;

  factory ModeMetadata.fromJson(Map<String, dynamic> json) {
    final nestedRaw = json['cv_10x5_nested'];
    return ModeMetadata(
      c: (json['C'] as num).toDouble(),
      cv5FoldTrainAuc: (json['cv_5fold_train_auc'] as num).toDouble(),
      cv5FoldTrainStd: (json['cv_5fold_train_std'] as num).toDouble(),
      cv10x5Repeated: RepeatedCvMetadata.fromJson(
        json['cv_10x5_repeated'] as Map<String, dynamic>,
      ),
      test61: Test61Metadata.fromJson(json['test_61'] as Map<String, dynamic>),
      sklearnVersion: json['sklearn_version'] as String,
      cv10x5Nested: nestedRaw is Map<String, dynamic>
          ? RepeatedCvMetadata.fromJson(nestedRaw)
          : null,
    );
  }
}

class ExternalVariantMetrics {
  const ExternalVariantMetrics({
    required this.rocAuc,
    required this.prAuc,
    required this.brier,
    required this.ece10Bin,
    required this.logLoss,
    required this.meanPredProb,
    this.averagePrecision,
    this.n,
    this.nPos,
    this.nNeg,
    this.rocAucCi95,
    this.brierCi95,
  });

  final double? rocAuc;
  final double? prAuc;
  final double? brier;
  final double? ece10Bin;
  final double? logLoss;
  final double? meanPredProb;
  final double? averagePrecision;
  final int? n;
  final int? nPos;
  final int? nNeg;
  final List<double>? rocAucCi95;
  final List<double>? brierCi95;

  factory ExternalVariantMetrics.fromJson(Map<String, dynamic> json) {
    final boot = json['bootstrap_ci'];
    final hasAp = json.containsKey('average_precision');
    final hasPr = json.containsKey('pr_auc');
    final pr = _optionalDouble(json['pr_auc']);
    final ap = _optionalDouble(json['average_precision']);
    if (hasAp && hasPr) {
      if ((ap == null) != (pr == null)) {
        throw HeartValidationException(
          'External variant average_precision ($ap) contradicts pr_auc ($pr).',
        );
      }
      if (ap != null && pr != null && (ap - pr).abs() > 1e-12) {
        throw HeartValidationException(
          'External variant average_precision ($ap) contradicts pr_auc ($pr).',
        );
      }
    }
    final resolvedAp = ap ?? pr;
    return ExternalVariantMetrics(
      rocAuc: _optionalDouble(json['roc_auc']),
      prAuc: pr ?? resolvedAp,
      averagePrecision: resolvedAp,
      brier: _optionalDouble(json['brier']),
      ece10Bin: _optionalDouble(json['ece_10bin']),
      logLoss: _optionalDouble(json['log_loss']),
      meanPredProb: _optionalDouble(json['mean_pred_prob']),
      n: (json['n'] as num?)?.toInt(),
      nPos: (json['n_pos'] as num?)?.toInt(),
      nNeg: (json['n_neg'] as num?)?.toInt(),
      rocAucCi95: boot is Map<String, dynamic>
          ? _optionalDoublePair(boot['roc_auc_ci_95'])
          : null,
      brierCi95: boot is Map<String, dynamic>
          ? _optionalDoublePair(boot['brier_ci_95'])
          : null,
    );
  }
}

class ExternalCohortMetrics {
  const ExternalCohortMetrics({
    required this.key,
    required this.label,
    required this.n,
    required this.nPos,
    required this.prevalence,
    required this.cholZeroCount,
    required this.trestbpsZeroCount,
    required this.raw,
    required this.impossibleZerosAsNan,
    this.nNeg,
    this.nEligible11,
    this.eligibleNPos,
    this.eligibleNNeg,
    this.eligiblePrevalence,
    this.formEligible11,
  });

  final String key;
  final String label;
  final int n;
  final int nPos;
  final double prevalence;
  final int cholZeroCount;
  final int trestbpsZeroCount;
  final ExternalVariantMetrics raw;
  final ExternalVariantMetrics impossibleZerosAsNan;
  final int? nNeg;
  final int? nEligible11;
  final int? eligibleNPos;
  final int? eligibleNNeg;
  final double? eligiblePrevalence;
  final ExternalVariantMetrics? formEligible11;

  factory ExternalCohortMetrics.fromJson(
    String key,
    Map<String, dynamic> json,
  ) {
    final eligRaw = json['form_eligible_11'];
    return ExternalCohortMetrics(
      key: key,
      label: json['label'] as String,
      n: (json['n'] as num).toInt(),
      nPos: (json['n_pos'] as num).toInt(),
      prevalence: (json['prevalence'] as num).toDouble(),
      cholZeroCount: (json['chol_zero_count'] as num).toInt(),
      trestbpsZeroCount: (json['trestbps_zero_count'] as num).toInt(),
      raw: ExternalVariantMetrics.fromJson(json['raw'] as Map<String, dynamic>),
      impossibleZerosAsNan: ExternalVariantMetrics.fromJson(
        json['impossible_zeros_as_nan'] as Map<String, dynamic>,
      ),
      nNeg: (json['n_neg'] as num?)?.toInt(),
      nEligible11: (json['n_eligible_11'] as num?)?.toInt(),
      eligibleNPos: (json['eligible_n_pos'] as num?)?.toInt(),
      eligibleNNeg: (json['eligible_n_neg'] as num?)?.toInt(),
      eligiblePrevalence: _optionalDouble(json['eligible_prevalence']),
      formEligible11: eligRaw is Map<String, dynamic>
          ? ExternalVariantMetrics.fromJson(eligRaw)
          : null,
    );
  }
}

class ExternalValidationMetadata {
  const ExternalValidationMetadata({
    required this.modelEvaluated,
    required this.zeroRetraining,
    required this.cohorts,
  });

  final String modelEvaluated;
  final bool zeroRetraining;
  final Map<String, ExternalCohortMetrics> cohorts;

  factory ExternalValidationMetadata.fromJson(Map<String, dynamic> json) {
    final rawCohorts = json['cohorts'] as Map<String, dynamic>;
    return ExternalValidationMetadata(
      modelEvaluated: json['model_evaluated'] as String,
      zeroRetraining: json['zero_retraining'] as bool,
      cohorts: <String, ExternalCohortMetrics>{
        for (final entry in rawCohorts.entries)
          entry.key: ExternalCohortMetrics.fromJson(
            entry.key,
            entry.value as Map<String, dynamic>,
          ),
      },
    );
  }
}

class LinearModeSpec {
  LinearModeSpec({
    required this.name,
    required this.nInputFeatures,
    required this.numericCols,
    required this.categoricalCols,
    required this.numeric,
    required this.categorical,
    required this.outputFeatures,
    required this.coef,
    required this.intercept,
    this.metadata,
  }) : allowedCategories = <String, Set<double>>{
          for (final col in categoricalCols)
            col: categorical[col]!.categories.toSet(),
        };

  final String name;
  final int nInputFeatures;
  final List<String> numericCols;
  final List<String> categoricalCols;
  final Map<String, NumericStats> numeric;
  final Map<String, CategoricalStats> categorical;
  final List<String> outputFeatures;
  final List<double> coef;
  final double intercept;
  final ModeMetadata? metadata;
  final Map<String, Set<double>> allowedCategories;

  double weightFor(String outputFeature) {
    final idx = outputFeatures.indexOf(outputFeature);
    if (idx < 0) {
      throw HeartValidationException(
        'Output feature "$outputFeature" not found in model "$name".',
      );
    }
    return coef[idx];
  }

  factory LinearModeSpec.fromJson(
    String expectedName,
    Map<String, dynamic> json,
  ) {
    final numericCols = _requireUniqueStringList(
      json['numeric_cols'],
      'Model "$expectedName" numeric_cols',
    );
    final categoricalCols = _requireUniqueStringList(
      json['categorical_cols'],
      'Model "$expectedName" categorical_cols',
    );
    if (numericCols.toSet().intersection(categoricalCols.toSet()).isNotEmpty) {
      throw HeartValidationException(
        'Model "$expectedName" has overlapping numeric_cols and categorical_cols.',
      );
    }
    if (numericCols.length != _kExpectedNumericSet.length ||
        !numericCols.toSet().containsAll(_kExpectedNumericSet)) {
      throw HeartValidationException(
        'Model "$expectedName" numeric_cols $numericCols != expected $_kExpectedNumericSet.',
      );
    }
    final expectedCats = _kExpectedCategoricalSets[expectedName]!;
    if (categoricalCols.length != expectedCats.length ||
        !categoricalCols.toSet().containsAll(expectedCats)) {
      throw HeartValidationException(
        'Model "$expectedName" categorical_cols $categoricalCols != expected $expectedCats.',
      );
    }

    final expectedInputCols = <String>[...numericCols, ...categoricalCols];
    if (json['input_features'] != null) {
      final inFeats = _requireUniqueStringList(
        json['input_features'],
        'Model "$expectedName" input_features',
      );
      if (inFeats.length != expectedInputCols.length ||
          !List<int>.generate(inFeats.length, (i) => i)
              .every((i) => inFeats[i] == expectedInputCols[i])) {
        throw HeartValidationException(
          'Model "$expectedName" input_features $inFeats != $expectedInputCols.',
        );
      }
    }
    if (json['n_input_features'] != null) {
      final nIn = json['n_input_features'];
      if (nIn is! int || nIn != expectedInputCols.length) {
        throw HeartValidationException(
          'Model "$expectedName" n_input_features=$nIn != ${expectedInputCols.length}.',
        );
      }
    }

    final outputFeatures = _requireUniqueStringList(
      json['output_features'],
      'Model "$expectedName" output_features',
    );
    final rawCoef = json['coef'];
    if (rawCoef is! List || rawCoef.isEmpty) {
      throw HeartValidationException(
        'Model "$expectedName" coef must be a non-empty numeric list.',
      );
    }
    final coef = <double>[
      for (var i = 0; i < rawCoef.length; i++)
        _requireFiniteDouble(rawCoef[i], 'Model "$expectedName" coef[$i]'),
    ];
    final intercept =
        _requireFiniteDouble(json['intercept'], 'Model "$expectedName" intercept');

    final rawNum = json['numeric'];
    if (rawNum is! Map<String, dynamic> ||
        rawNum.length != numericCols.length ||
        !numericCols.every(rawNum.containsKey)) {
      throw HeartValidationException(
        'Model "$expectedName" numeric keys mismatch numeric_cols.',
      );
    }
    final numeric = <String, NumericStats>{
      for (final col in numericCols)
        col: NumericStats.fromJson(col, rawNum[col]),
    };

    final rawCat = json['categorical'];
    if (rawCat is! Map<String, dynamic> ||
        rawCat.length != categoricalCols.length ||
        !categoricalCols.every(rawCat.containsKey)) {
      throw HeartValidationException(
        'Model "$expectedName" categorical keys mismatch categorical_cols.',
      );
    }
    final categorical = <String, CategoricalStats>{
      for (final col in categoricalCols)
        col: CategoricalStats.fromJson(col, rawCat[col]),
    };

    final expectedDim = numericCols.length +
        categoricalCols.fold<int>(
          0,
          (sum, col) => sum + categorical[col]!.categories.length,
        );
    if (coef.length != outputFeatures.length || expectedDim != coef.length) {
      throw HeartValidationException(
        'Model "$expectedName" dimension mismatch: coef=${coef.length}, '
        'output_features=${outputFeatures.length}, expected=$expectedDim.',
      );
    }

    // Positional verification catches swapped equal-length names.
    var offset = 0;
    for (final col in numericCols) {
      final expectedNameOut = 'num__$col';
      if (outputFeatures[offset] != expectedNameOut) {
        throw HeartValidationException(
          'Model "$expectedName" output_features[$offset]=${outputFeatures[offset]} != $expectedNameOut.',
        );
      }
      offset += 1;
    }
    for (final col in categoricalCols) {
      final prefix = 'cat__${col}_';
      for (final catVal in categorical[col]!.categories) {
        final featName = outputFeatures[offset];
        if (!featName.startsWith(prefix)) {
          throw HeartValidationException(
            'Model "$expectedName" output_features[$offset]=$featName does not match "$prefix<val>".',
          );
        }
        final parsedSuffix = double.tryParse(featName.substring(prefix.length));
        if (parsedSuffix == null || parsedSuffix != catVal) {
          throw HeartValidationException(
            'Model "$expectedName" output_features[$offset]=$featName != expected category $catVal.',
          );
        }
        offset += 1;
      }
    }

    final metaRaw = json['metadata'];
    return LinearModeSpec(
      name: (json['name'] as String?) ?? expectedName,
      nInputFeatures: (json['n_input_features'] as num?)?.toInt() ??
          expectedInputCols.length,
      numericCols: numericCols,
      categoricalCols: categoricalCols,
      numeric: numeric,
      categorical: categorical,
      outputFeatures: outputFeatures,
      coef: coef,
      intercept: intercept,
      metadata: metaRaw is Map<String, dynamic>
          ? ModeMetadata.fromJson(metaRaw)
          : null,
    );
  }
}

class FeatureContribution {
  const FeatureContribution({
    required this.feature,
    required this.kind,
    required this.rawValue,
    required this.usedValue,
    required this.deltaZ,
    required this.imputed,
    required this.unseen,
    required this.outputFeature,
    this.imputationMethod,
  });

  final String feature;
  final String kind;
  final double? rawValue;
  final double usedValue;
  final double deltaZ;
  final bool imputed;
  final bool unseen;
  final String? outputFeature;
  final String? imputationMethod;
}

class PredictionResult {
  const PredictionResult({
    required this.mode,
    required this.requestedMode,
    required this.probability,
    required this.probabilityAbsent,
    required this.predClass,
    required this.riskBand,
    required this.z,
    required this.intercept,
    required this.contributions,
    required this.imputedCols,
    required this.unseenCols,
    this.evaluationPath = 'strict',
    this.imputationMethods = const <String, String>{},
  });

  final String mode;
  final String requestedMode;
  final double probability;
  final double probabilityAbsent;
  final int predClass;
  final RiskBand riskBand;
  final double z;
  final double intercept;
  final List<FeatureContribution> contributions;
  final List<String> imputedCols;
  final List<String> unseenCols;
  final String evaluationPath;
  final Map<String, String> imputationMethods;

  Map<String, double> contributionMap() => <String, double>{
        for (final c in contributions) c.feature: c.deltaZ,
      };
}

class HeartModel {
  HeartModel({
    required this.schemaVersion,
    required this.format,
    required this.defaultMode,
    required this.lowMax,
    required this.moderateMax,
    required this.models,
    required this.sourceBytes,
    this.externalValidation,
    this.datasetLabel,
    this.sklearnVersion,
  });

  final int schemaVersion;
  final String format;
  final String defaultMode;
  final double lowMax;
  final double moderateMax;
  final Map<String, LinearModeSpec> models;
  final int sourceBytes;
  final ExternalValidationMetadata? externalValidation;
  final String? datasetLabel;
  final String? sklearnVersion;

  LinearModeSpec get full13 => models[kModeFull13]!;
  LinearModeSpec get nonInvasive11 => models[kModeNonInvasive11]!;

  factory HeartModel.fromJsonString(String source) {
    final decoded = jsonDecode(source);
    if (decoded is! Map<String, dynamic>) {
      throw HeartValidationException('Model JSON root must be an object.');
    }
    final byteLen = utf8.encode(source).length;
    return HeartModel.fromJson(decoded, sourceBytes: byteLen);
  }

  factory HeartModel.fromJson(
    Map<String, dynamic> json, {
    int sourceBytes = 0,
  }) {
    final format = json['format'];
    final rawSchemaVersion = json['schema_version'];
    if (format != kExpectedFormat ||
        rawSchemaVersion is! int ||
        rawSchemaVersion != kExpectedSchemaVersion) {
      throw HeartValidationException(
        'Unsupported model schema: format=$format, schema_version=$rawSchemaVersion.',
      );
    }

    final String defaultMode;
    if (json.containsKey('default_mode')) {
      final rawDefaultMode = json['default_mode'];
      if (rawDefaultMode is! String ||
          (rawDefaultMode != kModeFull13 &&
              rawDefaultMode != kModeNonInvasive11)) {
        throw HeartValidationException(
          'Invalid default_mode "$rawDefaultMode".',
        );
      }
      defaultMode = rawDefaultMode;
    } else {
      defaultMode = kModeFull13;
    }

    if (json.containsKey('positive_class')) {
      final pc = json['positive_class'];
      if (pc is! int || pc != 1) {
        throw HeartValidationException(
          'Invalid positive_class "$pc"; expected integer 1.',
        );
      }
    }
    if (json.containsKey('positive_class_label')) {
      final pcl = json['positive_class_label'];
      if (pcl is! String || pcl.trim().toLowerCase() != 'disease') {
        throw HeartValidationException(
          'Invalid positive_class_label "$pcl"; expected "disease".',
        );
      }
    }

    final rawBands = json['risk_bands'];
    if (rawBands is! Map<String, dynamic>) {
      throw HeartValidationException(
        'Model JSON must define numeric risk_bands.low_max and risk_bands.moderate_max.',
      );
    }
    final lowMax = _requireFiniteDouble(rawBands['low_max'], 'risk_bands.low_max');
    final moderateMax =
        _requireFiniteDouble(rawBands['moderate_max'], 'risk_bands.moderate_max');
    if (!(0.0 < lowMax && lowMax < moderateMax && moderateMax < 1.0)) {
      throw HeartValidationException(
        'Invalid risk_bands thresholds: low_max=$lowMax, moderate_max=$moderateMax.',
      );
    }

    final rawModels = json['models'];
    if (rawModels is! Map<String, dynamic>) {
      throw HeartValidationException('Model JSON missing "models" object.');
    }
    for (final key in const [kModeFull13, kModeNonInvasive11]) {
      if (rawModels[key] is! Map<String, dynamic>) {
        throw HeartValidationException('Model JSON missing required "$key" model.');
      }
    }

    final models = <String, LinearModeSpec>{
      kModeFull13: LinearModeSpec.fromJson(
        kModeFull13,
        rawModels[kModeFull13] as Map<String, dynamic>,
      ),
      kModeNonInvasive11: LinearModeSpec.fromJson(
        kModeNonInvasive11,
        rawModels[kModeNonInvasive11] as Map<String, dynamic>,
      ),
    };

    final meta = json['metadata'] as Map<String, dynamic>?;
    final rawExt = meta?['external_validation'];
    return HeartModel(
      schemaVersion: rawSchemaVersion,
      format: format as String,
      defaultMode: defaultMode,
      lowMax: lowMax,
      moderateMax: moderateMax,
      models: models,
      sourceBytes: sourceBytes,
      externalValidation: rawExt is Map<String, dynamic>
          ? ExternalValidationMetadata.fromJson(rawExt)
          : null,
      datasetLabel: meta?['dataset'] as String?,
      sklearnVersion: meta?['sklearn_version'] as String?,
    );
  }

  double? _coerceValue(String col, double? raw, {required bool validate}) {
    if (raw == null) return null;
    if (raw.isNaN) {
      if (validate) {
        throw HeartValidationException("Input '$col' cannot be NaN.");
      }
      return null;
    }
    if (!raw.isFinite) {
      throw HeartValidationException("Input '$col' must be finite, got $raw.");
    }
    return raw;
  }

  void _validateUnknownKeys(Map<String, double?> inputs) {
    final unknown = inputs.keys.where((k) => !kAll13Cols.contains(k)).toList()
      ..sort();
    if (unknown.isNotEmpty) {
      throw HeartValidationException(
        'Unknown clinical input key(s): $unknown. Allowed keys: $kAll13Cols.',
      );
    }
  }

  (double?, double?) _validateOptionalInvasive(
    Map<String, double?> inputs, {
    required bool allowNanMissing,
  }) {
    final caVal = _coerceValue('ca', inputs['ca'], validate: !allowNanMissing);
    final thalVal =
        _coerceValue('thal', inputs['thal'], validate: !allowNanMissing);
    if (!allowNanMissing) {
      final allowedCa = full13.allowedCategories['ca']!;
      if (caVal != null && !allowedCa.contains(caVal)) {
        throw HeartValidationException(
          "Invalid 'ca'=$caVal; allowed values: ${allowedCa.toList()..sort()}.",
        );
      }
      final allowedThal = full13.allowedCategories['thal']!;
      if (thalVal != null && !allowedThal.contains(thalVal)) {
        throw HeartValidationException(
          "Invalid 'thal'=$thalVal; allowed values: ${allowedThal.toList()..sort()}.",
        );
      }
    }
    return (caVal, thalVal);
  }

  /// Strict interactive inference rejecting missing core inputs, unknown keys,
  /// invalid codes, and validate:false.
  PredictionResult predict(
    Map<String, double?> inputs, {
    String mode = kModeAuto,
    bool validate = true,
  }) {
    if (!validate) {
      throw HeartValidationException(
        'validate: false has been removed from interactive predict() for clinical safety. '
        'Use predictResearch() when research imputation or unseen-category parity is required.',
      );
    }
    if (!kValidModes.contains(mode)) {
      throw HeartValidationException(
        'Unknown mode "$mode"; expected one of $kValidModes.',
      );
    }
    _validateUnknownKeys(inputs);
    final (caVal, thalVal) =
        _validateOptionalInvasive(inputs, allowNanMissing: false);

    final String activeMode;
    if (mode == kModeAuto) {
      activeMode =
          (caVal != null && thalVal != null) ? kModeFull13 : kModeNonInvasive11;
    } else if (mode == kModeFull13) {
      if (caVal == null || thalVal == null) {
        throw HeartValidationException(
          "Explicit mode 'full_13' requires both 'ca' and 'thal' to be non-null. "
          "Use mode: 'auto', mode: 'non_invasive_11', or predictResearch().",
        );
      }
      activeMode = kModeFull13;
    } else {
      activeMode = kModeNonInvasive11;
    }

    return _evaluateSpec(
      inputs,
      requestedMode: mode,
      activeMode: activeMode,
      evaluationPath: 'strict',
      allowImputation: false,
      allowUnseen: false,
      enforceBounds: true,
    );
  }

  /// Research/parity inference supporting explicit documented imputation and
  /// unseen categorical handling.
  PredictionResult predictResearch(
    Map<String, double?> inputs, {
    String mode = kModeAuto,
    bool allowImputation = true,
    bool allowUnseen = true,
    bool enforceBounds = false,
  }) {
    if (!kValidModes.contains(mode)) {
      throw HeartValidationException(
        'Unknown mode "$mode"; expected one of $kValidModes.',
      );
    }
    _validateUnknownKeys(inputs);
    final (caVal, thalVal) =
        _validateOptionalInvasive(inputs, allowNanMissing: allowImputation);
    if (!allowUnseen) {
      final allowedCa = full13.allowedCategories['ca']!;
      if (caVal != null && !allowedCa.contains(caVal)) {
        throw HeartValidationException(
          "Invalid 'ca'=$caVal; allowed values: ${allowedCa.toList()..sort()}.",
        );
      }
      final allowedThal = full13.allowedCategories['thal']!;
      if (thalVal != null && !allowedThal.contains(thalVal)) {
        throw HeartValidationException(
          "Invalid 'thal'=$thalVal; allowed values: ${allowedThal.toList()..sort()}.",
        );
      }
    }

    final activeMode = mode == kModeAuto
        ? ((caVal != null && thalVal != null)
            ? kModeFull13
            : kModeNonInvasive11)
        : mode;

    return _evaluateSpec(
      inputs,
      requestedMode: mode,
      activeMode: activeMode,
      evaluationPath: 'research',
      allowImputation: allowImputation,
      allowUnseen: allowUnseen,
      enforceBounds: enforceBounds,
    );
  }

  PredictionResult _evaluateSpec(
    Map<String, double?> inputs, {
    required String requestedMode,
    required String activeMode,
    required String evaluationPath,
    required bool allowImputation,
    required bool allowUnseen,
    required bool enforceBounds,
  }) {
    final spec = models[activeMode]!;
    final contributions = <FeatureContribution>[];
    final imputedCols = <String>[];
    final imputationMethods = <String, String>{};
    final unseenCols = <String>[];
    var offset = 0;

    for (final col in spec.numericCols) {
      final stats = spec.numeric[col]!;
      final rawPresent = inputs.containsKey(col) && inputs[col] != null;
      final rawVal = _coerceValue(col, inputs[col], validate: !allowImputation);
      final double usedVal;
      final bool imputed;
      final String? impMethod;
      if (rawVal == null) {
        if (!allowImputation) {
          final reason = inputs.containsKey(col) ? 'null' : 'missing';
          throw HeartValidationException(
            "Required input '$col' is $reason; strict inference does not impute core inputs.",
          );
        }
        usedVal = stats.median;
        imputed = true;
        impMethod = 'train_median';
        imputedCols.add(col);
        imputationMethods[col] = impMethod;
      } else {
        if (!rawPresent) {
          throw HeartValidationException("Required input '$col' is missing.");
        }
        if (enforceBounds && kNumericBounds.containsKey(col)) {
          final bounds = kNumericBounds[col]!;
          if (rawVal < bounds.min || rawVal > bounds.max) {
            throw HeartValidationException(
              "Input '$col'=$rawVal is outside [${bounds.min}, ${bounds.max}].",
            );
          }
        }
        if (enforceBounds && kIntegerNumericCols.contains(col)) {
          if ((rawVal - rawVal.roundToDouble()).abs() > 1e-9) {
            throw HeartValidationException(
              "Input '$col'=$rawVal must be a whole integer value without decimals.",
            );
          }
        }
        usedVal = rawVal;
        imputed = false;
        impMethod = null;
      }

      final standardized = (usedVal - stats.mean) / stats.scale;
      final deltaZ = spec.coef[offset] * standardized;
      contributions.add(
        FeatureContribution(
          feature: col,
          kind: 'numeric',
          rawValue: rawVal,
          usedValue: usedVal,
          deltaZ: deltaZ,
          imputed: imputed,
          unseen: false,
          outputFeature: spec.outputFeatures[offset],
          imputationMethod: impMethod,
        ),
      );
      offset += 1;
    }

    for (final col in spec.categoricalCols) {
      final cat = spec.categorical[col]!;
      final rawVal = _coerceValue(col, inputs[col], validate: !allowImputation);
      final double usedVal;
      final bool imputed;
      final String? impMethod;
      if (rawVal == null) {
        if (!allowImputation) {
          final reason = inputs.containsKey(col) ? 'null' : 'missing';
          throw HeartValidationException(
            "Required input '$col' is $reason; strict inference does not impute '$activeMode' inputs.",
          );
        }
        usedVal = cat.mode;
        imputed = true;
        impMethod = 'train_mode';
        imputedCols.add(col);
        imputationMethods[col] = impMethod;
      } else {
        usedVal = rawVal;
        imputed = false;
        impMethod = null;
      }

      int? matchedIdx;
      for (var i = 0; i < cat.categories.length; i++) {
        if (usedVal == cat.categories[i]) {
          matchedIdx = i;
          break;
        }
      }

      final double deltaZ;
      final String? outFeature;
      final bool unseen;
      if (matchedIdx != null) {
        deltaZ = spec.coef[offset + matchedIdx];
        outFeature = spec.outputFeatures[offset + matchedIdx];
        unseen = false;
      } else {
        if (!allowUnseen && rawVal != null) {
          throw HeartValidationException(
            "Input '$col'=$rawVal is invalid for mode '$activeMode'; "
            'allowed values: ${cat.categories}.',
          );
        }
        deltaZ = 0.0;
        outFeature = null;
        unseen = true;
        unseenCols.add(col);
      }

      contributions.add(
        FeatureContribution(
          feature: col,
          kind: 'categorical',
          rawValue: rawVal,
          usedValue: usedVal,
          deltaZ: deltaZ,
          imputed: imputed,
          unseen: unseen,
          outputFeature: outFeature,
          imputationMethod: impMethod,
        ),
      );
      offset += cat.categories.length;
    }

    var z = spec.intercept;
    for (final c in contributions) {
      z += c.deltaZ;
    }
    final prob = stableSigmoid(z);

    return PredictionResult(
      mode: activeMode,
      requestedMode: requestedMode,
      probability: prob,
      probabilityAbsent: 1.0 - prob,
      predClass: prob >= 0.5 ? 1 : 0,
      riskBand: classifyRiskBand(
        prob,
        lowMax: lowMax,
        moderateMax: moderateMax,
      ),
      z: z,
      intercept: spec.intercept,
      contributions: List<FeatureContribution>.unmodifiable(contributions),
      imputedCols: List<String>.unmodifiable(imputedCols),
      unseenCols: List<String>.unmodifiable(unseenCols),
      evaluationPath: evaluationPath,
      imputationMethods: Map<String, String>.unmodifiable(imputationMethods),
    );
  }
}
