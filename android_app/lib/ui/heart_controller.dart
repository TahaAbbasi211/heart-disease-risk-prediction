// heart_controller.dart
//
// Reactive state controller backing the 3-tab BioVanta Heart V2.0.0 instrument.

import 'package:flutter/material.dart';

import '../heart_model.dart';
import '../input_parsing.dart';
import '../l10n/strings.dart';
import '../presets.dart';

enum ProfileOrigin { fresh, custom, sample, sampleEdited }

class FieldValidationIssue {
  const FieldValidationIssue(this.errorKey, this.params);

  final String errorKey;
  final Map<String, Object> params;
}

class HeartController extends ChangeNotifier {
  HeartController({HeartModel? initialModel}) : _model = initialModel {
    ageCtrl = TextEditingController();
    trestbpsCtrl = TextEditingController();
    cholCtrl = TextEditingController();
    thalachCtrl = TextEditingController();
    oldpeakCtrl = TextEditingController();

    ageCtrl.addListener(_onAgeChanged);
    trestbpsCtrl.addListener(_onTrestbpsChanged);
    cholCtrl.addListener(_onCholChanged);
    thalachCtrl.addListener(_onThalachChanged);
    oldpeakCtrl.addListener(_onOldpeakChanged);

    recompute();
  }

  HeartModel? _model;
  String? _loadError;

  late final TextEditingController ageCtrl;
  late final TextEditingController trestbpsCtrl;
  late final TextEditingController cholCtrl;
  late final TextEditingController thalachCtrl;
  late final TextEditingController oldpeakCtrl;

  double? _sex;
  double? _cp;
  double? _fbs;
  double? _restecg;
  double? _exang;
  double? _slope;
  double? _ca;
  double? _thal;

  String _modeChoice = kModeFull13;
  String? _activePresetId;
  Map<String, double?>? _sampleSnapshot;
  ProfileOrigin _profileOrigin = ProfileOrigin.fresh;
  List<String> _editedSampleFields = const <String>[];
  final Set<String> _touchedFields = <String>{};
  bool _suppressListeners = false;

  final Map<String, FieldValidationIssue> _fieldErrors =
      <String, FieldValidationIssue>{};
  final Map<String, String> _lastFieldTexts = <String, String>{
    'age': '',
    'trestbps': '',
    'chol': '',
    'thalach': '',
    'oldpeak': '',
  };
  PredictionResult? _result;

  // What-If interactive sensitivity state (only modified overrides are stored)
  final Map<String, double> _whatIfOverrides = <String, double>{};
  bool _whatIfManualMaskInvasive = false;
  PredictionResult? _whatIfResult;

  HeartModel? get model => _model;
  String? get loadError => _loadError;
  bool get isReady => _model != null;
  String get modeChoice => _modeChoice;
  String? get activePresetId => _activePresetId;
  ProfileOrigin get profileOrigin => _profileOrigin;
  List<String> get editedSampleFields =>
      List<String>.unmodifiable(_editedSampleFields);

  double? get sex => _sex;
  double? get cp => _cp;
  double? get fbs => _fbs;
  double? get restecg => _restecg;
  double? get exang => _exang;
  double? get slope => _slope;
  double? get ca => _ca;
  double? get thal => _thal;

  Map<String, FieldValidationIssue> get fieldErrors =>
      Map<String, FieldValidationIssue>.unmodifiable(_fieldErrors);
  bool get hasErrors => _fieldErrors.isNotEmpty;

  bool get hasSyntaxOrRangeErrors => _fieldErrors.values.any(
        (i) =>
            i.errorKey != 'errorPleaseEnter' &&
            i.errorKey != 'errorPleaseSelect',
      );

  bool get hasActiveInvalidErrors =>
      hasSyntaxOrRangeErrors || _fieldErrors.keys.any(_touchedFields.contains);

  bool shouldShowInlineError(String col) {
    final issue = _fieldErrors[col];
    if (issue == null) return false;
    if (issue.errorKey != 'errorPleaseEnter' &&
        issue.errorKey != 'errorPleaseSelect') {
      return true;
    }
    return _touchedFields.contains(col);
  }

  List<String> get missingRequiredFields => <String>[
        for (final col in kCore11Cols)
          if (_fieldErrors[col]?.errorKey == 'errorPleaseEnter' ||
              _fieldErrors[col]?.errorKey == 'errorPleaseSelect')
            col,
      ];

  PredictionResult? get result => _result;

  bool get isAutoRouted =>
      _modeChoice == kModeFull13 &&
      _result != null &&
      _result!.mode == kModeNonInvasive11;

  double _baselineWhatIfDefault(String col) {
    final isDecimal = col == 'oldpeak';
    final ctrl = _ctrlFor(col);
    final parsed =
        parseLocalizedNumber(ctrl.text, allowDecimal: isDecimal) ??
            kDefaultInputs[col]!;
    final b = kNumericBounds[col]!;
    return parsed.clamp(b.min, b.max).toDouble();
  }

  TextEditingController _ctrlFor(String col) {
    switch (col) {
      case 'age':
        return ageCtrl;
      case 'trestbps':
        return trestbpsCtrl;
      case 'chol':
        return cholCtrl;
      case 'thalach':
        return thalachCtrl;
      case 'oldpeak':
        return oldpeakCtrl;
      default:
        throw ArgumentError.value(col, 'col', 'Unknown text controller field');
    }
  }

  static double _normalizeWhatIfVal(String col, double val) {
    final b = kNumericBounds[col]!;
    final clamped = val.clamp(b.min, b.max).toDouble();
    if (col == 'oldpeak') {
      return (clamped * 10.0).round() / 10.0;
    }
    return clamped.roundToDouble();
  }

  double get whatIfTrestbps =>
      _whatIfOverrides['trestbps'] ?? _baselineWhatIfDefault('trestbps');
  double get whatIfChol =>
      _whatIfOverrides['chol'] ?? _baselineWhatIfDefault('chol');
  double get whatIfThalach =>
      _whatIfOverrides['thalach'] ?? _baselineWhatIfDefault('thalach');
  double get whatIfOldpeak =>
      _whatIfOverrides['oldpeak'] ?? _baselineWhatIfDefault('oldpeak');
  Map<String, double> get whatIfOverrides =>
      Map<String, double>.unmodifiable(_whatIfOverrides);
  bool get isWhatIfInvasiveForced => !canToggleWhatIfInvasive;
  bool get whatIfManualMaskInvasive => _whatIfManualMaskInvasive;
  bool get whatIfMaskInvasive =>
      !canToggleWhatIfInvasive || _whatIfManualMaskInvasive;
  bool get canToggleWhatIfInvasive =>
      _modeChoice == kModeFull13 && _ca != null && _thal != null;
  PredictionResult? get whatIfResult => _whatIfResult;

  void setModel(HeartModel model) {
    _model = model;
    _loadError = null;
    recompute();
  }

  void setLoadError(String err) {
    _loadError = err;
    notifyListeners();
  }

  static String _fmtNum(String col, double val) {
    if (col == 'oldpeak') {
      final r1 = (val * 10.0).roundToDouble() / 10.0;
      if ((val - r1).abs() > 1e-6) {
        return val.toString();
      }
      return val.toStringAsFixed(1);
    }
    return val.toStringAsFixed(0);
  }

  void _onAgeChanged() => _handleTextChange('age');
  void _onTrestbpsChanged() => _handleTextChange('trestbps');
  void _onCholChanged() => _handleTextChange('chol');
  void _onThalachChanged() => _handleTextChange('thalach');
  void _onOldpeakChanged() => _handleTextChange('oldpeak');

  void _handleTextChange(String col) {
    if (_suppressListeners) return;
    final currentText = _ctrlFor(col).text;
    // Ignore pure cursor / selection changes that do not alter text content.
    if (_lastFieldTexts[col] == currentText) return;
    _lastFieldTexts[col] = currentText;
    _touchedFields.add(col);
    recompute();
  }

  void setModeChoice(String mode) {
    if (_modeChoice == mode) return;
    _modeChoice = mode;
    recompute();
  }

  void setSex(double? v) {
    _sex = v;
    _touchedFields.add('sex');
    recompute();
  }

  void setCp(double? v) {
    _cp = v;
    _touchedFields.add('cp');
    recompute();
  }

  void setFbs(double? v) {
    _fbs = v;
    _touchedFields.add('fbs');
    recompute();
  }

  void setRestecg(double? v) {
    _restecg = v;
    _touchedFields.add('restecg');
    recompute();
  }

  void setExang(double? v) {
    _exang = v;
    _touchedFields.add('exang');
    recompute();
  }

  void setSlope(double? v) {
    _slope = v;
    _touchedFields.add('slope');
    recompute();
  }

  void setCa(double? v) {
    _ca = v;
    _touchedFields.add('ca');
    recompute();
  }

  void setThal(double? v) {
    _thal = v;
    _touchedFields.add('thal');
    recompute();
  }

  void applyPreset(ClinicalPreset preset) {
    _suppressListeners = true;
    try {
      final p = preset.inputs;
      ageCtrl.text = _fmtNum('age', p['age']!);
      trestbpsCtrl.text = _fmtNum('trestbps', p['trestbps']!);
      cholCtrl.text = _fmtNum('chol', p['chol']!);
      thalachCtrl.text = _fmtNum('thalach', p['thalach']!);
      oldpeakCtrl.text = _fmtNum('oldpeak', p['oldpeak']!);
      _lastFieldTexts['age'] = ageCtrl.text;
      _lastFieldTexts['trestbps'] = trestbpsCtrl.text;
      _lastFieldTexts['chol'] = cholCtrl.text;
      _lastFieldTexts['thalach'] = thalachCtrl.text;
      _lastFieldTexts['oldpeak'] = oldpeakCtrl.text;
      _sex = p['sex'];
      _cp = p['cp'];
      _fbs = p['fbs'];
      _restecg = p['restecg'];
      _exang = p['exang'];
      _slope = p['slope'];
      _ca = p['ca'];
      _thal = p['thal'];
      _modeChoice = preset.expectedMode;
      _activePresetId = preset.id;
      _sampleSnapshot = Map<String, double?>.from(p);
      _profileOrigin = ProfileOrigin.sample;
      _editedSampleFields = const <String>[];
      _touchedFields.clear();
      _whatIfOverrides.clear();
      _whatIfManualMaskInvasive = false;
    } finally {
      _suppressListeners = false;
    }
    recompute();
  }

  /// Clears all clinical inputs, sample provenance, and derived calculations.
  void clearProfile() {
    _suppressListeners = true;
    try {
      ageCtrl.clear();
      trestbpsCtrl.clear();
      cholCtrl.clear();
      thalachCtrl.clear();
      oldpeakCtrl.clear();
      _lastFieldTexts.updateAll((_, _) => '');
      _sex = null;
      _cp = null;
      _fbs = null;
      _restecg = null;
      _exang = null;
      _slope = null;
      _ca = null;
      _thal = null;
      _modeChoice = kModeFull13;
      _activePresetId = null;
      _sampleSnapshot = null;
      _profileOrigin = ProfileOrigin.fresh;
      _editedSampleFields = const <String>[];
      _touchedFields.clear();
      _whatIfOverrides.clear();
      _whatIfManualMaskInvasive = false;
      _result = null;
      _whatIfResult = null;
    } finally {
      _suppressListeners = false;
    }
    recompute();
  }

  void _applyWhatIfSliderOverride(String col, double rawVal) {
    final norm = _normalizeWhatIfVal(col, rawVal);
    final base = _baselineWhatIfDefault(col);
    if ((norm - base).abs() < 1e-9) {
      _whatIfOverrides.remove(col);
    } else {
      _whatIfOverrides[col] = norm;
    }
  }

  void updateWhatIf({
    double? trestbps,
    double? chol,
    double? thalach,
    double? oldpeak,
    bool? maskInvasive,
  }) {
    if (hasErrors || _result == null) {
      _whatIfOverrides.clear();
      _whatIfManualMaskInvasive = false;
      _whatIfResult = null;
      notifyListeners();
      return;
    }
    if (trestbps != null) _applyWhatIfSliderOverride('trestbps', trestbps);
    if (chol != null) _applyWhatIfSliderOverride('chol', chol);
    if (thalach != null) _applyWhatIfSliderOverride('thalach', thalach);
    if (oldpeak != null) _applyWhatIfSliderOverride('oldpeak', oldpeak);
    if (maskInvasive != null && canToggleWhatIfInvasive) {
      _whatIfManualMaskInvasive = maskInvasive;
    }
    _recomputeWhatIfOnly();
    notifyListeners();
  }

  void resetWhatIf() {
    _whatIfOverrides.clear();
    _whatIfManualMaskInvasive = false;
    if (hasErrors || _result == null) {
      _whatIfResult = null;
      notifyListeners();
      return;
    }
    _recomputeWhatIfOnly();
    notifyListeners();
  }

  double? _parseField(
    String col,
    TextEditingController ctrl, {
    required bool isInteger,
  }) {
    final raw = ctrl.text;
    if (raw.trim().isEmpty) {
      _fieldErrors[col] = FieldValidationIssue('errorPleaseEnter', {'field': col});
      return null;
    }
    final parsed = parseLocalizedNumber(raw, allowDecimal: !isInteger);
    if (parsed == null) {
      if (isInteger && parseLocalizedNumber(raw, allowDecimal: true) != null) {
        _fieldErrors[col] =
            FieldValidationIssue('errorMustBeInteger', {'field': col});
      } else {
        _fieldErrors[col] =
            FieldValidationIssue('errorNotANumber', {'field': col});
      }
      return null;
    }
    final b = kNumericBounds[col]!;
    if (parsed < b.min || parsed > b.max) {
      _fieldErrors[col] = FieldValidationIssue('errorOutOfRange', {
        'field': col,
        'min': b.min.toStringAsFixed(0),
        'max': b.max.toStringAsFixed(0),
      });
      return null;
    }
    return parsed;
  }

  double? _requireChoice(String col, double? val) {
    if (val == null) {
      _fieldErrors[col] =
          FieldValidationIssue('errorPleaseSelect', {'field': col});
      return null;
    }
    return val;
  }

  void _updateProvenance() {
    final snap = _sampleSnapshot;
    if (snap != null) {
      final current = <String, double?>{
        'age': parseLocalizedNumber(ageCtrl.text, allowDecimal: false),
        'sex': _sex,
        'cp': _cp,
        'trestbps': parseLocalizedNumber(trestbpsCtrl.text, allowDecimal: false),
        'chol': parseLocalizedNumber(cholCtrl.text, allowDecimal: false),
        'fbs': _fbs,
        'restecg': _restecg,
        'thalach': parseLocalizedNumber(thalachCtrl.text, allowDecimal: false),
        'exang': _exang,
        'oldpeak': parseLocalizedNumber(oldpeakCtrl.text, allowDecimal: true),
        'slope': _slope,
        'ca': _ca,
        'thal': _thal,
      };
      final rawTexts = <String, String>{
        'age': ageCtrl.text.trim(),
        'trestbps': trestbpsCtrl.text.trim(),
        'chol': cholCtrl.text.trim(),
        'thalach': thalachCtrl.text.trim(),
        'oldpeak': oldpeakCtrl.text.trim(),
      };
      final edited = <String>[];
      for (final col in kAll13Cols) {
        final orig = snap[col];
        final cur = current[col];
        if (rawTexts.containsKey(col)) {
          if (cur == null || orig == null || (cur - orig).abs() > 1e-9) {
            edited.add(col);
          }
        } else {
          if (cur != orig) {
            edited.add(col);
          }
        }
      }
      _editedSampleFields = edited;
      _profileOrigin =
          edited.isEmpty ? ProfileOrigin.sample : ProfileOrigin.sampleEdited;
      return;
    }

    _editedSampleFields = const <String>[];
    final hasAny = ageCtrl.text.trim().isNotEmpty ||
        trestbpsCtrl.text.trim().isNotEmpty ||
        cholCtrl.text.trim().isNotEmpty ||
        thalachCtrl.text.trim().isNotEmpty ||
        oldpeakCtrl.text.trim().isNotEmpty ||
        _sex != null ||
        _cp != null ||
        _fbs != null ||
        _restecg != null ||
        _exang != null ||
        _slope != null ||
        _ca != null ||
        _thal != null;
    _profileOrigin = hasAny ? ProfileOrigin.custom : ProfileOrigin.fresh;
  }

  Map<String, double?>? _buildCurrentInputs() {
    _fieldErrors.clear();
    final age = _parseField('age', ageCtrl, isInteger: true);
    final trestbps = _parseField('trestbps', trestbpsCtrl, isInteger: true);
    final chol = _parseField('chol', cholCtrl, isInteger: true);
    final thalach = _parseField('thalach', thalachCtrl, isInteger: true);
    final oldpeak = _parseField('oldpeak', oldpeakCtrl, isInteger: false);
    final sex = _requireChoice('sex', _sex);
    final cp = _requireChoice('cp', _cp);
    final fbs = _requireChoice('fbs', _fbs);
    final restecg = _requireChoice('restecg', _restecg);
    final exang = _requireChoice('exang', _exang);
    final slope = _requireChoice('slope', _slope);
    if (_fieldErrors.isNotEmpty) return null;

    return <String, double?>{
      'age': age,
      'sex': sex,
      'cp': cp,
      'trestbps': trestbps,
      'chol': chol,
      'fbs': fbs,
      'restecg': restecg,
      'thalach': thalach,
      'exang': exang,
      'oldpeak': oldpeak,
      'slope': slope,
      'ca': _modeChoice == kModeFull13 ? _ca : null,
      'thal': _modeChoice == kModeFull13 ? _thal : null,
    };
  }

  void recompute() {
    _updateProvenance();
    final inputs = _buildCurrentInputs();
    final mdl = _model;
    if (mdl == null) {
      _result = null;
      _whatIfResult = null;
      notifyListeners();
      return;
    }
    if (inputs == null) {
      // Invalidate every derived prediction and What-If artifact simultaneously.
      _result = null;
      _whatIfResult = null;
      _whatIfOverrides.clear();
      _whatIfManualMaskInvasive = false;
      notifyListeners();
      return;
    }
    final requestedMode =
        _modeChoice == kModeFull13 ? kModeAuto : kModeNonInvasive11;
    _result = mdl.predict(inputs, mode: requestedMode, validate: true);
    _recomputeWhatIfOnly(baselineInputs: inputs);
    notifyListeners();
  }

  void _recomputeWhatIfOnly({Map<String, double?>? baselineInputs}) {
    final mdl = _model;
    if (mdl == null) return;
    final base = baselineInputs ?? _buildCurrentInputs();
    if (base == null) return;

    final sim = Map<String, double?>.from(base);
    for (final entry in _whatIfOverrides.entries) {
      sim[entry.key] = entry.value;
    }
    final bool effectiveMask = whatIfMaskInvasive;
    if (effectiveMask) {
      sim['ca'] = null;
      sim['thal'] = null;
    }

    final reqMode = effectiveMask
        ? kModeNonInvasive11
        : (_modeChoice == kModeFull13 && sim['ca'] != null && sim['thal'] != null
            ? kModeAuto
            : kModeNonInvasive11);
    _whatIfResult = mdl.predict(sim, mode: reqMode, validate: true);
  }

  String formatIssue(AppStrings s, FieldValidationIssue issue) {
    final resolved = <String, Object>{
      for (final entry in issue.params.entries)
        entry.key: entry.key == 'field'
            ? s.s(entry.value as String)
            : entry.value,
    };
    return s.sf(issue.errorKey, resolved);
  }

  String formatContributionValue(AppStrings s, FeatureContribution c) {
    if (c.imputed) return s.s('unknownOption');
    final v = c.usedValue;
    switch (c.feature) {
      case 'sex':
        return _optLabel(s, kSexOptions, v);
      case 'cp':
        return _optLabel(s, kCpOptions, v);
      case 'fbs':
        return _optLabel(s, kFbsOptions, v);
      case 'restecg':
        return _optLabel(s, kRestecgOptions, v);
      case 'exang':
        return _optLabel(s, kExangOptions, v);
      case 'slope':
        return _optLabel(s, kSlopeOptions, v);
      case 'thal':
        final opt = kThalOptions.where((o) => o.code == v).firstOrNull;
        return opt != null ? '${s.s(opt.key)} (${v.toInt()})' : v.toString();
      case 'ca':
        return v.toStringAsFixed(0);
      case 'oldpeak':
        final r1 = (v * 10.0).roundToDouble() / 10.0;
        return (v - r1).abs() > 1e-6 ? v.toStringAsFixed(2) : v.toStringAsFixed(1);
      default:
        return v.toStringAsFixed(0);
    }
  }

  String _optLabel(
    AppStrings s,
    List<({String key, double code})> options,
    double v,
  ) {
    final opt = options.where((o) => o.code == v).firstOrNull;
    return opt != null ? s.s(opt.key) : v.toString();
  }

  @override
  void dispose() {
    ageCtrl.removeListener(_onAgeChanged);
    trestbpsCtrl.removeListener(_onTrestbpsChanged);
    cholCtrl.removeListener(_onCholChanged);
    thalachCtrl.removeListener(_onThalachChanged);
    oldpeakCtrl.removeListener(_onOldpeakChanged);
    ageCtrl.dispose();
    trestbpsCtrl.dispose();
    cholCtrl.dispose();
    thalachCtrl.dispose();
    oldpeakCtrl.dispose();
    super.dispose();
  }
}
