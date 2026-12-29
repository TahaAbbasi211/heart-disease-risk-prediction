// heart_controller_test.dart
//
// Tests for Stage 2 (invalid-input clearing & localized integer/decimal rules)
// and Stage 3 (fresh-start state, sample provenance, edit tracking, clear, and 5.6% parity).

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:heart_risk_offline/heart_model.dart';
import 'package:heart_risk_offline/presets.dart';
import 'package:heart_risk_offline/ui/heart_controller.dart';

void _enterDefaultProfile(HeartController ctrl) {
  ctrl.ageCtrl.text = kDefaultInputs['age']!.toStringAsFixed(0);
  ctrl.trestbpsCtrl.text = kDefaultInputs['trestbps']!.toStringAsFixed(0);
  ctrl.cholCtrl.text = kDefaultInputs['chol']!.toStringAsFixed(0);
  ctrl.thalachCtrl.text = kDefaultInputs['thalach']!.toStringAsFixed(0);
  ctrl.oldpeakCtrl.text = kDefaultInputs['oldpeak']!.toStringAsFixed(1);
  ctrl.setSex(kDefaultInputs['sex']);
  ctrl.setCp(kDefaultInputs['cp']);
  ctrl.setFbs(kDefaultInputs['fbs']);
  ctrl.setRestecg(kDefaultInputs['restecg']);
  ctrl.setExang(kDefaultInputs['exang']);
  ctrl.setSlope(kDefaultInputs['slope']);
  ctrl.setCa(kDefaultInputs['ca']);
  ctrl.setThal(kDefaultInputs['thal']);
}

void main() {
  late HeartModel model;

  setUpAll(() {
    model = HeartModel.fromJsonString(
      File('assets/model.json').readAsStringSync(),
    );
  });

  test('starts fresh with zero personal risk, null core inputs, and unknown ca/thal', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);

    expect(ctrl.profileOrigin, ProfileOrigin.fresh);
    expect(ctrl.result, isNull);
    expect(ctrl.whatIfResult, isNull);
    expect(ctrl.ca, isNull);
    expect(ctrl.thal, isNull);
    expect(ctrl.hasErrors, isTrue);
    expect(ctrl.hasActiveInvalidErrors, isFalse);
    expect(ctrl.missingRequiredFields.length, 11);
  });

  test('entering canonical Male-55 sample yields 5.6% and tracks provenance cleanly', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);

    _enterDefaultProfile(ctrl);
    expect(ctrl.hasErrors, isFalse);
    expect(ctrl.profileOrigin, ProfileOrigin.custom);
    expect(ctrl.result, isNotNull);
    expect((ctrl.result!.probability * 100).toStringAsFixed(1), '5.6');
    expect(ctrl.result!.probability, closeTo(0.056116, 1e-5));
  });

  test('preset provenance tracks edits and clearProfile wipes everything cleanly', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);

    final lowPreset = kClinicalPresets.first;
    ctrl.applyPreset(lowPreset);
    expect(ctrl.profileOrigin, ProfileOrigin.sample);
    expect(ctrl.activePresetId, lowPreset.id);
    expect(ctrl.editedSampleFields, isEmpty);
    expect(ctrl.result, isNotNull);

    ctrl.ageCtrl.text = '60';
    expect(ctrl.profileOrigin, ProfileOrigin.sampleEdited);
    expect(ctrl.editedSampleFields, equals(<String>['age']));

    ctrl.clearProfile();
    expect(ctrl.profileOrigin, ProfileOrigin.fresh);
    expect(ctrl.activePresetId, isNull);
    expect(ctrl.editedSampleFields, isEmpty);
    expect(ctrl.result, isNull);
    expect(ctrl.whatIfResult, isNull);
    expect(ctrl.ageCtrl.text, isEmpty);
    expect(ctrl.sex, isNull);
    expect(ctrl.ca, isNull);
    expect(ctrl.thal, isNull);
  });

  test('invalid input clears stale result, auto-route, and customized What-If state', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);
    _enterDefaultProfile(ctrl);

    // Enable auto-routing + customized What-If
    ctrl.setCa(null);
    expect(ctrl.result, isNotNull);
    expect(ctrl.isAutoRouted, isTrue);

    ctrl.updateWhatIf(chol: 310, trestbps: 170, maskInvasive: false);
    expect(ctrl.whatIfResult, isNotNull);
    expect(ctrl.whatIfChol, 310);

    // Clear age -> every derived prediction artifact must be invalidated
    ctrl.ageCtrl.text = '';
    expect(ctrl.hasErrors, isTrue);
    expect(ctrl.hasActiveInvalidErrors, isTrue);
    expect(ctrl.fieldErrors.containsKey('age'), isTrue);
    expect(ctrl.result, isNull);
    expect(ctrl.whatIfResult, isNull);
    expect(ctrl.isAutoRouted, isFalse);

    // Restoring valid age rebuilds fresh result and clean baseline What-If
    ctrl.ageCtrl.text = '55';
    expect(ctrl.hasErrors, isFalse);
    expect(ctrl.result, isNotNull);
    expect(ctrl.whatIfResult, isNotNull);
    expect(ctrl.whatIfChol, 240);
    expect(ctrl.whatIfTrestbps, 130);
    expect(ctrl.whatIfResult!.probability, closeTo(ctrl.result!.probability, 1e-12));
  });

  test('integer fields reject decimal values while oldpeak accepts localized decimals', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);
    _enterDefaultProfile(ctrl);

    ctrl.ageCtrl.text = '55.5';
    expect(ctrl.hasErrors, isTrue);
    expect(ctrl.fieldErrors['age']?.errorKey, 'errorMustBeInteger');
    expect(ctrl.result, isNull);

    ctrl.ageCtrl.text = '۵۵';
    ctrl.trestbpsCtrl.text = '١٢٣';
    ctrl.oldpeakCtrl.text = '۱٫۵';
    expect(ctrl.hasErrors, isFalse);
    expect(ctrl.result, isNotNull);

    ctrl.oldpeakCtrl.text = '1,5';
    expect(ctrl.hasErrors, isFalse);
    expect(ctrl.result, isNotNull);
  });

  test('non-numeric and negative inputs are rejected rather than coerced', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);
    _enterDefaultProfile(ctrl);

    for (final bad in const ['12a3', '1,2,3', '1.2.3', '-55']) {
      ctrl.ageCtrl.text = bad;
      expect(ctrl.hasErrors, isTrue, reason: 'Expected error for "$bad"');
      expect(ctrl.result, isNull, reason: 'Expected null result for "$bad"');
    }
  });

  test('round-trip full_13 -> non_invasive_11 -> full_13 preserves ca/thal and exact probabilities', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);
    _enterDefaultProfile(ctrl);
    ctrl.setCa(3.0);
    ctrl.setThal(7.0);

    final expectedFull = model.predict(
      {...kDefaultInputs, 'ca': 3.0, 'thal': 7.0},
      mode: kModeAuto,
    );
    final expectedNi = model.predict(
      {...kDefaultInputs, 'ca': null, 'thal': null},
      mode: kModeNonInvasive11,
    );

    expect(ctrl.result!.mode, kModeFull13);
    expect(ctrl.result!.probability, closeTo(expectedFull.probability, 1e-12));

    ctrl.setModeChoice(kModeNonInvasive11);
    expect(ctrl.result!.mode, kModeNonInvasive11);
    expect(ctrl.result!.probability, closeTo(expectedNi.probability, 1e-12));
    expect(ctrl.ca, 3.0);
    expect(ctrl.thal, 7.0);

    ctrl.setModeChoice(kModeFull13);
    expect(ctrl.ca, 3.0);
    expect(ctrl.thal, 7.0);
    expect(ctrl.result!.mode, kModeFull13);
    expect(ctrl.result!.probability, closeTo(expectedFull.probability, 1e-12));
  });

  test('canToggleWhatIfInvasive tracks mode and ca/thal presence strictly', () {
    final ctrl = HeartController(initialModel: model);
    addTearDown(ctrl.dispose);
    _enterDefaultProfile(ctrl);

    expect(ctrl.canToggleWhatIfInvasive, isTrue);
    expect(ctrl.whatIfMaskInvasive, isFalse);

    // Masking via What-If keeps switch toggleable when baseline has observed ca/thal
    ctrl.updateWhatIf(maskInvasive: true);
    expect(ctrl.canToggleWhatIfInvasive, isTrue);
    expect(ctrl.whatIfMaskInvasive, isTrue);
    ctrl.updateWhatIf(maskInvasive: false);
    expect(ctrl.whatIfMaskInvasive, isFalse);

    // Switching to non_invasive_11 disables toggle and locks maskInvasive=true
    ctrl.setModeChoice(kModeNonInvasive11);
    expect(ctrl.canToggleWhatIfInvasive, isFalse);
    expect(ctrl.whatIfMaskInvasive, isTrue);
    ctrl.updateWhatIf(maskInvasive: false);
    expect(ctrl.whatIfMaskInvasive, isTrue);

    // Setting ca=null in full_13 also disables toggle and locks maskInvasive=true
    ctrl.setModeChoice(kModeFull13);
    expect(ctrl.canToggleWhatIfInvasive, isTrue);
    ctrl.setCa(null);
    expect(ctrl.canToggleWhatIfInvasive, isFalse);
    expect(ctrl.whatIfMaskInvasive, isTrue);
    ctrl.updateWhatIf(maskInvasive: false);
    expect(ctrl.whatIfMaskInvasive, isTrue);
  });
}
