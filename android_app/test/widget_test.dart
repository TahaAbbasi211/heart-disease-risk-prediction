// widget_test.dart
//
// End-to-end UI tests for BIOVANTA · HEART V2.0.0:
//   * Fresh start (zero prefilled personal percentage, ca/thal Unknown)
//   * Obsidian Dark <-> Clinical Paper Light toggle
//   * 4 clinical presets + provenance banner + edit tracking + clear/start fresh
//   * Dual-mode toggle + unknown ca/thal auto-routing banner
//   * Explain tab (equation, Δz chart, What-If sensitivity, collinearity caveat)
//   * Lab & Info tab (dynamic 10x5 CV + external UCI validation tables)
//   * Invalid-input clearing across Assess & Explain in EN and FA
//   * 360x640 at 1.3x text scale overflow checks in EN and FA across all 3 tabs

import 'dart:convert';
import 'dart:io';
import 'dart:ui' show SemanticsAction, Tristate;

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:heart_risk_offline/heart_model.dart';
import 'package:heart_risk_offline/l10n/strings.dart';
import 'package:heart_risk_offline/main.dart';
import 'package:heart_risk_offline/presets.dart';
import 'package:heart_risk_offline/ui/instrument_shell.dart';
import 'package:heart_risk_offline/ui/theme.dart';
import 'package:heart_risk_offline/ui/widgets/probability_gauge.dart';

void main() {
  late HeartModel model;

  setUpAll(() {
    model = HeartModel.fromJsonString(
      File('assets/model.json').readAsStringSync(),
    );
  });

  tearDown(() {
    appLocaleNotifier.value = const Locale('en');
    appThemeModeNotifier.value = ThemeMode.dark;
  });

  testWidgets('theme toggle switches Obsidian Dark <-> Clinical Paper Light',
      (tester) async {
    await tester.pumpWidget(HeartRiskApp(model: model));
    await tester.pumpAndSettle();

    var pal = BioVantaPalette.of(
      tester.element(find.byKey(const ValueKey('hero_fresh_card'))),
    );
    expect(pal.isDark, isTrue);

    await tester.tap(find.byKey(const ValueKey('btn_theme_toggle')));
    await tester.pumpAndSettle();

    pal = BioVantaPalette.of(
      tester.element(find.byKey(const ValueKey('hero_fresh_card'))),
    );
    expect(pal.isDark, isFalse);
  });

  testWidgets('fresh start, presets provenance, edit tracking, clear, and auto-routing',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    await tester.pumpWidget(HeartRiskApp(model: model));
    await tester.pumpAndSettle();

    // Fresh launch: no personal result percentage shown yet
    expect(find.byKey(const ValueKey('hero_fresh_card')), findsOneWidget);
    expect(find.byKey(const ValueKey('hero_result_card')), findsNothing);
    expect(find.text('5.6%'), findsNothing);
    expect(find.byKey(const ValueKey('banner_auto_route')), findsNothing);

    // Preset: High-risk Non-Invasive 11 -> 94.5%, Non-Invasive 11 mode + provenance banner
    final deckScrollable = find.descendant(
      of: find.byKey(const ValueKey('preset_deck')),
      matching: find.byType(Scrollable),
    );
    Future<void> scrollDeckTo(Finder target) async {
      for (var i = 0; i < 12; i++) {
        if (target.evaluate().isNotEmpty) {
          final cx = tester.getRect(target).center.dx;
          if (cx >= 32 && cx <= 398) return;
          await tester.drag(deckScrollable, Offset(cx < 32 ? 220.0 : -220.0, 0));
        } else {
          await tester.drag(deckScrollable, const Offset(-220.0, 0));
        }
        await tester.pumpAndSettle();
      }
    }

    final highNiPreset =
        find.byKey(const ValueKey('preset_high_risk_non_invasive'));
    await scrollDeckTo(highNiPreset);
    await tester.tap(highNiPreset);
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('hero_result_card')), findsOneWidget);
    expect(find.text('94.5%'), findsOneWidget);
    expect(find.byKey(const ValueKey('banner_sample_provenance')), findsOneWidget);
    expect(find.textContaining('Illustrative sample active'), findsOneWidget);

    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('non_invasive_omitted_note')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(
      find.byKey(const ValueKey('non_invasive_omitted_note')),
      findsOneWidget,
    );

    // Scroll preset deck clearly above bottom dock and choose High-risk Full 13 -> 99.7%
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('preset_deck')),
      -300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await Scrollable.ensureVisible(
      tester.element(find.byKey(const ValueKey('preset_deck'))),
      alignment: 0.35,
    );
    await tester.pumpAndSettle();

    final highFullPreset = find.byKey(const ValueKey('preset_high_risk_full'));
    await scrollDeckTo(highFullPreset);
    await tester.tap(highFullPreset);
    await tester.pumpAndSettle();
    expect(find.text('99.7%'), findsOneWidget);

    // Set ca = Not tested / Unknown in Full Clinical mode -> auto-route + edited-sample provenance
    final caFinder = find.byKey(const ValueKey('field_ca'));
    await tester.scrollUntilVisible(
      caFinder,
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.ensureVisible(caFinder);
    await tester.pumpAndSettle();
    await tester.tap(caFinder);
    await tester.pumpAndSettle();
    await tester.tap(find.text('Not tested / Unknown').last);
    await tester.pumpAndSettle();

    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('disclaimer_card')),
      -350.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('banner_auto_route')), findsOneWidget);
    expect(find.text('Non-Invasive 11'), findsOneWidget);
    expect(find.textContaining('Sample edited'), findsOneWidget);

    // Clear All & Start Fresh wipes sample, provenance, and calculated result
    final clearBtn = find.byKey(const ValueKey('btn_clear_profile'));
    await tester.scrollUntilVisible(
      clearBtn,
      250.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.ensureVisible(clearBtn);
    await tester.tap(clearBtn);
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('disclaimer_card')),
      -300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('hero_fresh_card')), findsOneWidget);
    expect(find.byKey(const ValueKey('hero_result_card')), findsNothing);
    expect(find.byKey(const ValueKey('banner_sample_provenance')), findsNothing);
  });

  testWidgets('Explain and Lab & Info tabs render dynamic content in EN and FA',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    await tester.pumpWidget(HeartRiskApp(model: model));
    await tester.pumpAndSettle();

    // Fresh state on Explain shows fresh guidance instead of fake equation
    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('explain_fresh_card')), findsOneWidget);
    expect(find.byKey(const ValueKey('explain_equation_card')), findsNothing);

    // Load preset on Assess then check Explain tab
    await tester.tap(find.byKey(const ValueKey('nav_assess')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('preset_low_risk')));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('explain_equation_card')), findsOneWidget);
    expect(find.textContaining('intercept (-'), findsOneWidget);
    expect(find.byKey(const ValueKey('explain_chart_card')), findsOneWidget);
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('explain_what_if_card')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.byKey(const ValueKey('explain_what_if_card')), findsOneWidget);

    // Switch to Lab & Info tab
    await tester.tap(find.byKey(const ValueKey('nav_lab')));
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('lab_internal_card')), findsOneWidget);
    await tester.scrollUntilVisible(
      find.textContaining('0.914 ± 0.032 [0.847, 0.964]'),
      200.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.textContaining('0.914 ± 0.032 [0.847, 0.964]'), findsOneWidget);
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('lab_external_card')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.byKey(const ValueKey('lab_external_card')), findsOneWidget);
    expect(find.text('Hungarian'), findsOneWidget);

    // Switch language inside Lab & Info tab to Persian
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('chip_lang_fa')),
      -300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('chip_lang_fa')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.text('مجارستان'),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.text('مجارستان'), findsOneWidget);
    expect(find.text('سوئیس'), findsOneWidget);
  });

  testWidgets('zero layout overflow at 360x640 dp with textScale 1.3 across EN & FA',
      (tester) async {
    Future<void> verifyNoOverflow(String lang) async {
      appLocaleNotifier.value = Locale(lang);
      await tester.binding.setSurfaceSize(const Size(360, 640));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(textScaler: TextScaler.linear(1.3)),
          child: HeartRiskApp(key: ValueKey('overflow_$lang'), model: model),
        ),
      );
      await tester.pumpAndSettle();

      // Check fresh state across all 3 tabs
      for (final navKey in const ['nav_explain', 'nav_lab', 'nav_assess']) {
        await tester.tap(find.byKey(ValueKey(navKey)));
        await tester.pumpAndSettle();
      }

      // Also check sample-loaded state across all 3 tabs
      final lowPreset = find.byKey(const ValueKey('preset_low_risk'));
      await tester.scrollUntilVisible(
        lowPreset,
        180.0,
        scrollable: find.byType(Scrollable).first,
      );
      await Scrollable.ensureVisible(
        tester.element(lowPreset),
        alignment: 0.35,
      );
      await tester.pumpAndSettle();
      await tester.tap(lowPreset);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('banner_sample_provenance')),
        -180.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('banner_sample_provenance')), findsOneWidget);
      for (final navKey in const ['nav_explain', 'nav_lab', 'nav_assess']) {
        await tester.tap(find.byKey(ValueKey(navKey)));
        await tester.pumpAndSettle();
      }
    }

    await verifyNoOverflow('en');
    await verifyNoOverflow('fa');
  });

  testWidgets('invalid input clears stale results across Assess and Explain in EN and FA',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    Future<void> runFlow(String lang) async {
      appLocaleNotifier.value = Locale(lang);
      await tester.pumpWidget(HeartRiskApp(key: ValueKey('app_$lang'), model: model));
      await tester.pumpAndSettle();

      // Tap Low-Risk preset explicitly so all 13 inputs are valid
      await tester.tap(find.byKey(const ValueKey('preset_low_risk')));
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('hero_result_card')), findsOneWidget);

      // Customize What-If slider before introducing an input error
      await tester.tap(find.byKey(const ValueKey('nav_explain')));
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('explain_equation_card')), findsOneWidget);
      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('switch_what_if_invasive')),
        300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const ValueKey('switch_what_if_invasive')));
      await tester.pumpAndSettle();

      // Back to Assess and enter invalid negative/corrupted values into age
      await tester.tap(find.byKey(const ValueKey('nav_assess')));
      await tester.pumpAndSettle();

      final ageFinder = find.byKey(const ValueKey('field_age'));
      await tester.scrollUntilVisible(
        ageFinder,
        240.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();

      // Enter malformed/ambiguous strings: none may strip characters into valid numbers
      for (final bad in const ['-55', '12a3', '1,2,3', '1.2.3', '55.5']) {
        await tester.enterText(ageFinder, bad);
        await tester.pumpAndSettle();
        expect(find.byKey(const ValueKey('hero_result_card')), findsNothing,
            reason: 'Expected cleared result for "$bad"');
      }

      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('disclaimer_card')),
        -350.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('hero_result_card')), findsNothing);
      expect(find.byKey(const ValueKey('hero_invalid_card')), findsOneWidget);

      // Open Explain tab while invalid: must show input-fix guidance, NOT loading message
      await tester.tap(find.byKey(const ValueKey('nav_explain')));
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('explain_equation_card')), findsNothing);
      expect(find.byKey(const ValueKey('explain_chart_card')), findsNothing);
      expect(find.byKey(const ValueKey('explain_what_if_card')), findsNothing);
      expect(find.text('Loading on-device model...'), findsNothing);
      expect(find.text('مدل در حال بارگذاری است، لطفاً کمی صبر کنید...'), findsNothing);
      expect(find.byKey(const ValueKey('explain_invalid_card')), findsOneWidget);

      // Return and fix with Persian/Arabic digits and comma/٫ decimal
      await tester.tap(find.byKey(const ValueKey('nav_assess')));
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        ageFinder,
        240.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.enterText(ageFinder, '۵۵');
      await tester.enterText(find.byKey(const ValueKey('field_trestbps')), '١٢٣');
      final oldpeakFinder = find.byKey(const ValueKey('field_oldpeak'));
      await tester.scrollUntilVisible(
        oldpeakFinder,
        240.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.enterText(oldpeakFinder, '۱٫۵');
      await tester.pumpAndSettle();

      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('disclaimer_card')),
        -400.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('hero_result_card')), findsOneWidget);
      expect(find.byKey(const ValueKey('hero_invalid_card')), findsNothing);

      // Verify "1,5" in oldpeak produces identical result as "۱٫۵" and What-If reset cleanly
      final lowBase = kClinicalPresets.first.inputs;
      final expectedProb = model.predict({
        ...lowBase,
        'age': 55.0,
        'trestbps': 123.0,
        'oldpeak': 1.5,
      }).probability;
      final expectedPct = '${(expectedProb * 100).toStringAsFixed(1)}%';
      expect(find.text(expectedPct), findsOneWidget);

      await tester.scrollUntilVisible(
        oldpeakFinder,
        300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.enterText(oldpeakFinder, '1,5');
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('disclaimer_card')),
        -400.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(find.text(expectedPct), findsOneWidget);

      // Explain tab What-If must reflect fresh baseline (maskInvasive == false -> Delta +0.0 percentage points)
      await tester.tap(find.byKey(const ValueKey('nav_explain')));
      await tester.pumpAndSettle();
      expect(find.byKey(const ValueKey('explain_equation_card')), findsOneWidget);
      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('explain_what_if_card')),
        300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: find.byKey(const ValueKey('what_if_delta_box')),
          matching: find.text('+0.0'),
        ),
        findsOneWidget,
      );
      expect(
        find.text(lang == 'fa' ? 'واحد درصد' : 'percentage points'),
        findsOneWidget,
      );
    }

    await runFlow('en');
    await runFlow('fa');
  });

  testWidgets(
      'experimental risk_bands (0.25 / 0.75) and model weights update gauge & EN/FA text',
      (tester) async {
    final raw = jsonDecode(File('assets/model.json').readAsStringSync())
        as Map<String, dynamic>;
    raw['risk_bands'] = <String, dynamic>{
      'low_max': 0.25,
      'moderate_max': 0.75,
      'note': 'Experimental test bands.',
    };
    final expModel = HeartModel.fromJson(raw);

    String signed(double v) =>
        '${v >= 0 ? '+' : ''}${v.toStringAsFixed(4)}';
    final ca0Str = signed(expModel.full13.weightFor('cat__ca_0.0'));
    final thal3Str = signed(expModel.full13.weightFor('cat__thal_3.0'));
    final ageFullStr = signed(expModel.full13.weightFor('num__age'));
    final ageNiStr = signed(expModel.nonInvasive11.weightFor('num__age'));

    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    Future<void> verifyLang(String lang) async {
      appLocaleNotifier.value = Locale(lang);
      await tester.pumpWidget(
        HeartRiskApp(key: ValueKey('exp_$lang'), model: expModel),
      );
      await tester.pumpAndSettle();

      // Load Moderate preset (~56.2%) -> must use Moderate band (25%-75%)
      final modPreset = find.byKey(const ValueKey('preset_moderate_risk'));
      await tester.tap(modPreset);
      await tester.pumpAndSettle();

      final gauge = tester.widget<ProbabilityGauge>(find.byType(ProbabilityGauge));
      expect(gauge.lowMax, closeTo(0.25, 1e-12));
      expect(gauge.moderateMax, closeTo(0.75, 1e-12));
      expect(gauge.riskBand, RiskBand.moderate);

      if (lang == 'en') {
        expect(find.text('Moderate risk band (25%–75%)'), findsOneWidget);
        expect(find.textContaining('<25% lower, 25–75% moderate, ≥75% higher'),
            findsOneWidget);
        expect(find.textContaining('50% (0.50)'), findsOneWidget);
      } else {
        expect(find.text('ریسک متوسط (25%–75%)'), findsOneWidget);
        expect(find.textContaining('<25% کمتر، 25–75% متوسط، ≥75% بالاتر'),
            findsOneWidget);
        expect(find.textContaining('۵۰٪ (0.50)'), findsOneWidget);
      }

      // Trigger auto-route and check dynamic model weights in autoRouteBanner
      final caFinder = find.byKey(const ValueKey('field_ca'));
      await tester.scrollUntilVisible(
        caFinder,
        300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.ensureVisible(caFinder);
      await tester.pumpAndSettle();
      await tester.tap(caFinder);
      await tester.pumpAndSettle();
      final unknownLabel = lang == 'en'
          ? 'Not tested / Unknown'
          : 'آزمایش نشده / نامشخص';
      await tester.tap(find.text(unknownLabel).last);
      await tester.pumpAndSettle();
      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('disclaimer_card')),
        -350.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('banner_auto_route')), findsOneWidget);
      expect(find.textContaining(ca0Str), findsOneWidget);
      expect(find.textContaining(thal3Str), findsOneWidget);

      // Check Explain caveat contains dynamic model weights in active language
      await tester.tap(find.byKey(const ValueKey('nav_explain')));
      await tester.pumpAndSettle();
      final caveatTitle = lang == 'en'
          ? kEnglishStrings['caveatTitle']!
          : kPersianStrings['caveatTitle']!;
      await tester.scrollUntilVisible(
        find.text(caveatTitle),
        300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();
      await tester.tap(find.text(caveatTitle));
      await tester.pumpAndSettle();
      expect(find.textContaining(ageFullStr), findsWidgets);
      expect(find.textContaining(ageNiStr), findsWidgets);
    }

    await verifyLang('en');
    await verifyLang('fa');
  });

  testWidgets(
      'Stage 7 educational copy, non-color icons, locale/theme invariance & 360x640 1.3x light/dark check',
      (tester) async {
    Future<void> checkModeThemeAndViewport(String lang, ThemeMode mode) async {
      appLocaleNotifier.value = Locale(lang);
      appThemeModeNotifier.value = mode;
      await tester.binding.setSurfaceSize(const Size(360, 640));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        MediaQuery(
          data: const MediaQueryData(textScaler: TextScaler.linear(1.3)),
          child: HeartRiskApp(
            key: ValueKey('s7_${lang}_${mode.name}'),
            model: model,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Load moderate preset cleanly via EnsureVisible inside 360x640 viewport
      final modPreset = find.byKey(const ValueKey('preset_moderate_risk'));
      await tester.scrollUntilVisible(
        modPreset,
        180.0,
        scrollable: find.byType(Scrollable).first,
      );
      await Scrollable.ensureVisible(
        tester.element(modPreset),
        alignment: 0.35,
      );
      await tester.pumpAndSettle();
      await tester.tap(modPreset);
      await tester.pumpAndSettle();

      await tester.scrollUntilVisible(
        find.byKey(const ValueKey('disclaimer_card')),
        -300.0,
        scrollable: find.byType(Scrollable).first,
      );
      await tester.pumpAndSettle();

      final expectedPct =
          '${(model.predict(kClinicalPresets[1].inputs).probability * 100).toStringAsFixed(1)}%';
      expect(find.text(expectedPct), findsOneWidget);
      expect(find.byKey(const ValueKey('hero_interp_text')), findsOneWidget);
      expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
      if (lang == 'fa') {
        expect(find.textContaining('داده‌های مشابه UCI'), findsOneWidget);
      } else {
        expect(find.textContaining('UCI concurrent label'), findsOneWidget);
      }

      // Switch theme & verify exact percentage stays identical
      final themeBtn = find.byKey(const ValueKey('btn_theme_toggle'));
      await tester.scrollUntilVisible(
        themeBtn,
        -220.0,
        scrollable: find.byType(Scrollable).first,
      );
      await Scrollable.ensureVisible(tester.element(themeBtn), alignment: 0.2);
      await tester.pumpAndSettle();
      await tester.tap(themeBtn);
      await tester.pumpAndSettle();
      expect(find.text(expectedPct), findsOneWidget);

      // Navigate across Explain and Lab & Info tabs with textScaler 1.3 at 360x640
      for (final navKey in const ['nav_explain', 'nav_lab', 'nav_assess']) {
        await tester.tap(find.byKey(ValueKey(navKey)));
        await tester.pumpAndSettle();
      }
      expect(tester.takeException(), isNull);
    }

    await checkModeThemeAndViewport('en', ThemeMode.light);
    await checkModeThemeAndViewport('fa', ThemeMode.light);
    await checkModeThemeAndViewport('fa', ThemeMode.dark);
  });

  testWidgets(
      'What-If switch is disabled when non-invasive, dock has selected semantics, and Lab card shows @0.50 & external CIs',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    await tester.pumpWidget(HeartRiskApp(model: model));
    await tester.pumpAndSettle();

    // Dock semantics expose selected state
    final handle = tester.ensureSemantics();
    try {
      final assessSem = tester.getSemantics(find.byKey(const ValueKey('nav_assess')));
      expect(assessSem.flagsCollection.isSelected, Tristate.isTrue);
    } finally {
      handle.dispose();
    }

    // Non-invasive preset -> What-If invasive switch must be disabled with helper note
    final deckScrollable = find.descendant(
      of: find.byKey(const ValueKey('preset_deck')),
      matching: find.byType(Scrollable),
    );
    Future<void> scrollDeck(Finder target) async {
      await Scrollable.ensureVisible(
        tester.element(find.byKey(const ValueKey('preset_deck'))),
        alignment: 0.4,
      );
      await tester.pumpAndSettle();
      for (var i = 0; i < 12; i++) {
        if (target.evaluate().isNotEmpty) {
          final cx = tester.getRect(target).center.dx;
          if (cx >= 32 && cx <= 398) return;
          await tester.drag(deckScrollable, Offset(cx < 32 ? 220.0 : -220.0, 0));
        } else {
          await tester.drag(deckScrollable, const Offset(-220.0, 0));
        }
        await tester.pumpAndSettle();
      }
    }

    final hiNiFinder = find.byKey(const ValueKey('preset_high_risk_non_invasive'));
    await scrollDeck(hiNiFinder);
    await tester.tap(hiNiFinder);
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('switch_what_if_invasive')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    final disabledSwitch = tester.widget<Switch>(
      find.byKey(const ValueKey('switch_what_if_invasive')),
    );
    expect(disabledSwitch.onChanged, isNull);
    expect(
      find.byKey(const ValueKey('what_if_invasive_disabled_note')),
      findsOneWidget,
    );

    // Full-13 preset -> What-If invasive switch must be enabled
    await tester.tap(find.byKey(const ValueKey('nav_assess')));
    await tester.pumpAndSettle();
    final hiFullFinder = find.byKey(const ValueKey('preset_high_risk_full'));
    await scrollDeck(hiFullFinder);
    await tester.tap(hiFullFinder);
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('switch_what_if_invasive')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    final enabledSwitch = tester.widget<Switch>(
      find.byKey(const ValueKey('switch_what_if_invasive')),
    );
    expect(enabledSwitch.onChanged, isNotNull);
    expect(
      find.byKey(const ValueKey('what_if_invasive_disabled_note')),
      findsNothing,
    );

    // Lab & Info tab renders @0.50 sensitivity/specificity and external bootstrap CIs
    await tester.tap(find.byKey(const ValueKey('nav_lab')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.textContaining('0.929 (26/28)'),
      200.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.textContaining('0.929 (26/28)'), findsOneWidget);
    await tester.scrollUntilVisible(
      find.textContaining('0.8913 [0.851, 0.929]'),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.textContaining('0.8913 [0.851, 0.929]'), findsOneWidget);
  });

  testWidgets('dock destinations expose SemanticsAction.tap and switch tabs via semantics owner in EN and FA',
      (tester) async {
    Future<void> verifyLocale(String lang) async {
      appLocaleNotifier.value = Locale(lang);
      await tester.binding.setSurfaceSize(const Size(430, 920));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        HeartRiskApp(key: ValueKey('dock_sem_$lang'), model: model),
      );
      final handle = tester.ensureSemantics();
      try {
        await tester.pumpAndSettle();
        // Load Low-Risk sample to verify form values survive semantic navigation
        await tester.tap(find.byKey(const ValueKey('preset_low_risk')));
        await tester.pumpAndSettle();
        final expectedLowProb = model.predict(kClinicalPresets.first.inputs).probability;
        final expectedLowPct = '${(expectedLowProb * 100).toStringAsFixed(1)}%';
        expect(find.text(expectedLowPct), findsOneWidget);

        final missing = <String>[];
        for (final key in ['nav_assess', 'nav_explain', 'nav_lab']) {
          final node = tester.getSemantics(find.byKey(ValueKey(key)));
          if (!node.getSemanticsData().hasAction(SemanticsAction.tap)) {
            missing.add(key);
          }
        }
        expect(missing, isEmpty, reason: 'Locale $lang missing tap action');

        final s = lang == 'fa'
            ? const AppStrings(Locale('fa'))
            : const AppStrings(Locale('en'));

        final assessNode =
            tester.getSemantics(find.byKey(const ValueKey('nav_assess')));
        expect(assessNode.label, contains(s.s('navAssess')));
        expect(assessNode.flagsCollection.isButton, isTrue);
        expect(assessNode.flagsCollection.isSelected, Tristate.isTrue);

        // Activate Explain tab through its owning SemanticsOwner
        final explainNode =
            tester.getSemantics(find.byKey(const ValueKey('nav_explain')));
        expect(explainNode.label, contains(s.s('navExplain')));
        expect(explainNode.flagsCollection.isSelected, Tristate.isFalse);
        explainNode.owner!.performAction(explainNode.id, SemanticsAction.tap);
        await tester.pumpAndSettle();

        expect(
          tester
              .getSemantics(find.byKey(const ValueKey('nav_explain')))
              .flagsCollection
              .isSelected,
          Tristate.isTrue,
        );
        expect(
          tester
              .getSemantics(find.byKey(const ValueKey('nav_assess')))
              .flagsCollection
              .isSelected,
          Tristate.isFalse,
        );
        expect(find.byKey(const ValueKey('explain_equation_card')), findsOneWidget);

        // Activate Lab & Info tab through its owning SemanticsOwner
        final labNode = tester.getSemantics(find.byKey(const ValueKey('nav_lab')));
        expect(labNode.label, contains(s.s('navLabInfo')));
        labNode.owner!.performAction(labNode.id, SemanticsAction.tap);
        await tester.pumpAndSettle();
        expect(
          tester
              .getSemantics(find.byKey(const ValueKey('nav_lab')))
              .flagsCollection
              .isSelected,
          Tristate.isTrue,
        );
        expect(find.byKey(const ValueKey('lab_internal_card')), findsOneWidget);

        // Return to Assess via owning SemanticsOwner and confirm form values & result stayed intact
        final assessBack =
            tester.getSemantics(find.byKey(const ValueKey('nav_assess')));
        assessBack.owner!.performAction(assessBack.id, SemanticsAction.tap);
        await tester.pumpAndSettle();
        expect(find.text(expectedLowPct), findsOneWidget);
        await tester.scrollUntilVisible(
          find.byKey(const ValueKey('field_chol')),
          240.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();
        expect(find.text('118'), findsWidgets);
        expect(find.text('195'), findsWidgets);
      } finally {
        handle.dispose();
      }
    }

    await verifyLocale('en');
    await verifyLocale('fa');
  });

  testWidgets('semantic tap on InstrumentShell dock invokes selection once without double trigger',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    var builds = 0;
    await tester.pumpWidget(
      MaterialApp(
        home: Builder(
          builder: (context) {
            builds++;
            return InstrumentShell(model: model, initialTab: 0);
          },
        ),
      ),
    );
    final handle = tester.ensureSemantics();
    try {
      await tester.pumpAndSettle();
      final explainNode =
          tester.getSemantics(find.byKey(const ValueKey('nav_explain')));
      explainNode.owner!.performAction(explainNode.id, SemanticsAction.tap);
      await tester.pumpAndSettle();
      // Semantic tap should move strictly once to tab 1 (Explain) and leave parent builds constant.
      expect(builds, 1);
      expect(
        tester
            .getSemantics(find.byKey(const ValueKey('nav_explain')))
            .flagsCollection
            .isSelected,
        Tristate.isTrue,
      );
      expect(find.byKey(const ValueKey('explain_fresh_card')), findsOneWidget);

      // Re-tapping the already-selected tab via owning SemanticsOwner keeps state stable.
      final explainNodeAgain =
          tester.getSemantics(find.byKey(const ValueKey('nav_explain')));
      explainNodeAgain.owner!.performAction(
        explainNodeAgain.id,
        SemanticsAction.tap,
      );
      await tester.pumpAndSettle();
      expect(
        tester
            .getSemantics(find.byKey(const ValueKey('nav_explain')))
            .flagsCollection
            .isSelected,
        Tristate.isTrue,
      );
    } finally {
      handle.dispose();
    }
  });

  testWidgets('What-If UI shows discrete ints, propagates baseline chol edits & renders negative FA percentage points LTR',
      (tester) async {
    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    appLocaleNotifier.value = const Locale('en');
    await tester.pumpWidget(HeartRiskApp(model: model));
    await tester.pumpAndSettle();

    // Load Low-risk preset (trestbps=118, chol=195)
    await tester.tap(find.byKey(const ValueKey('preset_low_risk')));
    await tester.pumpAndSettle();

    // Open Explain tab and slide What-If trestbps to 140
    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('slider_what_if_trestbps')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    final bpSlider = tester.widget<Slider>(
      find.byKey(const ValueKey('slider_what_if_trestbps')),
    );
    expect(bpSlider.divisions, 140); // 220 - 80 integer steps
    bpSlider.onChanged!(140.0);
    await tester.pumpAndSettle();

    // Switch back to Assess, change baseline chol to 300, return to Explain
    await tester.tap(find.byKey(const ValueKey('nav_assess')));
    await tester.pumpAndSettle();
    final cholField = find.byKey(const ValueKey('field_chol'));
    await tester.scrollUntilVisible(
      cholField,
      250.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    await tester.enterText(cholField, '300');
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('explain_what_if_card')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    final expectedSim = model.predict({
      ...kClinicalPresets.first.inputs,
      'trestbps': 140.0,
      'chol': 300.0,
    });
    expect(
      tester.widget<Slider>(find.byKey(const ValueKey('slider_what_if_trestbps'))).value,
      140.0,
    );
    expect(
      tester.widget<Slider>(find.byKey(const ValueKey('slider_what_if_chol'))).value,
      300.0,
    );
    expect(
      find.text('${(expectedSim.probability * 100).toStringAsFixed(1)}%'),
      findsWidgets,
    );
    expect(find.byKey(const ValueKey('what_if_models_summary')), findsOneWidget);

    // Mask invasive manually -> shows mode-diff note
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('label_what_if_invasive')),
      220.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.tap(find.byKey(const ValueKey('label_what_if_invasive')));
    await tester.pumpAndSettle();
    expect(find.byKey(const ValueKey('what_if_mode_diff_note')), findsOneWidget);

    // Reset What-If, switch to FA with High-Risk Full -> lower BP gives negative delta in FA LTR
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('btn_what_if_reset')),
      -200.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.tap(find.byKey(const ValueKey('btn_what_if_reset')));
    await tester.pumpAndSettle();

    appLocaleNotifier.value = const Locale('fa');
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('nav_assess')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('btn_clear_profile')),
      -260.0,
      scrollable: find.byType(Scrollable).first,
    );
    await Scrollable.ensureVisible(
      tester.element(find.byKey(const ValueKey('btn_clear_profile'))),
      alignment: 0.35,
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('btn_clear_profile')));
    await tester.pumpAndSettle();
    await Scrollable.ensureVisible(
      tester.element(find.byKey(const ValueKey('preset_deck'))),
      alignment: 0.35,
    );
    await tester.pumpAndSettle();
    await tester.drag(
      find.descendant(
        of: find.byKey(const ValueKey('preset_deck')),
        matching: find.byType(Scrollable),
      ),
      const Offset(320.0, 0), // RTL Persian scrolls toward +dx for downstream presets
    );
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const ValueKey('preset_high_risk_full')));
    await tester.pumpAndSettle();

    await tester.tap(find.byKey(const ValueKey('nav_explain')));
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const ValueKey('slider_what_if_trestbps')),
      300.0,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();
    tester
        .widget<Slider>(find.byKey(const ValueKey('slider_what_if_oldpeak')))
        .onChanged!(0.0);
    await tester.pumpAndSettle();
    final deltaText = tester.widget<Text>(
      find.byKey(const ValueKey('what_if_delta_value')),
    );
    expect(deltaText.data, startsWith('-'));
    expect(
      Directionality.of(tester.element(find.byKey(const ValueKey('what_if_delta_value')))),
      TextDirection.ltr,
    );
    expect(find.text('واحد درصد'), findsOneWidget);
  });

  testWidgets('Lab & Info renders optional-metadata fallback cleanly for minimal model spec',
      (tester) async {
    final raw = jsonDecode(File('assets/model.json').readAsStringSync())
        as Map<String, dynamic>;
    raw.remove('metadata');
    for (final m in (raw['models'] as Map).values) {
      (m as Map).remove('metadata');
    }
    final minModel = HeartModel.fromJson(raw);

    await tester.binding.setSurfaceSize(const Size(430, 920));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    await tester.pumpWidget(HeartRiskApp(model: minModel, initialTab: 2));
    await tester.pumpAndSettle();

    expect(find.byKey(const ValueKey('lab_optional_meta_missing')), findsOneWidget);
    expect(find.byKey(const ValueKey('lab_external_card')), findsNothing);
    expect(tester.takeException(), isNull);
  });
}
