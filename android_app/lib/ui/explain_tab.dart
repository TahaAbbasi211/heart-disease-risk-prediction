// explain_tab.dart
//
// Explain Tab: exact additive equation, diverging Δz contribution bar chart,
// interactive What-If sensitivity sliders, and Cleveland collinearity caveats.

import 'package:flutter/material.dart';

import '../heart_model.dart';
import '../l10n/strings.dart';
import 'heart_controller.dart';
import 'theme.dart';
import 'widgets/delta_z_chart.dart';

class ExplainTab extends StatelessWidget {
  const ExplainTab({
    super.key,
    required this.controller,
    required this.bottomDockPadding,
  });

  final HeartController controller;
  final double bottomDockPadding;

  String _signed(double v) => '${v >= 0 ? '+' : ''}${v.toStringAsFixed(4)}';

  @override
  Widget build(BuildContext context) {
    final s = AppStrings.of(context);
    final pal = BioVantaPalette.of(context);
    final theme = Theme.of(context);
    final res = controller.result;

    if (res == null) {
      if (controller.hasActiveInvalidErrors) {
        return ListView(
          padding: EdgeInsets.fromLTRB(16, 20, 16, bottomDockPadding),
          children: [
            Container(
              key: const ValueKey('explain_invalid_card'),
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: pal.highRisk.withValues(alpha: pal.isDark ? 0.14 : 0.08),
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: pal.highRisk.withValues(alpha: 0.45)),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.error_outline, color: pal.highRisk, size: 22),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          s.s('invalidInputTitle'),
                          style: theme.textTheme.titleSmall?.copyWith(
                            color: pal.highRisk,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Text(
                    s.s('invalidInputExplainBody'),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: pal.textPrimary,
                      height: 1.45,
                    ),
                  ),
                  const SizedBox(height: 10),
                  for (final entry in controller.fieldErrors.entries)
                    if (controller.shouldShowInlineError(entry.key))
                      Padding(
                        padding: const EdgeInsets.only(top: 3),
                        child: Text(
                          '• ${controller.formatIssue(s, entry.value)}',
                          style: theme.textTheme.labelMedium?.copyWith(
                            color: pal.textPrimary,
                          ),
                        ),
                      ),
                ],
              ),
            ),
          ],
        );
      }
      if (controller.isReady) {
        return ListView(
          padding: EdgeInsets.fromLTRB(16, 20, 16, bottomDockPadding),
          children: [
            Container(
              key: const ValueKey('explain_fresh_card'),
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: pal.surface,
                borderRadius: BorderRadius.circular(18),
                border: Border.all(color: pal.borderAccent),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Icon(Icons.edit_note_outlined, color: pal.cyan, size: 22),
                      const SizedBox(width: 8),
                      Expanded(
                        child: Text(
                          s.s('freshStartTitle'),
                          style: theme.textTheme.titleSmall?.copyWith(
                            color: pal.textPrimary,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Text(
                    s.s('freshStartBody'),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: pal.textMuted,
                      height: 1.45,
                    ),
                  ),
                ],
              ),
            ),
          ],
        );
      }
      return Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Text(s.s('errorModelLoading')),
        ),
      );
    }

    var dzSum = 0.0;
    for (final c in res.contributions) {
      dzSum += c.deltaZ;
    }

    final whatIf = controller.whatIfResult ?? res;
    final probDelta = (whatIf.probability - res.probability) * 100.0;
    final deltaSign = probDelta >= 0 ? '+' : '';
    final deltaNumStr = '$deltaSign${probDelta.toStringAsFixed(1)}';
    final ppUnit = s.s('whatIfPpUnit');
    final baseModelLabel = res.mode == kModeFull13
        ? s.s('modeBadgeFull')
        : s.s('modeBadgeNi');
    final simModelLabel = whatIf.mode == kModeFull13
        ? s.s('modeBadgeFull')
        : s.s('modeBadgeNi');
    final deltaColor = probDelta.abs() < 0.05
        ? pal.textMuted
        : (probDelta > 0 ? pal.highRisk : pal.lowRisk);

    int intDivisions(String col) {
      final b = kNumericBounds[col]!;
      return (b.max - b.min).round();
    }

    int oldpeakDigits(double val) {
      final r1 = (val * 10.0).roundToDouble() / 10.0;
      return (val - r1).abs() > 1e-6 ? 2 : 1;
    }

    return ListView(
      padding: EdgeInsets.fromLTRB(16, 12, 16, bottomDockPadding),
      children: [
        // 1. Exact Logistic Equation Card
        Container(
          key: const ValueKey('explain_equation_card'),
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: pal.surface,
            borderRadius: BorderRadius.circular(18),
            border: Border.all(color: pal.borderAccent),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                s.s('equationTitle'),
                style: theme.textTheme.titleSmall?.copyWith(
                  color: pal.textPrimary,
                  fontWeight: FontWeight.w800,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                s.s('equationFormulaNote'),
                style: theme.textTheme.labelSmall?.copyWith(color: pal.textMuted),
              ),
              const SizedBox(height: 10),
              Directionality(
                textDirection: TextDirection.ltr,
                child: Container(
                  padding: const EdgeInsets.all(11),
                  decoration: BoxDecoration(
                    color: pal.elevated,
                    borderRadius: BorderRadius.circular(12),
                    border: Border.all(color: pal.border),
                  ),
                  child: Text(
                    'intercept (${_signed(res.intercept)}) + '
                    'Σ Δz (${_signed(dzSum)}) = '
                    'z (${_signed(res.z)})\n'
                    'sigmoid(z) = ${res.probability.toStringAsFixed(4)} '
                    '(${(res.probability * 100).toStringAsFixed(1)}%)',
                    style: tabularStyle(
                      theme.textTheme.bodySmall,
                      color: pal.cyan,
                      fontWeight: FontWeight.w700,
                      monospace: true,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 14),

        // 2. Custom-Painted Diverging Δz Bar Chart
        Container(
          key: const ValueKey('explain_chart_card'),
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: pal.surface,
            borderRadius: BorderRadius.circular(18),
            border: Border.all(color: pal.border),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Text(
                s.s('contributionsTitle'),
                style: theme.textTheme.titleSmall?.copyWith(
                  color: pal.textPrimary,
                  fontWeight: FontWeight.w800,
                ),
              ),
              const SizedBox(height: 2),
              Text(
                s.s('contributionsSubtitle'),
                style:
                    theme.textTheme.labelSmall?.copyWith(color: pal.textMuted),
              ),
              const SizedBox(height: 12),
              DeltaZChart(
                contributions: res.contributions,
                controller: controller,
              ),
            ],
          ),
        ),
        const SizedBox(height: 14),

        // 3. Interactive What-If Sensitivity Explorer
        Container(
          key: const ValueKey('explain_what_if_card'),
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            color: pal.surface,
            borderRadius: BorderRadius.circular(18),
            border: Border.all(color: pal.border),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          s.s('whatIfTitle'),
                          style: theme.textTheme.titleSmall?.copyWith(
                            color: pal.textPrimary,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        const SizedBox(height: 2),
                        Text(
                          s.s('whatIfSubtitle'),
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: pal.textMuted,
                          ),
                        ),
                      ],
                    ),
                  ),
                  TextButton(
                    key: const ValueKey('btn_what_if_reset'),
                    onPressed: controller.resetWhatIf,
                    child: Text(s.s('whatIfReset')),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [
                  _StatBox(
                    label: s.s('whatIfBaseline'),
                    value: '${(res.probability * 100).toStringAsFixed(1)}%',
                    color: pal.textPrimary,
                  ),
                  _StatBox(
                    label: s.s('whatIfSimulated'),
                    value: '${(whatIf.probability * 100).toStringAsFixed(1)}%',
                    color: pal.colorForBand(whatIf.riskBand),
                  ),
                  _StatBox(
                    key: const ValueKey('what_if_delta_box'),
                    label: s.s('whatIfDelta'),
                    value: deltaNumStr,
                    unitSuffix: ppUnit,
                    valueKey: const ValueKey('what_if_delta_value'),
                    color: deltaColor,
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Text(
                s.sf('whatIfModelsFmt', {
                  'base': baseModelLabel,
                  'sim': simModelLabel,
                }),
                key: const ValueKey('what_if_models_summary'),
                style: theme.textTheme.labelSmall?.copyWith(color: pal.textMuted),
              ),
              if (whatIf.mode != res.mode) ...[
                const SizedBox(height: 4),
                Text(
                  s.s('whatIfModeDiffNote'),
                  key: const ValueKey('what_if_mode_diff_note'),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: pal.moderateRisk,
                  ),
                ),
              ],
              const SizedBox(height: 10),
              _WhatIfSlider(
                sliderKey: const ValueKey('slider_what_if_trestbps'),
                label: s.s('trestbps'),
                value: controller.whatIfTrestbps,
                min: kNumericBounds['trestbps']!.min,
                max: kNumericBounds['trestbps']!.max,
                divisions: intDivisions('trestbps'),
                digits: 0,
                onChanged: (v) => controller.updateWhatIf(trestbps: v),
              ),
              _WhatIfSlider(
                sliderKey: const ValueKey('slider_what_if_chol'),
                label: s.s('chol'),
                value: controller.whatIfChol,
                min: kNumericBounds['chol']!.min,
                max: kNumericBounds['chol']!.max,
                divisions: intDivisions('chol'),
                digits: 0,
                onChanged: (v) => controller.updateWhatIf(chol: v),
              ),
              _WhatIfSlider(
                sliderKey: const ValueKey('slider_what_if_thalach'),
                label: s.s('thalach'),
                value: controller.whatIfThalach,
                min: kNumericBounds['thalach']!.min,
                max: kNumericBounds['thalach']!.max,
                divisions: intDivisions('thalach'),
                digits: 0,
                onChanged: (v) => controller.updateWhatIf(thalach: v),
              ),
              _WhatIfSlider(
                sliderKey: const ValueKey('slider_what_if_oldpeak'),
                label: s.s('oldpeak'),
                value: controller.whatIfOldpeak,
                min: kNumericBounds['oldpeak']!.min,
                max: kNumericBounds['oldpeak']!.max,
                divisions: 70,
                digits: oldpeakDigits(controller.whatIfOldpeak),
                onChanged: (v) => controller.updateWhatIf(oldpeak: v),
              ),
              Row(
                children: [
                  Expanded(
                    child: InkWell(
                      key: const ValueKey('label_what_if_invasive'),
                      borderRadius: BorderRadius.circular(8),
                      onTap: controller.canToggleWhatIfInvasive
                          ? () => controller.updateWhatIf(
                                maskInvasive: !controller.whatIfMaskInvasive,
                              )
                          : null,
                      child: Padding(
                        padding: const EdgeInsets.symmetric(vertical: 6),
                        child: Text(
                          s.s('whatIfInvasiveToggle'),
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: controller.canToggleWhatIfInvasive
                                ? pal.textPrimary
                                : pal.textMuted,
                          ),
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  Switch(
                    key: const ValueKey('switch_what_if_invasive'),
                    value: controller.whatIfMaskInvasive,
                    onChanged: controller.canToggleWhatIfInvasive
                        ? (val) => controller.updateWhatIf(maskInvasive: val)
                        : null,
                  ),
                ],
              ),
              if (controller.isWhatIfInvasiveForced)
                Padding(
                  padding: const EdgeInsets.only(top: 2),
                  child: Text(
                    controller.modeChoice == kModeNonInvasive11
                        ? s.sf('whatIfForcedModeNote', {'mode': baseModelLabel})
                        : s.s('whatIfInvasiveDisabledNote'),
                    key: const ValueKey('what_if_invasive_disabled_note'),
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: pal.textMuted,
                    ),
                  ),
                ),
            ],
          ),
        ),
        const SizedBox(height: 14),

        // 4. Collinearity & Referral Bias Caveat
        Material(
          color: pal.surface,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(18),
            side: BorderSide(color: pal.border),
          ),
          clipBehavior: Clip.antiAlias,
          child: Theme(
            data: theme.copyWith(dividerColor: Colors.transparent),
            child: ExpansionTile(
              title: Text(
                s.s('caveatTitle'),
                style: theme.textTheme.titleSmall?.copyWith(
                  color: pal.textPrimary,
                  fontWeight: FontWeight.w700,
                ),
              ),
              children: [
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
                  child: Text(
                    s.sf('caveatBody', {
                      'ageFull': _signed(
                        controller.model!.full13.weightFor('num__age'),
                      ),
                      'ageNi': _signed(
                        controller.model!.nonInvasive11.weightFor('num__age'),
                      ),
                      'fbs1': _signed(
                        controller.model!.full13.weightFor('cat__fbs_1.0'),
                      ),
                      'cp4': _signed(
                        controller.model!.full13.weightFor('cat__cp_4.0'),
                      ),
                    }),
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: pal.textMuted,
                      height: 1.45,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _StatBox extends StatelessWidget {
  const _StatBox({
    super.key,
    required this.label,
    required this.value,
    required this.color,
    this.unitSuffix,
    this.valueKey,
  });

  final String label;
  final String value;
  final Color color;
  final String? unitSuffix;
  final Key? valueKey;

  @override
  Widget build(BuildContext context) {
    final pal = BioVantaPalette.of(context);
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 8),
      decoration: BoxDecoration(
        color: pal.elevated,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: pal.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(color: pal.textMuted),
          ),
          const SizedBox(height: 2),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Directionality(
                textDirection: TextDirection.ltr,
                child: Text(
                  value,
                  key: valueKey,
                  style: tabularStyle(
                    theme.textTheme.titleMedium,
                    color: color,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              if (unitSuffix != null) ...[
                const SizedBox(width: 4),
                Text(
                  unitSuffix!,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: color,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }
}

class _WhatIfSlider extends StatelessWidget {
  const _WhatIfSlider({
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.digits,
    required this.onChanged,
    this.divisions,
    this.sliderKey,
  });

  final String label;
  final double value;
  final double min;
  final double max;
  final int digits;
  final int? divisions;
  final ValueChanged<double> onChanged;
  final Key? sliderKey;

  @override
  Widget build(BuildContext context) {
    final pal = BioVantaPalette.of(context);
    final theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                label,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: pal.textPrimary,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: 8),
            Directionality(
              textDirection: TextDirection.ltr,
              child: Text(
                value.toStringAsFixed(digits),
                style: tabularStyle(
                  theme.textTheme.labelMedium,
                  color: pal.cyan,
                  fontWeight: FontWeight.w700,
                  monospace: true,
                ),
              ),
            ),
          ],
        ),
        Slider(
          key: sliderKey,
          value: value.clamp(min, max),
          min: min,
          max: max,
          divisions: divisions,
          onChanged: onChanged,
        ),
      ],
    );
  }
}
