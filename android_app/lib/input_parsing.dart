// input_parsing.dart
//
// A phone keyboard in Persian (or Arabic) can produce digits that look the same
// to a human but are completely different characters to a computer:
//
//     Latin        0 1 2 3 4 5 6 7 8 9   U+0030..U+0039
//     Persian      ۰ ۱ ۲ ۳ ۴ ۵ ۶ ۷ ۸ ۹   U+06F0..U+06F9
//     Arabic-Indic ٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩   U+0660..U+0669
//
// Policy (documented and tested):
//   * Digit normalization maps Persian (U+06F0-U+06F9) and Arabic-Indic
//     (U+0660-U+0669) digits to ASCII 0-9, Arabic decimal separator ٫ (U+066B)
//     to '.', and Unicode minus − (U+2212) to '-'. No characters are silently
//     stripped.
//   * Thousands separators are REJECTED: clinical inputs here are bounded
//     below 600, and ',' is the Persian decimal mark. Multiple separators
//     ("1,2,3", "1.2.3", "1,234.5") or Arabic thousands separators ٬ (U+066C)
//     return null rather than stripping separators into another number.
//   * Integer vs decimal policy: integer fields (age, trestbps, chol, thalach)
//     pass `allowDecimal: false` and accept only whole numbers (`^[+-]?\d+$`).
//     Decimal fields (oldpeak) pass `allowDecimal: true` and accept at most one
//     decimal mark ('.', ٫, or a single ',').
//   * Negative numbers parse as negative doubles so physiological bounds
//     reject them cleanly instead of stripping '-' into a positive value.
//   * Transient in-typing validation (`isPlausibleNumberInput`) is strictly
//     separated from final strict parsing (`parseLocalizedNumber`).

/// Converts Persian (U+06F0-U+06F9) and Arabic-Indic (U+0660-U+0669) digits
/// to Latin 0-9, the Arabic decimal separator ٫ (U+066B) to '.', and Unicode
/// minus − (U+2212) to '-'. Any other character (including letters and ٬) is
/// preserved verbatim so invalid input is rejected rather than silently mutated.
String normalizeDigits(String input) {
  final buffer = StringBuffer();
  for (final rune in input.runes) {
    if (rune >= 0x06F0 && rune <= 0x06F9) {
      // Persian ۰-۹ -> 0-9
      buffer.writeCharCode(0x30 + (rune - 0x06F0));
    } else if (rune >= 0x0660 && rune <= 0x0669) {
      // Arabic-Indic ٠-٩ -> 0-9
      buffer.writeCharCode(0x30 + (rune - 0x0660));
    } else if (rune == 0x066B) {
      // Arabic decimal separator ٫ -> '.'
      buffer.write('.');
    } else if (rune == 0x2212) {
      // Unicode minus − -> '-'
      buffer.write('-');
    } else {
      buffer.writeCharCode(rune);
    }
  }
  return buffer.toString();
}

final RegExp _strictIntegerRe = RegExp(r'^[+-]?\d+$');
final RegExp _strictDecimalRe = RegExp(r'^[+-]?\d+(?:\.\d+)?$');

/// Strictly parses a localized clinical number without deleting invalid tokens.
///
/// When [allowDecimal] is `false`, only integer syntax is accepted.
/// When [allowDecimal] is `true`, at most one decimal separator ('.' or ',')
/// may appear with digits on both sides (or no separator at all). Multiple
/// separators, mixed separators, thousands grouping marks (e.g. U+066C),
/// scientific notation, and stray letters return `null`.
double? parseLocalizedNumber(String s, {bool allowDecimal = true}) {
  final trimmed = s.trim();
  if (trimmed.isEmpty) return null;

  var text = normalizeDigits(trimmed);

  if (!allowDecimal) {
    if (!_strictIntegerRe.hasMatch(text)) return null;
    final value = double.tryParse(text);
    if (value == null || !value.isFinite) return null;
    return value;
  }

  final dotCount = '.'.allMatches(text).length;
  final commaCount = ','.allMatches(text).length;
  if (dotCount + commaCount > 1) return null;
  if (commaCount == 1) {
    text = text.replaceFirst(',', '.');
  }

  if (!_strictDecimalRe.hasMatch(text)) return null;

  final value = double.tryParse(text);
  if (value == null || !value.isFinite) return null;
  return value;
}

/// Partial in-progress numeric pattern allowed while the user is still typing
/// (e.g. empty string, trailing decimal mark like "1.", "1,", "۱٫", or "-").
final RegExp kLocalizedNumberInput = RegExp(
  r'^[-+\u2212]?[0-9\u06F0-\u06F9\u0660-\u0669]*(?:[.,\u066B][0-9\u06F0-\u06F9\u0660-\u0669]*)?$',
);

final RegExp kLocalizedIntegerInput = RegExp(
  r'^[-+\u2212]?[0-9\u06F0-\u06F9\u0660-\u0669]*$',
);

/// Whether [s] is an acceptable transient partial number while typing.
/// Separate from [parseLocalizedNumber], which validates final complete input.
bool isPlausibleNumberInput(String s, {bool allowDecimal = true}) {
  if (s.isEmpty) return true;
  return allowDecimal
      ? kLocalizedNumberInput.hasMatch(s)
      : kLocalizedIntegerInput.hasMatch(s);
}
