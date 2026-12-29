// input_parsing_test.dart
//
// Unit tests for the Persian/Arabic digit, separator, integer vs decimal,
// and strict malformed-input rejection policies.
//
// Run with:  flutter test

import 'package:flutter_test/flutter_test.dart';
import 'package:heart_risk_offline/input_parsing.dart';

void main() {
  group('parseLocalizedNumber', () {
    test('accepts Persian and Arabic-Indic integers', () {
      expect(parseLocalizedNumber('۵۵', allowDecimal: false), 55);
      expect(parseLocalizedNumber('۱۲۳', allowDecimal: false), 123);
      expect(parseLocalizedNumber('١٢٣', allowDecimal: false), 123);
      expect(parseLocalizedNumber('٣٠', allowDecimal: false), 30);
    });

    test('accepts the Arabic decimal separator and comma decimal', () {
      expect(parseLocalizedNumber('۱٫۵'), 1.5);
      expect(parseLocalizedNumber('۱۲٫۵'), 12.5);
      expect(parseLocalizedNumber('1,5'), 1.5);
      expect(parseLocalizedNumber('۱,۵'), 1.5);
    });

    test('trims surrounding whitespace', () {
      expect(parseLocalizedNumber('  42 '), 42);
    });

    test('rejects letters and mixed alphanumeric text without stripping', () {
      expect(parseLocalizedNumber('abc'), isNull);
      expect(parseLocalizedNumber('12abc'), isNull);
      expect(parseLocalizedNumber('12a3'), isNull);
    });

    test('rejects an empty or whitespace string', () {
      expect(parseLocalizedNumber(''), isNull);
      expect(parseLocalizedNumber('   '), isNull);
    });

    test('accepts plain Latin numbers and decimals', () {
      expect(parseLocalizedNumber('55'), 55);
      expect(parseLocalizedNumber('1.0'), 1.0);
      expect(parseLocalizedNumber('2.3'), 2.3);
      expect(parseLocalizedNumber('۰٫۸'), 0.8);
      expect(parseLocalizedNumber('۱۲٫۰'), 12.0);
      expect(parseLocalizedNumber('۱۲3'), 123);
    });

    test('treats a single comma as decimal point when allowDecimal is true', () {
      expect(parseLocalizedNumber('1,234'), 1.234);
    });

    test('rejects multiple separators, mixed separators, and thousands grouping', () {
      // Intentional behavior policy (Stage 2): clinical fields are bounded <= 600,
      // so grouping commas/٬ are never silently stripped (prevents 1,2,3 -> 123).
      expect(parseLocalizedNumber('1,2,3'), isNull);
      expect(parseLocalizedNumber('1.2.3'), isNull);
      expect(parseLocalizedNumber('1,234,567'), isNull);
      expect(parseLocalizedNumber('1,234.5'), isNull);
      expect(parseLocalizedNumber('1٬234'), isNull);
    });

    test('integer policy (allowDecimal: false) rejects decimals and separators', () {
      expect(parseLocalizedNumber('55.5', allowDecimal: false), isNull);
      expect(parseLocalizedNumber('۱٫۵', allowDecimal: false), isNull);
      expect(parseLocalizedNumber('1,5', allowDecimal: false), isNull);
      expect(parseLocalizedNumber('55.', allowDecimal: false), isNull);
      expect(parseLocalizedNumber('55', allowDecimal: false), 55);
    });

    test('parses negative values cleanly without stripping minus sign', () {
      expect(parseLocalizedNumber('-55'), -55.0);
      expect(parseLocalizedNumber('−55', allowDecimal: false), -55.0);
      expect(parseLocalizedNumber('-1.5'), -1.5);
    });

    test('rejects lone separators, incomplete decimals, and scientific notation', () {
      expect(parseLocalizedNumber(','), isNull);
      expect(parseLocalizedNumber('.'), isNull);
      expect(parseLocalizedNumber('-'), isNull);
      expect(parseLocalizedNumber('1.'), isNull);
      expect(parseLocalizedNumber('.5'), isNull);
      expect(parseLocalizedNumber('1e2'), isNull);
    });

    test('never returns a non-finite value', () {
      final huge = parseLocalizedNumber(List.filled(400, '9').join());
      expect(huge == null || huge.isFinite, isTrue);
    });
  });

  group('normalizeDigits', () {
    test('converts each digit script to Latin and keeps non-digit junk', () {
      expect(normalizeDigits('۰۱۲۳۴۵۶۷۸۹'), '0123456789');
      expect(normalizeDigits('٠١٢٣٤٥٦٧٨٩'), '0123456789');
      expect(normalizeDigits('0123456789'), '0123456789');
      expect(normalizeDigits('۱۲٫۵'), '12.5');
      expect(normalizeDigits('−55'), '-55');
      expect(normalizeDigits('ab-1٬2'), 'ab-1٬2');
    });
  });

  group('isPlausibleNumberInput (transient typing vs final parsing)', () {
    test('allows partial input while rejecting letters and multiple separators', () {
      expect(isPlausibleNumberInput(''), isTrue);
      expect(isPlausibleNumberInput('-'), isTrue);
      expect(isPlausibleNumberInput('12'), isTrue);
      expect(isPlausibleNumberInput('۱۲'), isTrue);
      expect(isPlausibleNumberInput('٣٠'), isTrue);
      expect(isPlausibleNumberInput('1.'), isTrue);
      expect(isPlausibleNumberInput('1,'), isTrue);
      expect(isPlausibleNumberInput('۱٫'), isTrue);

      expect(isPlausibleNumberInput('1a'), isFalse);
      expect(isPlausibleNumberInput('1.2.3'), isFalse);
      expect(isPlausibleNumberInput('1,2,3'), isFalse);
      expect(isPlausibleNumberInput('1.5', allowDecimal: false), isFalse);
    });
  });
}
