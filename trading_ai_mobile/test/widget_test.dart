import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:trading_ai_mobile/main.dart';

void main() {
  testWidgets(
    'Trading AI application launches',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 900);
      tester.view.devicePixelRatio = 1.0;

      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      await tester.pumpWidget(const TradingAiApp());

      expect(find.byType(TradingAiApp), findsOneWidget);
      expect(find.byType(MainShell), findsOneWidget);
      expect(find.byType(MaterialApp), findsOneWidget);

      // Advance the fake clock so the 250 ms paper-trading
      // demo-data delay can finish.
      await tester.pump(const Duration(milliseconds: 300));
      await tester.pump();

      // Confirm that the application shell remains mounted.
      expect(find.byType(MainShell), findsOneWidget);
    },
  );
}