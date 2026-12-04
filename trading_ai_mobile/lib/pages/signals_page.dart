import 'package:flutter/material.dart';

import '../models/trading_models.dart';
import '../services/trading_service.dart';
import '../widgets/signal_card.dart';

class SignalsPage extends StatefulWidget {
  const SignalsPage({super.key});

  @override
  State<SignalsPage> createState() => _SignalsPageState();
}

class _SignalsPageState extends State<SignalsPage> {
  final TradingService service = TradingService();

  TradeSignal? filter;

  late Future<List<Signal>> future;

  @override
  void initState() {
    super.initState();
    future = service.getSignals();
  }

  Future<void> refresh() async {
    final nextFuture = service.getSignals();

    setState(() {
      future = nextFuture;
    });

    try {
      await nextFuture;
    } catch (_) {
      // FutureBuilder displays the error.
    }
  }

  @override
  Widget build(BuildContext context) {
    return FutureBuilder<List<Signal>>(
      future: future,
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting &&
            !snapshot.hasData) {
          return const Center(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                CircularProgressIndicator(),
                SizedBox(height: 16),
                Text('Generating prediction...'),
              ],
            ),
          );
        }

        if (snapshot.hasError) {
          return Center(
            child: Padding(
              padding: const EdgeInsets.all(24),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Icon(Icons.cloud_off, size: 48),
                  const SizedBox(height: 16),
                  const Text(
                    'Unable to load signals',
                    style: TextStyle(
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Text(
                    '${snapshot.error}',
                    textAlign: TextAlign.center,
                  ),
                  const SizedBox(height: 20),
                  FilledButton.icon(
                    onPressed: refresh,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Try again'),
                  ),
                ],
              ),
            ),
          );
        }

        var signals = snapshot.data ?? [];

        if (filter != null) {
          signals = signals
              .where((signal) => signal.signal == filter)
              .toList();
        }

        return Column(
          children: [
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 4),
              child: Row(
                children: [
                  const Expanded(
                    child: Text(
                      'Model-generated predictions',
                      style: TextStyle(fontWeight: FontWeight.w600),
                    ),
                  ),
                  IconButton(
                    onPressed: refresh,
                    tooltip: 'Request new prediction',
                    icon: const Icon(Icons.refresh),
                  ),
                ],
              ),
            ),

            SingleChildScrollView(
              padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
              scrollDirection: Axis.horizontal,
              child: Row(
                children: [
                  FilterChip(
                    label: const Text('All'),
                    selected: filter == null,
                    onSelected: (_) => setState(() => filter = null),
                  ),
                  const SizedBox(width: 8),
                  FilterChip(
                    label: const Text('BUY'),
                    selected: filter == TradeSignal.buy,
                    onSelected: (_) =>
                        setState(() => filter = TradeSignal.buy),
                  ),
                  const SizedBox(width: 8),
                  FilterChip(
                    label: const Text('SELL'),
                    selected: filter == TradeSignal.sell,
                    onSelected: (_) =>
                        setState(() => filter = TradeSignal.sell),
                  ),
                  const SizedBox(width: 8),
                  FilterChip(
                    label: const Text('NO TRADE'),
                    selected: filter == TradeSignal.noTrade,
                    onSelected: (_) =>
                        setState(() => filter = TradeSignal.noTrade),
                  ),
                ],
              ),
            ),

            Expanded(
              child: signals.isEmpty
                  ? const Center(
                      child: Text('No matching signals.'),
                    )
                  : ListView(
                      padding: const EdgeInsets.fromLTRB(16, 4, 16, 20),
                      children: signals
                          .map((signal) => SignalCard(signal: signal))
                          .toList(),
                    ),
            ),
          ],
        );
      },
    );
  }
}