import 'package:flutter/material.dart';

import '../models/trading_models.dart';
import '../services/trading_service.dart';
import '../widgets/signal_card.dart';

class DashboardPage extends StatefulWidget {
  const DashboardPage({super.key});

  @override
  State<DashboardPage> createState() => _DashboardPageState();
}

class _DashboardPageState extends State<DashboardPage> {
  final TradingService service = TradingService();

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
    return RefreshIndicator(
      onRefresh: refresh,
      child: FutureBuilder<List<Signal>>(
        future: future,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting &&
              !snapshot.hasData) {
            return  ListView(
              physics: AlwaysScrollableScrollPhysics(),
              children: [
                SizedBox(height: 250),
                Center(child: CircularProgressIndicator()),
                SizedBox(height: 16),
                Center(child: Text('Requesting prediction from Python model...')),
              ],
            );
          }

          if (snapshot.hasError) {
            return ListView(
              physics: const AlwaysScrollableScrollPhysics(),
              padding: const EdgeInsets.all(24),
              children: [
                const SizedBox(height: 100),
                const Icon(
                  Icons.cloud_off,
                  size: 56,
                ),
                const SizedBox(height: 16),
                const Text(
                  'Unable to load trading signals',
                  textAlign: TextAlign.center,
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
                Center(
                  child: FilledButton.icon(
                    onPressed: refresh,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Try again'),
                  ),
                ),
              ],
            );
          }

          final signals = snapshot.data ?? [];

          final active = signals
              .where((s) => s.signal != TradeSignal.noTrade)
              .length;

          final buys = signals
              .where((s) => s.signal == TradeSignal.buy)
              .length;

          final sells = signals
              .where((s) => s.signal == TradeSignal.sell)
              .length;

          return ListView(
            physics: const AlwaysScrollableScrollPhysics(),
            padding: const EdgeInsets.fromLTRB(16, 8, 16, 24),
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      'Trading AI',
                      style: Theme.of(context)
                          .textTheme
                          .headlineMedium
                          ?.copyWith(fontWeight: FontWeight.w800),
                    ),
                  ),
                  IconButton(
                    onPressed: refresh,
                    icon: const Icon(Icons.refresh),
                    tooltip: 'Request new prediction',
                  ),
                ],
              ),

              Text(
                'Python model prediction • Paper mode',
                style: TextStyle(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),

              const SizedBox(height: 18),

              Row(
                children: [
                  _Summary(
                    title: 'Active',
                    value: '$active',
                    icon: Icons.bolt,
                  ),
                  const SizedBox(width: 10),
                  _Summary(
                    title: 'BUY',
                    value: '$buys',
                    icon: Icons.trending_up,
                  ),
                  const SizedBox(width: 10),
                  _Summary(
                    title: 'SELL',
                    value: '$sells',
                    icon: Icons.trending_down,
                  ),
                ],
              ),

              const SizedBox(height: 22),

              Text(
                'Latest Signals',
                style: Theme.of(context)
                    .textTheme
                    .titleLarge
                    ?.copyWith(fontWeight: FontWeight.w800),
              ),

              const SizedBox(height: 10),

              if (signals.isEmpty)
                const Card(
                  child: Padding(
                    padding: EdgeInsets.all(16),
                    child: Text('No signals were returned by the API.'),
                  ),
                )
              else
                ...signals.map((signal) => SignalCard(signal: signal)),

              const SizedBox(height: 8),

              Card(
                color: Theme.of(context).colorScheme.primaryContainer,
                child: const Padding(
                  padding: EdgeInsets.all(16),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Icon(Icons.info_outline),
                      SizedBox(width: 12),
                      Expanded(
                        child: Text(
                          'Paper mode only. No broker orders are placed. '
                          'Predictions use historical hourly data and are '
                          'not guaranteed to be profitable. Validate the '
                          'model through backtesting before relying on signals.',
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}

class _Summary extends StatelessWidget {
  final String title;
  final String value;
  final IconData icon;

  const _Summary({
    required this.title,
    required this.value,
    required this.icon,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Card(
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 16),
          child: Column(
            children: [
              Icon(icon, size: 21),
              const SizedBox(height: 6),
              Text(
                value,
                style: const TextStyle(
                  fontSize: 22,
                  fontWeight: FontWeight.w800,
                ),
              ),
              Text(
                title,
                style: TextStyle(
                  fontSize: 12,
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}