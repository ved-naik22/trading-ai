import 'package:flutter/material.dart';

import '../models/trading_models.dart';

class SignalCard extends StatelessWidget {
  final Signal signal;
  final VoidCallback? onTap;

  const SignalCard({
    super.key,
    required this.signal,
    this.onTap,
  });

  Color _signalColor(BuildContext context) {
    switch (signal.signal) {
      case TradeSignal.buy:
        return Colors.green;

      case TradeSignal.sell:
        return Colors.red;

      case TradeSignal.noTrade:
        return Theme.of(context).colorScheme.outline;
    }
  }

  String _formatPrice(double? value) {
    if (value == null) {
      return 'N/A';
    }

    return '\u20B9${value.toStringAsFixed(2)}';
  }

  @override
  Widget build(BuildContext context) {
    final color = _signalColor(context);
    final active = signal.signal != TradeSignal.noTrade;

    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  CircleAvatar(
                    radius: 22,
                    backgroundColor: color.withValues(alpha: .12),
                    child: Icon(
                      signal.signal == TradeSignal.buy
                          ? Icons.trending_up
                          : signal.signal == TradeSignal.sell
                              ? Icons.trending_down
                              : Icons.remove,
                      color: color,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          signal.displayName,
                          style: const TextStyle(
                            fontWeight: FontWeight.bold,
                            fontSize: 17,
                          ),
                        ),
                        const SizedBox(height: 4),
                        Text(
                          signal.time,
                          style: TextStyle(
                            fontSize: 12,
                            color: Theme.of(context)
                                .colorScheme
                                .onSurfaceVariant,
                          ),
                        ),
                      ],
                    ),
                  ),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 12,
                      vertical: 7,
                    ),
                    decoration: BoxDecoration(
                      color: color.withValues(alpha: .12),
                      borderRadius: BorderRadius.circular(20),
                    ),
                    child: Text(
                      signal.signalText,
                      style: TextStyle(
                        color: color,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                  ),
                ],
              ),

              const SizedBox(height: 18),

              Row(
                children: [
                  _Metric(
                    label: 'Entry reference',
                    value: _formatPrice(signal.price),
                  ),
                  _Metric(
                    label: 'SELL probability',
                    value:
                        '${signal.sellProbability.toStringAsFixed(2)}%',
                  ),
                ],
              ),

              const SizedBox(height: 14),

              Row(
                children: [
                  _Metric(
                    label: 'SELL threshold',
                    value: '${signal.threshold.toStringAsFixed(2)}%',
                  ),
                  _Metric(
                    label: 'BUY probability',
                    value: signal.buyProbability == null
                        ? 'Not available'
                        : '${signal.buyProbability!.toStringAsFixed(2)}%',
                  ),
                ],
              ),

              const SizedBox(height: 8),

              Text(
                'The current model predicts SELL outcomes versus '
                'other outcomes. It does not yet provide a separately '
                'validated BUY probability.',
                style: TextStyle(
                  fontSize: 11,
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
              ),

              if (signal.reason.isNotEmpty) ...[
                const SizedBox(height: 16),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: Theme.of(context)
                        .colorScheme
                        .surfaceContainerHighest
                        .withValues(alpha: .5),
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Model explanation',
                        style: TextStyle(
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 6),
                      Text(signal.reason),
                    ],
                  ),
                ),
              ],

              if (active) ...[
                const Divider(height: 28),
                Row(
                  children: [
                    Expanded(
                      child: _Level(
                        label: 'Target reference',
                        value: _formatPrice(signal.target),
                        color: Colors.green,
                      ),
                    ),
                    Expanded(
                      child: _Level(
                        label: 'Stop-loss reference',
                        value: _formatPrice(signal.stopLoss),
                        color: Colors.red,
                      ),
                    ),
                    Expanded(
                      child: _Level(
                        label: 'Horizon reference',
                        value:
                            '${signal.maxHoldingMinutes ~/ 60} hours',
                        color: Theme.of(context).colorScheme.primary,
                      ),
                    ),
                  ],
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

class _Metric extends StatelessWidget {
  final String label;
  final String value;

  const _Metric({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
      child: Padding(
        padding: const EdgeInsets.only(right: 6),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              label,
              style: TextStyle(
                fontSize: 11,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              value,
              style: const TextStyle(
                fontWeight: FontWeight.w700,
                fontSize: 13,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Level extends StatelessWidget {
  final String label;
  final String value;
  final Color color;

  const _Level({
    required this.label,
    required this.value,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Text(
          label,
          textAlign: TextAlign.center,
          style: TextStyle(
            fontSize: 11,
            color: color,
          ),
        ),
        const SizedBox(height: 4),
        Text(
          value,
          textAlign: TextAlign.center,
          style: const TextStyle(
            fontWeight: FontWeight.bold,
          ),
        ),
      ],
    );
  }
}