import 'package:flutter/material.dart';

import '../services/trading_service.dart';

class FnoPage extends StatefulWidget {
  const FnoPage({super.key});

  @override
  State<FnoPage> createState() => _FnoPageState();
}

class _FnoPageState extends State<FnoPage> {
  final TradingService _tradingService = TradingService();

  String selectedInstrument = 'Options';
  String selectedStrategy = 'Bull Call Spread';

  late Future<OptionChainResponse> _optionChainFuture;

  final List<String> strategies = const [
    'Bull Call Spread',
    'Bear Put Spread',
    'Long Call',
    'Long Put',
    'Long Straddle',
    'Long Strangle',
  ];

  @override
  void initState() {
    super.initState();
    _optionChainFuture = _loadOptionChain();
  }

  Future<OptionChainResponse> _loadOptionChain() {
    return _tradingService.getOptionChain(
      symbol: TradingService.defaultSymbol,
    );
  }

  void _refreshOptionChain() {
    setState(() {
      _optionChainFuture = _loadOptionChain();
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        Row(
          children: [
            Expanded(
              child: Text(
                'Futures & Options',
                style: theme.textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.w800,
                ),
              ),
            ),
            IconButton(
              tooltip: 'Refresh option chain',
              onPressed: _refreshOptionChain,
              icon: const Icon(Icons.refresh),
            ),
          ],
        ),
        const SizedBox(height: 6),
        Text(
          'Explore derivatives data and option strategies.',
          style: theme.textTheme.bodyMedium?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: 20),

        // Instrument selector.
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Select Instrument',
                  style: TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.w800,
                  ),
                ),
                const SizedBox(height: 12),
                SegmentedButton<String>(
                  segments: const [
                    ButtonSegment<String>(
                      value: 'Futures',
                      label: Text('Futures'),
                      icon: Icon(Icons.trending_up),
                    ),
                    ButtonSegment<String>(
                      value: 'Options',
                      label: Text('Options'),
                      icon: Icon(Icons.account_tree_outlined),
                    ),
                  ],
                  selected: {selectedInstrument},
                  onSelectionChanged: (selection) {
                    setState(() {
                      selectedInstrument = selection.first;
                    });
                  },
                ),
                const SizedBox(height: 12),
                Text(
                  selectedInstrument == 'Options'
                      ? 'View available call and put data by strike price.'
                      : 'Futures data is not connected yet.',
                  style: theme.textTheme.bodyMedium,
                ),
              ],
            ),
          ),
        ),

        const SizedBox(height: 16),

        // Options data or futures placeholder.
        if (selectedInstrument == 'Options')
          _buildOptionChainSection(context)
        else
          _buildFuturesUnavailable(context),

        const SizedBox(height: 16),

        // Strategy explorer.
        _buildStrategyExplorer(context),

        const SizedBox(height: 16),

        // Risk information.
        _buildRiskInformation(context),

        const SizedBox(height: 16),

        _buildDisclaimer(context),

        const SizedBox(height: 24),
      ],
    );
  }

  // ============================================================
  // OPTION CHAIN SECTION
  // ============================================================

  Widget _buildOptionChainSection(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return FutureBuilder<OptionChainResponse>(
      future: _optionChainFuture,
      builder: (context, snapshot) {
        if (snapshot.connectionState == ConnectionState.waiting) {
          return Card(
            child: Padding(
              padding: const EdgeInsets.all(32),
              child: Column(
                children: [
                  const CircularProgressIndicator(),
                  const SizedBox(height: 16),
                  Text(
                    'Loading HDFCBANK option chain...',
                    style: theme.textTheme.bodyMedium,
                  ),
                ],
              ),
            ),
          );
        }

        if (snapshot.hasError) {
          return Card(
            child: Padding(
              padding: const EdgeInsets.all(20),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Icon(
                    Icons.error_outline,
                    color: Colors.red,
                    size: 32,
                  ),
                  const SizedBox(height: 12),
                  const Text(
                    'Unable to load option chain',
                    style: TextStyle(
                      fontSize: 17,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    snapshot.error.toString().replaceFirst(
                          'Exception: ',
                          '',
                        ),
                  ),
                  const SizedBox(height: 16),
                  FilledButton.icon(
                    onPressed: _refreshOptionChain,
                    icon: const Icon(Icons.refresh),
                    label: const Text('Try again'),
                  ),
                ],
              ),
            ),
          );
        }

        final data = snapshot.data;

        if (data == null || !data.success || data.strikes.isEmpty) {
          return const Card(
            child: Padding(
              padding: EdgeInsets.all(20),
              child: Text('No option-chain data is available.'),
            ),
          );
        }

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // Data status.
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        Icon(
                          Icons.table_chart_outlined,
                          color: colors.primary,
                          size: 28,
                        ),
                        const SizedBox(width: 10),
                        const Expanded(
                          child: Text(
                            'Option Chain',
                            style: TextStyle(
                              fontSize: 18,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                        ),
                        _StatusBadge(
                          label: data.liveDataConfirmed
                              ? 'Live'
                              : 'Undated data',
                          color: data.liveDataConfirmed
                              ? Colors.green
                              : Colors.orange,
                        ),
                      ],
                    ),
                    const SizedBox(height: 14),
                    Wrap(
                      spacing: 8,
                      runSpacing: 8,
                      children: [
                        _InfoChip(
                          label: 'Symbol',
                          value: data.symbol,
                        ),
                        _InfoChip(
                          label: 'Strikes',
                          value: '${data.strikeCount}',
                        ),
                        _InfoChip(
                          label: 'Source',
                          value: 'Local CSV',
                        ),
                      ],
                    ),
                    const SizedBox(height: 12),
                    Container(
                      width: double.infinity,
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: Colors.orange.withValues(alpha: 0.10),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(
                          color: Colors.orange.withValues(alpha: 0.35),
                        ),
                      ),
                      child: const Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Icon(
                            Icons.warning_amber_rounded,
                            color: Colors.orange,
                          ),
                          SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              'The CSV has no confirmed market timestamp. '
                              'These prices may be stale and must not be '
                              'used as live trading quotes.',
                            ),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: 10),
                    Text(
                      data.message,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 12),

            Text(
              'Call & Put Contracts',
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w800,
              ),
            ),

            const SizedBox(height: 8),

            // Each strike has separate call and put details.
            ...data.strikes.map(
              (strike) => _StrikeCard(strike: strike),
            ),
          ],
        );
      },
    );
  }

  // ============================================================
  // FUTURES PLACEHOLDER
  // ============================================================

  Widget _buildFuturesUnavailable(BuildContext context) {
    final theme = Theme.of(context);

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          children: [
            Icon(
              Icons.trending_up,
              size: 42,
              color: theme.colorScheme.primary,
            ),
            const SizedBox(height: 12),
            const Text(
              'Futures data is not connected',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 8),
            const Text(
              'The current backend supplies option-chain data from a '
              'local CSV. Futures contract prices, expiry dates, lot sizes, '
              'and margins require a separate suitable data source.',
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }

  // ============================================================
  // STRATEGY EXPLORER
  // ============================================================

  Widget _buildStrategyExplorer(BuildContext context) {
    final theme = Theme.of(context);

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Strategy Explorer',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              'Learn how common options strategies work.',
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 16),
            DropdownButtonFormField<String>(
              initialValue: selectedStrategy,
              isExpanded: true,
              decoration: const InputDecoration(
                labelText: 'Select Strategy',
                border: OutlineInputBorder(),
              ),
              items: strategies.map((strategy) {
                return DropdownMenuItem<String>(
                  value: strategy,
                  child: Text(strategy),
                );
              }).toList(),
              onChanged: (value) {
                if (value == null) return;

                setState(() {
                  selectedStrategy = value;
                });
              },
            ),
            const SizedBox(height: 16),
            _StrategyDescription(
              strategy: selectedStrategy,
            ),
          ],
        ),
      ),
    );
  }

  // ============================================================
  // RISK INFORMATION
  // ============================================================

  Widget _buildRiskInformation(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: const [
            Row(
              children: [
                Icon(Icons.shield_outlined),
                SizedBox(width: 8),
                Text(
                  'Risk Management',
                  style: TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ],
            ),
            SizedBox(height: 16),
            _FeatureRow(
              icon: Icons.money_outlined,
              title: 'Maximum potential loss',
              subtitle:
                  'Requires verified premiums, lot sizes, and contract details.',
            ),
            SizedBox(height: 14),
            _FeatureRow(
              icon: Icons.flag_outlined,
              title: 'Breakeven levels',
              subtitle:
                  'Depends on the selected strategy, premiums, and charges.',
            ),
            SizedBox(height: 14),
            _FeatureRow(
              icon: Icons.science_outlined,
              title: 'Paper testing',
              subtitle:
                  'Test a strategy before considering any real-money trade.',
            ),
          ],
        ),
      ),
    );
  }

  // ============================================================
  // DISCLAIMER
  // ============================================================

  Widget _buildDisclaimer(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Colors.amber.withValues(alpha: 0.10),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(
          color: Colors.amber.withValues(alpha: 0.45),
        ),
      ),
      child: const Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(
            Icons.info_outline,
            color: Colors.amber,
          ),
          SizedBox(width: 10),
          Expanded(
            child: Text(
              'This page currently displays option-chain data from an '
              'undated local CSV. It does not confirm live prices, '
              'calculate verified option Greeks, or place orders. '
              'Options can lose their entire premium, and futures can '
              'produce substantial losses. Do not make trading decisions '
              'using unverified or stale data.',
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// OPTION STRIKE CARD
// ============================================================

class _StrikeCard extends StatelessWidget {
  final OptionStrike strike;

  const _StrikeCard({
    required this.strike,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: [
          // Strike header.
          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(
              horizontal: 16,
              vertical: 12,
            ),
            color: colors.surfaceContainerHighest,
            child: Row(
              children: [
                const Icon(Icons.swap_horiz),
                const SizedBox(width: 8),
                const Text(
                  'STRIKE',
                  style: TextStyle(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const Spacer(),
                Text(
                  _formatNumber(strike.strike),
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w900,
                  ),
                ),
              ],
            ),
          ),

          Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              children: [
                Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Expanded(
                      child: _ContractPanel(
                        title: 'CALL',
                        accent: Colors.green,
                        ltp: strike.callsLtp,
                        iv: strike.callsIv,
                        volume: strike.callsVolume,
                        oi: strike.callsOi,
                        changeOi: strike.callsChangeOi,
                        bid: strike.callsBid,
                        ask: strike.callsAsk,
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: _ContractPanel(
                        title: 'PUT',
                        accent: Colors.red,
                        ltp: strike.putsLtp,
                        iv: strike.putsIv,
                        volume: strike.putsVolume,
                        oi: strike.putsOi,
                        changeOi: strike.putsChangeOi,
                        bid: strike.putsBid,
                        ask: strike.putsAsk,
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 12),
                const Divider(),
                Row(
                  children: [
                    const Expanded(
                      child: Text(
                        'Total open interest',
                        style: TextStyle(
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                    Text(
                      _formatNumber(strike.totalOi),
                      style: const TextStyle(
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(width: 16),
                    const Text(
                      'PCR',
                      style: TextStyle(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(width: 6),
                    Text(
                      _formatDecimal(strike.pcrOi),
                      style: const TextStyle(
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// CALL OR PUT DETAILS
// ============================================================

class _ContractPanel extends StatelessWidget {
  final String title;
  final Color accent;

  final double? ltp;
  final double? iv;
  final double? volume;
  final double? oi;
  final double? changeOi;
  final double? bid;
  final double? ask;

  const _ContractPanel({
    required this.title,
    required this.accent,
    required this.ltp,
    required this.iv,
    required this.volume,
    required this.oi,
    required this.changeOi,
    required this.bid,
    required this.ask,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Container(
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: accent.withValues(alpha: 0.35),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            title,
            style: TextStyle(
              color: accent,
              fontWeight: FontWeight.w900,
              fontSize: 14,
            ),
          ),
          const SizedBox(height: 10),
          const Text(
            'Premium / LTP',
            style: TextStyle(fontSize: 11),
          ),
          const SizedBox(height: 3),
          Text(
            _formatPrice(ltp),
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w900,
            ),
          ),
          const SizedBox(height: 10),
          _DetailLine(
            label: 'IV',
            value: _formatPercent(iv),
          ),
          _DetailLine(
            label: 'Volume',
            value: _formatNumber(volume),
          ),
          _DetailLine(
            label: 'OI',
            value: _formatNumber(oi),
          ),
          _DetailLine(
            label: 'Change OI',
            value: _formatNumber(changeOi),
          ),
          const Divider(height: 18),
          _DetailLine(
            label: 'Bid',
            value: _formatPrice(bid),
          ),
          _DetailLine(
            label: 'Ask',
            value: _formatPrice(ask),
          ),
        ],
      ),
    );
  }
}

class _DetailLine extends StatelessWidget {
  final String label;
  final String value;

  const _DetailLine({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ),
          Flexible(
            child: Text(
              value,
              textAlign: TextAlign.end,
              style: const TextStyle(
                fontWeight: FontWeight.w700,
                fontSize: 11,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// STATUS BADGE
// ============================================================

class _StatusBadge extends StatelessWidget {
  final String label;
  final Color color;

  const _StatusBadge({
    required this.label,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 10,
        vertical: 6,
      ),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: color.withValues(alpha: 0.45),
        ),
      ),
      child: Text(
        label,
        style: TextStyle(
          color: color,
          fontSize: 11,
          fontWeight: FontWeight.w800,
        ),
      ),
    );
  }
}

// ============================================================
// INFORMATION CHIP
// ============================================================

class _InfoChip extends StatelessWidget {
  final String label;
  final String value;

  const _InfoChip({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 10,
        vertical: 7,
      ),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(10),
        color: Theme.of(context).colorScheme.surfaceContainerHighest,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: Theme.of(context).textTheme.bodySmall,
          ),
          const SizedBox(height: 3),
          Text(
            value,
            style: const TextStyle(
              fontWeight: FontWeight.w800,
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// FEATURE ROW
// ============================================================

class _FeatureRow extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;

  const _FeatureRow({
    required this.icon,
    required this.title,
    required this.subtitle,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Icon(
          icon,
          color: theme.colorScheme.primary,
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: const TextStyle(
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                subtitle,
                style: theme.textTheme.bodySmall,
              ),
            ],
          ),
        ),
      ],
    );
  }
}

// ============================================================
// STRATEGY DESCRIPTION
// ============================================================

class _StrategyDescription extends StatelessWidget {
  final String strategy;

  const _StrategyDescription({
    required this.strategy,
  });

  @override
  Widget build(BuildContext context) {
    final descriptions = <String, String>{
      'Bull Call Spread':
          'Buy a call at a lower strike and sell a call at a higher '
              'strike. This bullish strategy has limited risk and limited profit.',
      'Bear Put Spread':
          'Buy a put at a higher strike and sell a put at a lower '
              'strike. This bearish strategy has limited risk and limited profit.',
      'Long Call':
          'Buy a call option to benefit from a sufficiently large rise '
              'in the underlying price. The premium paid is at risk.',
      'Long Put':
          'Buy a put option to benefit from a sufficiently large fall '
              'in the underlying price. The premium paid is at risk.',
      'Long Straddle':
          'Buy a call and a put at the same strike and expiry. The '
              'strategy benefits from a sufficiently large move in either direction.',
      'Long Strangle':
          'Buy an out-of-the-money call and put with the same expiry. '
              'A sufficiently large move may offset the combined premiums.',
    };

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Theme.of(context).colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            strategy,
            style: const TextStyle(
              fontWeight: FontWeight.w800,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            descriptions[strategy] ?? 'Strategy information unavailable.',
          ),
          const SizedBox(height: 10),
          const Text(
            'Illustrative information only. This page does not yet '
            'calculate strategy-specific profit, loss, or breakeven '
            'using verified contract data.',
            style: TextStyle(
              fontSize: 12,
              fontStyle: FontStyle.italic,
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// FORMATTING HELPERS
// ============================================================

String _formatPrice(double? value) {
  if (value == null) return '—';
  return '₹${value.toStringAsFixed(2)}';
}

String _formatNumber(double? value) {
  if (value == null) return '—';

  if (value.abs() >= 1000000) {
    return '${(value / 1000000).toStringAsFixed(2)}M';
  }

  if (value.abs() >= 1000) {
    return '${(value / 1000).toStringAsFixed(2)}K';
  }

  return value.toStringAsFixed(
    value == value.roundToDouble() ? 0 : 2,
  );
}

String _formatDecimal(double? value) {
  if (value == null) return '—';
  return value.toStringAsFixed(2);
}

String _formatPercent(double? value) {
  if (value == null) return '—';
  return '${value.toStringAsFixed(2)}%';
}