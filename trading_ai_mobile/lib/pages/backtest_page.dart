import 'package:flutter/material.dart';

import '../services/trading_service.dart';

class BacktestPage extends StatefulWidget {
  const BacktestPage({super.key});

  @override
  State<BacktestPage> createState() => _BacktestPageState();
}

class _BacktestPageState extends State<BacktestPage> {
  final TradingService _service = TradingService();

  late Future<Map<String, dynamic>> _summaryFuture;

  @override
  void initState() {
    super.initState();
    _load();
  }

  void _load() {
    _summaryFuture = _service.getBacktestSummary();
  }

  double? _number(dynamic value) {
    if (value is num) return value.toDouble();
    if (value == null) return null;
    return double.tryParse(value.toString());
  }

  String _text(
    Map<String, dynamic> map,
    List<String> keys, {
    String fallback = '-',
  }) {
    for (final key in keys) {
      final value = map[key];
      if (value != null) return value.toString();
    }
    return fallback;
  }

  double? _firstNumber(
    Map<String, dynamic> map,
    List<String> keys,
  ) {
    for (final key in keys) {
      final value = _number(map[key]);
      if (value != null) return value;
    }
    return null;
  }

  Map<String, dynamic> _map(
    Map<String, dynamic> source,
    List<String> keys,
  ) {
    for (final key in keys) {
      final value = source[key];
      if (value is Map<String, dynamic>) return value;

      if (value is Map) {
        return Map<String, dynamic>.from(value);
      }
    }
    return <String, dynamic>{};
  }

  List<dynamic> _list(
    Map<String, dynamic> source,
    List<String> keys,
  ) {
    for (final key in keys) {
      final value = source[key];
      if (value is List) return value;
    }
    return <dynamic>[];
  }

  String _percent(double? value, {bool signed = false}) {
    if (value == null) return 'N/A';

    final prefix = signed && value > 0 ? '+' : '';
    return '$prefix${value.toStringAsFixed(2)}%';
  }

  String _decimal(double? value) {
    if (value == null) return 'N/A';
    return value.toStringAsFixed(2);
  }

  Color _pnlColor(double? value) {
    if (value == null) return Colors.grey;
    if (value > 0) return Colors.green;
    if (value < 0) return Colors.red;
    return Colors.grey;
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Historical Backtest'),
        actions: [
          IconButton(
            tooltip: 'Refresh backtest',
            onPressed: () {
              setState(_load);
            },
            icon: const Icon(Icons.refresh),
          ),
        ],
      ),
      body: FutureBuilder<Map<String, dynamic>>(
        future: _summaryFuture,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.waiting &&
              !snapshot.hasData) {
            return const Center(
              child: CircularProgressIndicator(),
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
                    const SizedBox(height: 12),
                    const Text(
                      'Could not load backtest results.',
                      style: TextStyle(
                        fontSize: 17,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      '${snapshot.error}',
                      textAlign: TextAlign.center,
                    ),
                    const SizedBox(height: 16),
                    FilledButton.icon(
                      onPressed: () {
                        setState(_load);
                      },
                      icon: const Icon(Icons.refresh),
                      label: const Text('Retry'),
                    ),
                  ],
                ),
              ),
            );
          }

          final data = snapshot.data ?? <String, dynamic>{};

          final holdout = _map(data, [
            'holdout',
            'holdout_summary',
            'holdout_results',
          ]);

          final aggregate = _map(data, [
            'cost_free_aggregate',
            'aggregate',
            'summary',
          ]);

          final stocks = _list(data, [
            'per_stock',
            'stocks',
            'stock_results',
          ]);

          final costs = _list(data, [
            'cost_sensitivity',
            'cost_sensitivity_results',
          ]);

          final holdoutTrades = _firstNumber(data, [
                'holdout_trades',
              ]) ??
              _firstNumber(holdout, [
                'trades',
                'trade_count',
                'total_trades',
              ]) ??
              _firstNumber(aggregate, [
                'trades',
                'trade_count',
                'total_trades',
              ]);

          final grossPnl = _firstNumber(aggregate, [
                'gross_pnl_percent',
                'gross_pnl',
                'summed_stock_pnl_percent',
              ]) ??
              _firstNumber(data, [
                'summed_stock_pnl_percent',
                'gross_pnl_percent',
              ]);

          final netPnl = _firstNumber(aggregate, [
            'net_pnl_percent',
            'net_pnl',
          ]);

          final profitableStocks = _firstNumber(data, [
            'profitable_stocks',
          ]);

          final evaluatedStocks = _firstNumber(data, [
            'stocks_evaluated',
          ]);

          final strategy = _text(data, [
            'strategy',
            'strategy_name',
          ]);

          final sourceFiles = data['source_files'];

          final dataStatus = _text(data, [
            'data_status',
          ], fallback: 'historical_results');

          return RefreshIndicator(
            onRefresh: () async {
              setState(_load);
              try {
                await _summaryFuture;
              } catch (_) {
                // FutureBuilder will display the error.
              }
            },
            child: ListView(
              physics: const AlwaysScrollableScrollPhysics(),
              padding: const EdgeInsets.fromLTRB(16, 12, 16, 32),
              children: [
                _noticeCard(
                  icon: Icons.history,
                  title: 'Historical results only',
                  message:
                      'These figures come from saved backtest results. '
                      'They are not live predictions and do not guarantee '
                      'future profitability.',
                ),
                const SizedBox(height: 16),

                _sectionHeading('Backtest Overview'),

                Card(
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          strategy,
                          style: const TextStyle(
                            fontSize: 17,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text('Data status: $dataStatus'),
                        const SizedBox(height: 16),
                        Row(
                          children: [
                            Expanded(
                              child: _metric(
                                'Holdout Trades',
                                holdoutTrades == null
                                    ? 'N/A'
                                    : holdoutTrades
                                        .toStringAsFixed(0),
                                Icons.receipt_long,
                              ),
                            ),
                            Expanded(
                              child: _metric(
                                'Profitable Stocks',
                                profitableStocks == null ||
                                        evaluatedStocks == null
                                    ? 'N/A'
                                    : '${profitableStocks.toStringAsFixed(0)}'
                                        '/${evaluatedStocks.toStringAsFixed(0)}',
                                Icons.trending_up,
                              ),
                            ),
                          ],
                        ),
                        const Divider(height: 28),
                        Row(
                          children: [
                            Expanded(
                              child: _metric(
                                'Gross P&L',
                                _percent(grossPnl, signed: true),
                                Icons.show_chart,
                                valueColor: _pnlColor(grossPnl),
                              ),
                            ),
                            Expanded(
                              child: _metric(
                                'Net P&L',
                                _percent(netPnl, signed: true),
                                Icons.account_balance_wallet_outlined,
                                valueColor: _pnlColor(netPnl),
                              ),
                            ),
                          ],
                        ),
                        if (aggregate.isEmpty) ...[
                          const SizedBox(height: 12),
                          const Text(
                            'Aggregate cost-adjusted results were not '
                            'included in this API response.',
                            style: TextStyle(fontSize: 12),
                          ),
                        ],
                      ],
                    ),
                  ),
                ),

                const SizedBox(height: 24),
                _sectionHeading('Results by Stock'),

                if (stocks.isEmpty)
                  _emptyCard(
                    'No per-stock results were provided by the API.',
                  )
                else
                  ...stocks.map((item) {
                    if (item is! Map) {
                      return const SizedBox.shrink();
                    }

                    final stock =
                        Map<String, dynamic>.from(item);

                    final symbol = _text(stock, [
                      'symbol',
                      'ticker',
                      'stock',
                    ]);

                    final pnl = _firstNumber(stock, [
                      'holdout_pnl_percent',
                      'holdout_pnl',
                      'pnl_percent',
                      'pnl',
                    ]);

                    final trades = _firstNumber(stock, [
                      'holdout_trades',
                      'trades',
                      'trade_count',
                    ]);

                    final winRate = _firstNumber(stock, [
                      'holdout_win_rate_percent',
                      'holdout_win_rate',
                      'win_rate_percent',
                      'win_rate',
                    ]);

                    final profitFactor = _firstNumber(stock, [
                      'holdout_profit_factor',
                      'profit_factor',
                      'pf',
                    ]);

                    final drawdown = _firstNumber(stock, [
                      'holdout_max_drawdown_percent',
                      'max_drawdown_percent',
                      'max_drawdown',
                      'drawdown',
                    ]);

                    return Card(
                      margin: const EdgeInsets.only(bottom: 10),
                      child: Padding(
                        padding: const EdgeInsets.all(14),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              children: [
                                Expanded(
                                  child: Text(
                                    symbol.replaceAll('.NS', ''),
                                    style: const TextStyle(
                                      fontSize: 16,
                                      fontWeight: FontWeight.bold,
                                    ),
                                  ),
                                ),
                                Text(
                                  _percent(pnl, signed: true),
                                  style: TextStyle(
                                    fontWeight: FontWeight.bold,
                                    color: _pnlColor(pnl),
                                  ),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            Row(
                              children: [
                                Expanded(
                                  child: _smallMetric(
                                    'Holdout Trades',
                                    trades?.toStringAsFixed(0) ?? 'N/A',
                                  ),
                                ),
                                Expanded(
                                  child: _smallMetric(
                                    'Win Rate',
                                    _percent(winRate),
                                  ),
                                ),
                                Expanded(
                                  child: _smallMetric(
                                    'Profit Factor',
                                    _decimal(profitFactor),
                                  ),
                                ),
                              ],
                            ),
                            if (drawdown != null) ...[
                              const SizedBox(height: 10),
                              _smallMetric(
                                'Maximum Drawdown',
                                _percent(drawdown),
                              ),
                            ],
                          ],
                        ),
                      ),
                    );
                  }),

                const SizedBox(height: 24),
                _sectionHeading('Transaction Cost Sensitivity'),

                _noticeCard(
                  icon: Icons.payments_outlined,
                  title: 'Costs matter',
                  message:
                      'Brokerage, taxes, spread, slippage and execution '
                      'can reduce or eliminate historical returns. '
                      'Check the cost assumptions before interpreting '
                      'these results.',
                ),

                const SizedBox(height: 10),

                if (costs.isEmpty)
                  _emptyCard(
                    'No cost-sensitivity results were provided by the API.',
                  )
                else
                  ...costs.map((item) {
                    if (item is! Map) {
                      return const SizedBox.shrink();
                    }

                    final row =
                        Map<String, dynamic>.from(item);

                    final cost = _firstNumber(row, [
                      'cost_per_trade_percent',
                      'cost_percent',
                      'cost_per_trade',
                      'cost',
                    ]);

                    final net = _firstNumber(row, [
                      'net_pnl_percent',
                      'net_pnl',
                      'net_return_percent',
                    ]);

                    return Card(
                      child: ListTile(
                        dense: true,
                        leading: const Icon(Icons.price_change),
                        title: Text(
                          'Cost / trade: ${_percent(cost)}',
                        ),
                        trailing: Text(
                          _percent(net, signed: true),
                          style: TextStyle(
                            fontWeight: FontWeight.bold,
                            color: _pnlColor(net),
                          ),
                        ),
                      ),
                    );
                  }),

                const SizedBox(height: 24),
                _sectionHeading('Methodology & Limitations'),

                _noticeCard(
                  icon: Icons.science_outlined,
                  title: 'Backtest interpretation',
                  message:
                      'Historical performance is sensitive to the '
                      'selected period, model, trading thresholds, '
                      'transaction costs and execution assumptions. '
                      'Backtest results can differ materially from '
                      'paper trading and live market performance.',
                ),

                if (sourceFiles != null) ...[
                  const SizedBox(height: 12),
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          const Text(
                            'Result source files',
                            style: TextStyle(
                              fontWeight: FontWeight.bold,
                            ),
                          ),
                          const SizedBox(height: 8),
                          Text(sourceFiles.toString()),
                        ],
                      ),
                    ),
                  ),
                ],

                const SizedBox(height: 12),
                const Text(
                  'This screen reports the backend response; '
                  'it does not retrain the model or place orders.',
                  style: TextStyle(fontSize: 12),
                  textAlign: TextAlign.center,
                ),
              ],
            ),
          );
        },
      ),
    );
  }

  Widget _sectionHeading(String title) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Text(
        title,
        style: const TextStyle(
          fontSize: 19,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
  }

  Widget _metric(
    String label,
    String value,
    IconData icon, {
    Color? valueColor,
  }) {
    return Padding(
      padding: const EdgeInsets.all(6),
      child: Column(
        children: [
          Icon(icon, size: 22),
          const SizedBox(height: 7),
          Text(
            value,
            textAlign: TextAlign.center,
            style: TextStyle(
              fontSize: 19,
              fontWeight: FontWeight.bold,
              color: valueColor,
            ),
          ),
          const SizedBox(height: 5),
          Text(
            label,
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 12),
          ),
        ],
      ),
    );
  }

  Widget _smallMetric(String label, String value) {
    return Padding(
      padding: const EdgeInsets.only(right: 6),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            value,
            style: const TextStyle(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 3),
          Text(
            label,
            style: const TextStyle(
              fontSize: 11,
              color: Colors.grey,
            ),
          ),
        ],
      ),
    );
  }

  Widget _noticeCard({
    required IconData icon,
    required String title,
    required String message,
  }) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon),
            const SizedBox(width: 12),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    title,
                    style: const TextStyle(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 5),
                  Text(message),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _emptyCard(String message) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Text(message),
      ),
    );
  }
}
