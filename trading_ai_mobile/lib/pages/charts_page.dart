import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:intl/intl.dart';

import '../models/trading_models.dart';
import '../services/trading_service.dart';

// ============================================================
// CANDLE MODEL
// ============================================================

class Candle {
  final DateTime time;
  final double open;
  final double high;
  final double low;
  final double close;
  final double volume;
  final double ema9;
  final double ema20;

  const Candle({
    required this.time,
    required this.open,
    required this.high,
    required this.low,
    required this.close,
    required this.volume,
    required this.ema9,
    required this.ema20,
  });

  factory Candle.fromJson(Map<String, dynamic> json) {
    double readNumber(String key) {
      final value = json[key];

      if (value is num) {
        return value.toDouble();
      }

      return double.tryParse(value?.toString() ?? '') ?? 0;
    }

    final rawTime = json['time']?.toString();

    if (rawTime == null) {
      throw const FormatException('A candle has no timestamp.');
    }

    return Candle(
      time: DateTime.parse(rawTime).toLocal(),
      open: readNumber('open'),
      high: readNumber('high'),
      low: readNumber('low'),
      close: readNumber('close'),
      volume: readNumber('volume'),
      ema9: readNumber('ema9'),
      ema20: readNumber('ema20'),
    );
  }
}

// ============================================================
// CHART PAGE
// ============================================================

class ChartsPage extends StatefulWidget {
  const ChartsPage({super.key});

  @override
  State<ChartsPage> createState() => _ChartsPageState();
}

class _ChartsPageState extends State<ChartsPage> {
  static const String baseUrl = 'http://127.0.0.1:8000';

  final TradingService tradingService = TradingService();

  final List<String> symbols = const [
    'HDFCBANK',
    'ICICIBANK',
    'SBIN',
    'RELIANCE',
    'INFY',
    'TCS',
  ];

  String selectedSymbol = 'HDFCBANK';
  String selectedInterval = '5m';

  List<Candle> candles = [];
  Candle? selectedCandle;

  Signal? aiSignal;

  bool loading = true;
  bool signalLoading = true;

  String? errorMessage;
  String? signalError;

  String dataNote = 'Loading market data...';
  String dataSource = 'Yahoo Finance';

  @override
  void initState() {
    super.initState();
    loadCandles();
    loadAiSignal();
  }

  // ==========================================================
  // LOAD CANDLES
  // ==========================================================

  Future<void> loadCandles() async {
    setState(() {
      loading = true;
      errorMessage = null;
    });

    try {
      final uri = Uri.parse(
        '$baseUrl/api/candles/$selectedSymbol',
      ).replace(
        queryParameters: {
          'interval': selectedInterval,
          'limit': '120',
        },
      );

      final response = await http
          .get(
            uri,
            headers: const {
              'Accept': 'application/json',
            },
          )
          .timeout(const Duration(seconds: 45));

      final dynamic decoded = jsonDecode(response.body);

      if (response.statusCode != 200) {
        String message = 'Unable to load candle data.';

        if (decoded is Map<String, dynamic>) {
          final detail = decoded['detail'];

          if (detail is String) {
            message = detail;
          } else if (detail is Map<String, dynamic>) {
            message = detail['error']?.toString() ??
                detail['reason']?.toString() ??
                message;
          }
        }

        throw Exception(message);
      }

      if (decoded is! Map<String, dynamic>) {
        throw Exception('Invalid candle API response.');
      }

      if (decoded['success'] != true) {
        throw Exception(
          'The API did not return successful candle data.',
        );
      }

      final dynamic rawCandles = decoded['candles'];

      if (rawCandles is! List) {
        throw Exception(
          'The API response contains no candle list.',
        );
      }

      final parsedCandles = rawCandles
          .whereType<Map<String, dynamic>>()
          .map(Candle.fromJson)
          .toList();

      if (parsedCandles.isEmpty) {
        throw Exception(
          'No candles are available for this selection.',
        );
      }

      parsedCandles.sort(
        (a, b) => a.time.compareTo(b.time),
      );

      if (!mounted) return;

      setState(() {
        candles = parsedCandles;
        selectedCandle = parsedCandles.last;

        dataNote = decoded['data_note']?.toString() ??
            'Intraday data may be delayed or incomplete.';

        dataSource = decoded['data_source']?.toString() ??
            'Market data provider';

        loading = false;
        errorMessage = null;
      });
    } on TimeoutException {
      if (!mounted) return;

      setState(() {
        loading = false;
        errorMessage = 'The candle request timed out. '
            'Please check the backend and try again.';
      });
    } on FormatException catch (error) {
      if (!mounted) return;

      setState(() {
        loading = false;
        errorMessage = 'Invalid candle response: $error';
      });
    } catch (error) {
      if (!mounted) return;

      setState(() {
        loading = false;
        errorMessage = error.toString();
      });
    }
  }

  // ==========================================================
  // LOAD AI SIGNAL
  // ==========================================================

  Future<void> loadAiSignal() async {
    setState(() {
      signalLoading = true;
      signalError = null;
    });

    try {
      final result = await tradingService.getSignal(
        selectedSymbol,
      );

      if (!mounted) return;

      setState(() {
        aiSignal = result;
        signalLoading = false;
        signalError = null;
      });
    } catch (error) {
      if (!mounted) return;

      setState(() {
        signalLoading = false;
        signalError = error.toString();
      });
    }
  }

  // ==========================================================
  // STOCK AND TIMEFRAME SELECTION
  // ==========================================================

  void changeSymbol(String? value) {
    if (value == null || value == selectedSymbol) {
      return;
    }

    setState(() {
      selectedSymbol = value;

      candles = [];
      selectedCandle = null;

      aiSignal = null;

      errorMessage = null;
      signalError = null;
    });

    loadCandles();
    loadAiSignal();
  }

  void changeInterval(String interval) {
    if (interval == selectedInterval) {
      return;
    }

    setState(() {
      selectedInterval = interval;

      candles = [];
      selectedCandle = null;

      errorMessage = null;
    });

    loadCandles();
  }

  // ==========================================================
  // FORMATTING
  // ==========================================================

  String formatPrice(double value) {
    return '₹${value.toStringAsFixed(2)}';
  }

  String formatVolume(double value) {
    if (value >= 10000000) {
      return '${(value / 10000000).toStringAsFixed(2)} Cr';
    }

    if (value >= 100000) {
      return '${(value / 100000).toStringAsFixed(2)} L';
    }

    if (value >= 1000) {
      return '${(value / 1000).toStringAsFixed(1)} K';
    }

    return value.toStringAsFixed(0);
  }

  // ==========================================================
  // PAGE UI
  // ==========================================================

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return RefreshIndicator(
      onRefresh: () async {
        await Future.wait([
          loadCandles(),
          loadAiSignal(),
        ]);
      },
      child: ListView(
        physics: const AlwaysScrollableScrollPhysics(),
        padding: const EdgeInsets.all(16),
        children: [
          // ----------------------------------------------------
          // HEADER
          // ----------------------------------------------------

          Row(
            children: [
              Expanded(
                child: Text(
                  'Market Charts',
                  style: theme.textTheme.headlineSmall?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              IconButton(
                tooltip: 'Refresh candles',
                onPressed: loading ? null : loadCandles,
                icon: const Icon(Icons.refresh),
              ),
            ],
          ),

          const SizedBox(height: 4),

          Text(
            'Intraday candlestick analysis',
            style: TextStyle(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),

          const SizedBox(height: 20),

          // ----------------------------------------------------
          // STOCK SELECTOR
          // ----------------------------------------------------

          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Select Stock',
                    style: TextStyle(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(height: 10),
                  DropdownButtonFormField<String>(
                    initialValue: selectedSymbol,
                    isExpanded: true,
                    decoration: const InputDecoration(
                      border: OutlineInputBorder(),
                      prefixIcon: Icon(Icons.show_chart),
                    ),
                    items: symbols.map((symbol) {
                      return DropdownMenuItem<String>(
                        value: symbol,
                        child: Text(symbol),
                      );
                    }).toList(),
                    onChanged: changeSymbol,
                  ),
                ],
              ),
            ),
          ),

          const SizedBox(height: 14),

          // ----------------------------------------------------
          // TIMEFRAME SELECTOR
          // ----------------------------------------------------

          Card(
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Candle Timeframe',
                    style: TextStyle(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(height: 12),
                  SizedBox(
                    width: double.infinity,
                    child: SegmentedButton<String>(
                      segments: const [
                        ButtonSegment<String>(
                          value: '3m',
                          label: Text('3 min'),
                        ),
                        ButtonSegment<String>(
                          value: '5m',
                          label: Text('5 min'),
                        ),
                        ButtonSegment<String>(
                          value: '15m',
                          label: Text('15 min'),
                        ),
                      ],
                      selected: {selectedInterval},
                      onSelectionChanged: (selection) {
                        changeInterval(selection.first);
                      },
                    ),
                  ),
                ],
              ),
            ),
          ),

          const SizedBox(height: 14),

          // ----------------------------------------------------
          // CANDLE LOADING / ERROR
          // ----------------------------------------------------

          if (loading)
            const Card(
              child: Padding(
                padding: EdgeInsets.all(40),
                child: Column(
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 16),
                    Text('Fetching intraday candles...'),
                  ],
                ),
              ),
            )
          else if (errorMessage != null)
            _ErrorCard(
              title: 'Unable to load chart',
              message: errorMessage!,
              onRetry: loadCandles,
            )
          else ...[
            // --------------------------------------------------
            // AI SIGNAL CARD
            // --------------------------------------------------

            _buildAiSignalCard(theme),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // SELECTED CANDLE DETAILS
            // --------------------------------------------------

            if (selectedCandle != null)
              _CandleDetails(
                candle: selectedCandle!,
                formatPrice: formatPrice,
                formatVolume: formatVolume,
              ),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // CHART LEGEND
            // --------------------------------------------------

            Card(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: Wrap(
                  spacing: 14,
                  runSpacing: 8,
                  children: const [
                    _Legend(
                      color: Colors.green,
                      label: 'Bullish',
                    ),
                    _Legend(
                      color: Colors.red,
                      label: 'Bearish',
                    ),
                    _Legend(
                      color: Colors.blue,
                      label: 'EMA 9',
                    ),
                    _Legend(
                      color: Colors.orange,
                      label: 'EMA 20',
                    ),
                    _Legend(
                      color: Colors.purple,
                      label: 'AI Entry',
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // CANDLESTICK CHART
            // --------------------------------------------------

            Card(
              clipBehavior: Clip.antiAlias,
              child: Padding(
                padding: const EdgeInsets.fromLTRB(4, 12, 4, 12),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 12,
                      ),
                      child: Text(
                        '$selectedSymbol · $selectedInterval',
                        style: const TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                    ),

                    const SizedBox(height: 8),

                    SizedBox(
                      height: 390,
                      width: double.infinity,
                      child: LayoutBuilder(
                        builder: (context, constraints) {
                          return GestureDetector(
                            behavior: HitTestBehavior.opaque,
                            onTapDown: (details) {
                              const leftPadding = 58.0;

                              final plotWidth =
                                  constraints.maxWidth -
                                  leftPadding -
                                  8;

                              final dx =
                                  details.localPosition.dx -
                                  leftPadding;

                              if (dx < 0 || plotWidth <= 0) {
                                return;
                              }

                              final fraction = dx / plotWidth;

                              final index =
                                  (fraction * candles.length).floor();

                              final safeIndex = index.clamp(
                                0,
                                candles.length - 1,
                              );

                              setState(() {
                                selectedCandle = candles[safeIndex];
                              });
                            },
                            child: CustomPaint(
                              size: Size(
                                constraints.maxWidth,
                                390,
                              ),
                              painter: CandlestickPainter(
                                candles: candles,
                                textColor:
                                    theme.colorScheme.onSurfaceVariant,
                                gridColor: theme.dividerColor,
                                signal: aiSignal,
                              ),
                            ),
                          );
                        },
                      ),
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // CHART INFORMATION
            // --------------------------------------------------

            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Chart Information',
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w800,
                      ),
                    ),
                    const SizedBox(height: 10),

                    _InfoRow(
                      label: 'Stock',
                      value: selectedSymbol,
                    ),

                    _InfoRow(
                      label: 'Data source',
                      value: dataSource,
                    ),

                    _InfoRow(
                      label: 'Candles loaded',
                      value: '${candles.length}',
                    ),

                    _InfoRow(
                      label: 'Timeframe',
                      value: selectedInterval,
                    ),

                    _InfoRow(
                      label: 'AI model timeframe',
                      value: 'Hourly',
                    ),

                    const SizedBox(height: 8),

                    Text(
                      dataNote,
                      style: TextStyle(
                        fontSize: 12,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ),

            const SizedBox(height: 12),

            // --------------------------------------------------
            // RISK NOTICE
            // --------------------------------------------------

            Card(
              color: theme.colorScheme.primaryContainer,
              child: const Padding(
                padding: EdgeInsets.all(16),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.info_outline),
                    SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        'Candlestick charts and AI signals are '
                        'informational tools, not guarantees of '
                        'future price movements. The existing AI '
                        'model uses hourly data and has not been '
                        'validated specifically for 3-minute, '
                        '5-minute, or 15-minute trading. Test '
                        'predictions through backtesting and paper '
                        'trading before considering real trades.',
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  // ==========================================================
  // AI SIGNAL CARD
  // ==========================================================

  Widget _buildAiSignalCard(ThemeData theme) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.psychology_alt_outlined),
                const SizedBox(width: 8),

                const Expanded(
                  child: Text(
                    'AI Trading Signal',
                    style: TextStyle(
                      fontSize: 17,
                      fontWeight: FontWeight.w800,
                    ),
                  ),
                ),

                IconButton(
                  tooltip: 'Refresh AI prediction',
                  onPressed: signalLoading ? null : loadAiSignal,
                  icon: const Icon(Icons.refresh),
                ),
              ],
            ),

            const SizedBox(height: 8),

            if (signalLoading)
              const Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  LinearProgressIndicator(),
                  SizedBox(height: 8),
                  Text('Loading AI prediction...'),
                ],
              )
            else if (signalError != null)
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Unable to load the AI prediction.',
                    style: TextStyle(
                      color: theme.colorScheme.error,
                      fontWeight: FontWeight.w600,
                    ),
                  ),

                  const SizedBox(height: 6),

                  SelectableText(
                    signalError!,
                    style: TextStyle(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontSize: 12,
                    ),
                  ),

                  Align(
                    alignment: Alignment.centerRight,
                    child: TextButton.icon(
                      onPressed: loadAiSignal,
                      icon: const Icon(Icons.refresh),
                      label: const Text('Retry'),
                    ),
                  ),
                ],
              )
            else if (aiSignal != null)
              _buildSignalDetails(aiSignal!, theme)
            else
              const Text('No AI prediction is available.'),
          ],
        ),
      ),
    );
  }

  Widget _buildSignalDetails(
    Signal signal,
    ThemeData theme,
  ) {
    final Color signalColor;

    final IconData signalIcon;

    switch (signal.signal) {
      case TradeSignal.buy:
        signalColor = Colors.green;
        signalIcon = Icons.trending_up;
        break;

      case TradeSignal.sell:
        signalColor = Colors.red;
        signalIcon = Icons.trending_down;
        break;

      case TradeSignal.noTrade:
        signalColor = Colors.orange;
        signalIcon = Icons.horizontal_rule;
        break;
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        // Signal badge.
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 14,
            vertical: 9,
          ),
          decoration: BoxDecoration(
            color: signalColor.withValues(alpha: 0.12),
            borderRadius: BorderRadius.circular(10),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                signalIcon,
                color: signalColor,
              ),
              const SizedBox(width: 8),
              Text(
                signal.signalText,
                style: TextStyle(
                  color: signalColor,
                  fontWeight: FontWeight.w900,
                  fontSize: 16,
                ),
              ),
            ],
          ),
        ),

        const SizedBox(height: 16),

        // Signal prices and confidence.
        Wrap(
          spacing: 24,
          runSpacing: 16,
          children: [
            _SignalMetric(
              label: 'Entry',
              value: formatPrice(signal.price),
            ),

            _SignalMetric(
              label: 'Target',
              value: signal.target == null
                  ? 'Unavailable'
                  : formatPrice(signal.target!),
            ),

            _SignalMetric(
              label: 'Stop-loss',
              value: signal.stopLoss == null
                  ? 'Unavailable'
                  : formatPrice(signal.stopLoss!),
            ),

            _SignalMetric(
              label: 'Confidence',
              value:
                  '${signal.sellProbability.toStringAsFixed(1)}%',
            ),
          ],
        ),

        const SizedBox(height: 14),

        Text(
          'Prediction time: ${signal.time}',
          style: TextStyle(
            fontSize: 12,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),

        if (signal.reason.isNotEmpty) ...[
          const SizedBox(height: 10),

          const Text(
            'Model explanation',
            style: TextStyle(
              fontWeight: FontWeight.w700,
            ),
          ),

          const SizedBox(height: 4),

          Text(
            signal.reason,
            style: const TextStyle(
              fontSize: 13,
            ),
          ),
        ],

        const SizedBox(height: 12),

        Text(
          'This prediction uses the existing hourly model. '
          'It is not a separate prediction for the selected '
          'intraday candle timeframe.',
          style: TextStyle(
            fontSize: 12,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}

// ============================================================
// ERROR CARD
// ============================================================

class _ErrorCard extends StatelessWidget {
  final String title;
  final String message;
  final VoidCallback onRetry;

  const _ErrorCard({
    required this.title,
    required this.message,
    required this.onRetry,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          children: [
            Icon(
              Icons.cloud_off,
              size: 48,
              color: theme.colorScheme.error,
            ),

            const SizedBox(height: 12),

            Text(
              title,
              style: const TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 8),

            SelectableText(
              message,
              textAlign: TextAlign.center,
            ),

            const SizedBox(height: 16),

            FilledButton.icon(
              onPressed: onRetry,
              icon: const Icon(Icons.refresh),
              label: const Text('Try Again'),
            ),
          ],
        ),
      ),
    );
  }
}

// ============================================================
// SELECTED CANDLE DETAILS
// ============================================================

class _CandleDetails extends StatelessWidget {
  final Candle candle;
  final String Function(double) formatPrice;
  final String Function(double) formatVolume;

  const _CandleDetails({
    required this.candle,
    required this.formatPrice,
    required this.formatVolume,
  });

  @override
  Widget build(BuildContext context) {
    final bullish = candle.close >= candle.open;
    final color = bullish ? Colors.green : Colors.red;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              DateFormat('dd MMM yyyy · HH:mm').format(candle.time),
              style: TextStyle(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
                fontSize: 12,
              ),
            ),

            const SizedBox(height: 12),

            Row(
              children: [
                Expanded(
                  child: Text(
                    formatPrice(candle.close),
                    style: TextStyle(
                      fontSize: 25,
                      fontWeight: FontWeight.w800,
                      color: color,
                    ),
                  ),
                ),

                Text(
                  bullish ? 'BULLISH' : 'BEARISH',
                  style: TextStyle(
                    color: color,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),

            const Divider(height: 24),

            Row(
              children: [
                _PriceDetail(
                  label: 'OPEN',
                  value: formatPrice(candle.open),
                ),

                _PriceDetail(
                  label: 'HIGH',
                  value: formatPrice(candle.high),
                ),
              ],
            ),

            const SizedBox(height: 14),

            Row(
              children: [
                _PriceDetail(
                  label: 'LOW',
                  value: formatPrice(candle.low),
                ),

                _PriceDetail(
                  label: 'VOLUME',
                  value: formatVolume(candle.volume),
                ),
              ],
            ),

            const Divider(height: 24),

            Row(
              children: [
                _PriceDetail(
                  label: 'EMA 9',
                  value: formatPrice(candle.ema9),
                ),

                _PriceDetail(
                  label: 'EMA 20',
                  value: formatPrice(candle.ema20),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

// ============================================================
// PRICE DETAIL
// ============================================================

class _PriceDetail extends StatelessWidget {
  final String label;
  final String value;

  const _PriceDetail({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return Expanded(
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
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// SIGNAL METRIC
// ============================================================

class _SignalMetric extends StatelessWidget {
  final String label;
  final String value;

  const _SignalMetric({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 125,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: TextStyle(
              fontSize: 12,
              color: Theme.of(context).colorScheme.onSurfaceVariant,
            ),
          ),

          const SizedBox(height: 4),

          Text(
            value,
            style: const TextStyle(
              fontSize: 15,
              fontWeight: FontWeight.w800,
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// CHART LEGEND
// ============================================================

class _Legend extends StatelessWidget {
  final Color color;
  final String label;

  const _Legend({
    required this.color,
    required this.label,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 12,
          height: 12,
          decoration: BoxDecoration(
            color: color,
            borderRadius: BorderRadius.circular(3),
          ),
        ),

        const SizedBox(width: 6),

        Text(
          label,
          style: const TextStyle(
            fontSize: 12,
          ),
        ),
      ],
    );
  }
}

// ============================================================
// INFORMATION ROW
// ============================================================

class _InfoRow extends StatelessWidget {
  final String label;
  final String value;

  const _InfoRow({
    required this.label,
    required this.value,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        children: [
          Expanded(
            child: Text(label),
          ),

          const SizedBox(width: 8),

          Flexible(
            child: Text(
              value,
              textAlign: TextAlign.end,
              style: const TextStyle(
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

// ============================================================
// CANDLESTICK PAINTER
// ============================================================

class CandlestickPainter extends CustomPainter {
  final List<Candle> candles;
  final Color textColor;
  final Color gridColor;
  final Signal? signal;

  CandlestickPainter({
    required this.candles,
    required this.textColor,
    required this.gridColor,
    this.signal,
  });

  static const double leftPadding = 58;
  static const double rightPadding = 8;

  @override
  void paint(Canvas canvas, Size size) {
    if (candles.isEmpty) return;

    final plotWidth = size.width - leftPadding - rightPadding;

    if (plotWidth <= 0) return;

    final priceTop = 12.0;
    final priceBottom = size.height * 0.62;
    final volumeTop = size.height * 0.72;
    final volumeBottom = size.height * 0.88;
    final timeLabelY = size.height * 0.91;

    final minPrice = candles
        .map((c) => c.low)
        .reduce(math.min);

    final maxPrice = candles
        .map((c) => c.high)
        .reduce(math.max);

    // Include the current candle range and EMA values.
    // Signal levels are included only if they are close enough
    // to the candle range, preventing extreme prices from
    // compressing the entire chart.
    var visibleMin = minPrice;
    var visibleMax = maxPrice;

    final candleRange = math.max(
      maxPrice - minPrice,
      maxPrice.abs() * 0.002,
    );

    void considerPrice(double? value) {
      if (value == null ||
          !value.isFinite ||
          value <= 0) {
        return;
      }

      if (value >= minPrice - candleRange * 0.35 &&
          value <= maxPrice + candleRange * 0.35) {
        visibleMin = math.min(visibleMin, value);
        visibleMax = math.max(visibleMax, value);
      }
    }

    if (signal != null) {
      considerPrice(signal!.price);
      considerPrice(signal!.target);
      considerPrice(signal!.stopLoss);
    }

    final pricePadding = math.max(
      (visibleMax - visibleMin) * 0.08,
      visibleMax.abs() * 0.001,
    );

    final low = visibleMin - pricePadding;
    final high = visibleMax + pricePadding;

    final priceRange = math.max(high - low, 0.01);

    double priceY(double price) {
      return priceBottom -
          ((price - low) / priceRange) *
              (priceBottom - priceTop);
    }

    double candleX(int index) {
      return leftPadding +
          ((index + 0.5) / candles.length) * plotWidth;
    }

    final gridPaint = Paint()
      ..color = gridColor.withValues(alpha: 0.35)
      ..strokeWidth = 0.7;

    final labelStyle = TextStyle(
      color: textColor,
      fontSize: 10,
    );

    // --------------------------------------------------------
    // PRICE GRID
    // --------------------------------------------------------

    for (int i = 0; i <= 5; i++) {
      final fraction = i / 5;

      final y = priceTop +
          fraction * (priceBottom - priceTop);

      canvas.drawLine(
        Offset(leftPadding, y),
        Offset(size.width - rightPadding, y),
        gridPaint,
      );

      final price = high - fraction * priceRange;

      _drawText(
        canvas,
        price.toStringAsFixed(1),
        Offset(2, y - 6),
        labelStyle,
      );
    }

    // --------------------------------------------------------
    // VOLUME GRID
    // --------------------------------------------------------

    canvas.drawLine(
      Offset(leftPadding, volumeTop),
      Offset(size.width - rightPadding, volumeTop),
      gridPaint,
    );

    canvas.drawLine(
      Offset(leftPadding, volumeBottom),
      Offset(size.width - rightPadding, volumeBottom),
      gridPaint,
    );

    final maxVolume = candles
        .map((c) => c.volume)
        .reduce(math.max);

    final candleSlot = plotWidth / candles.length;

    final bodyWidth = math.max(
      1.0,
      math.min(10.0, candleSlot * 0.58),
    );

    // --------------------------------------------------------
    // VOLUME BARS
    // --------------------------------------------------------

    for (int i = 0; i < candles.length; i++) {
      final candle = candles[i];
      final x = candleX(i);

      final color = candle.close >= candle.open
          ? Colors.green
          : Colors.red;

      final fraction = maxVolume > 0
          ? candle.volume / maxVolume
          : 0.0;

      final volumeHeight =
          fraction * (volumeBottom - volumeTop);

      final volumePaint = Paint()
        ..color = color.withValues(alpha: 0.65);

      canvas.drawRect(
        Rect.fromLTWH(
          x - bodyWidth / 2,
          volumeBottom - volumeHeight,
          bodyWidth,
          volumeHeight,
        ),
        volumePaint,
      );
    }

    // --------------------------------------------------------
    // CANDLE WICKS AND BODIES
    // --------------------------------------------------------

    for (int i = 0; i < candles.length; i++) {
      final candle = candles[i];
      final x = candleX(i);

      final bullish = candle.close >= candle.open;

      final color = bullish
          ? Colors.green
          : Colors.red;

      final wickPaint = Paint()
        ..color = color
        ..strokeWidth = 1.3;

      canvas.drawLine(
        Offset(x, priceY(candle.high)),
        Offset(x, priceY(candle.low)),
        wickPaint,
      );

      final openY = priceY(candle.open);
      final closeY = priceY(candle.close);

      final bodyTop = math.min(openY, closeY);

      final bodyHeight = math.max(
        (closeY - openY).abs(),
        1.3,
      );

      final bodyPaint = Paint()
        ..color = color
        ..style = PaintingStyle.fill;

      canvas.drawRect(
        Rect.fromLTWH(
          x - bodyWidth / 2,
          bodyTop,
          bodyWidth,
          bodyHeight,
        ),
        bodyPaint,
      );
    }

    // --------------------------------------------------------
    // EMA 9
    // --------------------------------------------------------

    _drawEma(
      canvas: canvas,
      candles: candles,
      candleX: candleX,
      priceY: priceY,
      selector: (c) => c.ema9,
      color: Colors.blue,
    );

    // --------------------------------------------------------
    // EMA 20
    // --------------------------------------------------------

    _drawEma(
      canvas: canvas,
      candles: candles,
      candleX: candleX,
      priceY: priceY,
      selector: (c) => c.ema20,
      color: Colors.orange,
    );

    // --------------------------------------------------------
    // AI ENTRY, TARGET, AND STOP-LOSS LEVELS
    // --------------------------------------------------------

    if (signal != null) {
      final levels =
          <({String label, double price, Color color})>[
        (
          label: 'ENTRY',
          price: signal!.price,
          color: Colors.purple,
        ),
        if (signal!.target != null)
          (
            label: 'TARGET',
            price: signal!.target!,
            color: Colors.green,
          ),
        if (signal!.stopLoss != null)
          (
            label: 'STOP',
            price: signal!.stopLoss!,
            color: Colors.red,
          ),
      ];

      final visibleLevels = levels.where((level) {
        return level.price.isFinite &&
            level.price > 0 &&
            level.price >= low &&
            level.price <= high;
      }).toList();

      for (final level in visibleLevels) {
        final y = priceY(level.price);

        final linePaint = Paint()
          ..color = level.color
          ..strokeWidth = 1.4
          ..style = PaintingStyle.stroke;

        canvas.drawLine(
          Offset(leftPadding, y),
          Offset(size.width - rightPadding, y),
          linePaint,
        );

        // Draw a small label close to the left edge.
        // Keep it inside the chart's price area.
        final labelY = (y - 12).clamp(
          priceTop,
          priceBottom - 12,
        );

        _drawText(
          canvas,
          '${level.label} ${level.price.toStringAsFixed(2)}',
          Offset(leftPadding + 4, labelY),
          TextStyle(
            color: level.color,
            fontSize: 9,
            fontWeight: FontWeight.bold,
          ),
        );
      }
    }

    // --------------------------------------------------------
    // LATEST CLOSE LINE
    // --------------------------------------------------------

    final lastClose = candles.last.close;
    final lastY = priceY(lastClose);

    final closePaint = Paint()
      ..color = Colors.blue
      ..strokeWidth = 1
      ..style = PaintingStyle.stroke;

    canvas.drawLine(
      Offset(leftPadding, lastY),
      Offset(size.width - rightPadding, lastY),
      closePaint,
    );

    // --------------------------------------------------------
    // TIME LABELS
    // --------------------------------------------------------

    final labelCount = math.min(5, candles.length);

    for (int i = 0; i < labelCount; i++) {
      final index = labelCount == 1
          ? candles.length - 1
          : (i * (candles.length - 1) /
                  (labelCount - 1))
              .round();

      final x = candleX(index);

      _drawText(
        canvas,
        DateFormat('HH:mm').format(candles[index].time),
        Offset(x - 17, timeLabelY),
        labelStyle,
      );
    }

    // --------------------------------------------------------
    // AXIS LABELS
    // --------------------------------------------------------

    _drawText(
      canvas,
      'VOLUME',
      const Offset(4, 0),
      labelStyle,
    );

    _drawText(
      canvas,
      'OHLC',
      Offset(4, priceTop),
      labelStyle,
    );
  }

  // ==========================================================
  // DRAW EMA LINE
  // ==========================================================

  void _drawEma({
    required Canvas canvas,
    required List<Candle> candles,
    required double Function(int) candleX,
    required double Function(double) priceY,
    required double Function(Candle) selector,
    required Color color,
  }) {
    if (candles.length < 2) return;

    final path = Path();

    for (int i = 0; i < candles.length; i++) {
      final x = candleX(i);
      final value = selector(candles[i]);

      if (!value.isFinite || value <= 0) {
        continue;
      }

      final y = priceY(value);

      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }

    final paint = Paint()
      ..color = color
      ..strokeWidth = 1.7
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;

    canvas.drawPath(path, paint);
  }

  // ==========================================================
  // DRAW TEXT
  // ==========================================================

  void _drawText(
    Canvas canvas,
    String text,
    Offset offset,
    TextStyle style,
  ) {
    final painter = TextPainter(
      text: TextSpan(
        text: text,
        style: style,
      ),
      textDirection: ui.TextDirection.ltr,
      maxLines: 1,
    )..layout();

    painter.paint(canvas, offset);
  }

  @override
  bool shouldRepaint(covariant CandlestickPainter oldDelegate) {
    return oldDelegate.candles != candles ||
        oldDelegate.signal != signal ||
        oldDelegate.textColor != textColor ||
        oldDelegate.gridColor != gridColor;
  }
}