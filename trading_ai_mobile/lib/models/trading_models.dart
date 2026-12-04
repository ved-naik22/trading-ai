
enum TradeSignal { buy, sell, noTrade }

class Signal {
  final String symbol;
  final String time;
  final double price;

  // Null means the API has not supplied a BUY probability.
  final double? buyProbability;

  final double sellProbability;
  final double threshold;
  final TradeSignal signal;
  final double? target;
  final double? stopLoss;
  final int maxHoldingMinutes;
  final String reason;

  const Signal({
    required this.symbol,
    required this.time,
    required this.price,
    this.buyProbability,
    required this.sellProbability,
    required this.threshold,
    required this.signal,
    this.target,
    this.stopLoss,
    required this.maxHoldingMinutes,
    this.reason = '',
  });

  String get displayName => symbol.replaceAll('.NS', '');

  String get signalText {
    switch (signal) {
      case TradeSignal.buy:
        return 'BUY';
      case TradeSignal.sell:
        return 'SELL';
      case TradeSignal.noTrade:
        return 'NO TRADE';
    }
  }
}

class PaperTrade {
  final String id;
  final String symbol;
  final TradeSignal side;
  final double entry;
  final double? exit;
  final double? pnlPercent;
  final String status;
  final String result;
  final String entryTime;
  final String? exitTime;
  final double? target;
  final double? stopLoss;
  final double quantity;

  const PaperTrade({
    this.id = '',
    required this.symbol,
    required this.side,
    required this.entry,
    this.exit,
    this.pnlPercent,
    this.status = 'CLOSED',
    required this.result,
    required this.entryTime,
    this.exitTime,
    this.target,
    this.stopLoss,
    this.quantity = 1,
  });

  bool get isOpen => status.toUpperCase() == 'OPEN';

  bool get isClosed => !isOpen;

  factory PaperTrade.fromJson(Map<String, dynamic> json) {
    dynamic readValue(List<String> keys) {
      for (final key in keys) {
        final value = json[key];
        if (value != null) return value;
      }
      return null;
    }

    String readText(
      List<String> keys, {
      String fallback = '',
    }) {
      final value = readValue(keys);
      return value?.toString() ?? fallback;
    }

    double? readNumber(List<String> keys) {
      final value = readValue(keys);

      if (value is num) return value.toDouble();
      if (value == null) return null;

      return double.tryParse(value.toString());
    }

    final sideText = readText(
      ['side', 'trade_type', 'direction'],
      fallback: 'BUY',
    ).toUpperCase();

    final statusText = readText(
      ['status', 'trade_status'],
      fallback: 'CLOSED',
    ).toUpperCase();

    final entryValue = readNumber([
      'entry_price',
      'entryPrice',
      'entry',
    ]);

    if (entryValue == null) {
      throw FormatException(
        'Paper trade is missing a valid entry price: $json',
      );
    }

    final exitValue = readNumber([
      'exit_price',
      'exitPrice',
      'exit',
    ]);

    final exitTimeValue = readText([
      'exit_time',
      'exitTime',
      'closed_at',
      'closedAt',
    ]);

    return PaperTrade(
      id: readText(
        ['id', 'trade_id', 'tradeId'],
      ),
      symbol: readText(
        ['symbol', 'ticker'],
        fallback: 'UNKNOWN',
      ),
      side: sideText == 'BUY'
          ? TradeSignal.buy
          : sideText == 'SELL'
              ? TradeSignal.sell
              : TradeSignal.noTrade,
      entry: entryValue,
      exit: exitValue,
      pnlPercent: readNumber([
        'pnl_percent',
        'pnlPercent',
        'profit_percent',
        'profit_percentage',
      ]),
      status: statusText,
      result: readText(
        ['result', 'exit_reason', 'reason'],
        fallback: statusText == 'OPEN' ? 'OPEN' : 'CLOSED',
      ),
      entryTime: readText(
        ['entry_time', 'entryTime', 'created_at', 'createdAt'],
        fallback: '-',
      ),
      exitTime: exitTimeValue.isEmpty ? null : exitTimeValue,
      target: readNumber([
        'target',
        'target_price',
        'targetPrice',
      ]),
      stopLoss: readNumber([
        'stop_loss',
        'stopLoss',
        'stop_loss_price',
        'stopLossPrice',
      ]),
      quantity: readNumber(['quantity', 'qty']) ?? 1,
    );
  }
}

