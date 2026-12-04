
import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import '../models/trading_models.dart';

class TradingService {
  // Address for the Flutter Windows desktop application.
  static const String baseUrl = 'http://127.0.0.1:8000';

  static const Duration requestTimeout = Duration(seconds: 180);

  static const String defaultSymbol = 'HDFCBANK';

  // ============================================================
  // SIGNAL API
  // ============================================================

  Future<List<Signal>> getSignals({
    String symbol = defaultSymbol,
  }) async {
    final signal = await getSignal(symbol);
    return [signal];
  }

  Future<Signal> getSignal(String symbol) async {
    final normalizedSymbol = symbol.trim().toUpperCase();

    if (normalizedSymbol.isEmpty) {
      throw Exception('Please select a valid stock symbol.');
    }

    final uri = Uri.parse(
      '$baseUrl/api/signals/$normalizedSymbol',
    );

    try {
      final response = await http
          .get(
            uri,
            headers: const {
              'Accept': 'application/json',
            },
          )
          .timeout(requestTimeout);

      dynamic decoded;

      try {
        decoded = jsonDecode(response.body);
      } on FormatException {
        throw Exception(
          'The API returned invalid JSON. '
          'Check the Python backend.',
        );
      }

      // Handle unsuccessful HTTP responses.
      if (response.statusCode != 200) {
        String message = 'Unable to generate prediction.';

        if (decoded is Map) {
          final detail = decoded['detail'];

          if (detail is String) {
            message = detail;
          } else if (detail is Map) {
            message = detail['error']?.toString() ??
                detail['reason']?.toString() ??
                detail['message']?.toString() ??
                message;
          }

          message = decoded['message']?.toString() ?? message;
        }

        throw Exception(message);
      }

      if (decoded is! Map<String, dynamic>) {
        throw Exception(
          'The API returned an unexpected response format.',
        );
      }

      // Support both backend response formats:
      //
      // Format A:
      // {
      //   "symbol": "HDFCBANK",
      //   "ticker": "HDFCBANK.NS",
      //   "signal": "NO TRADE",
      //   "confidence": 0.529,
      //   "threshold": 0.55
      // }
      //
      // Format B:
      // {
      //   "success": true,
      //   "signal": {
      //     "symbol": "HDFCBANK",
      //     "signal": "NO TRADE"
      //   }
      // }

      final Map<String, dynamic> signalData;

      if (decoded['success'] == true && decoded['signal'] is Map) {
        signalData = Map<String, dynamic>.from(
          decoded['signal'] as Map,
        );
      } else if (decoded['signal'] is String) {
        // The current FastAPI signal endpoint returns the signal
        // directly, rather than wrapping it inside a "success" key.
        signalData = decoded;
      } else {
        throw Exception(
          decoded['message']?.toString() ??
              'The API response does not contain valid signal data.',
        );
      }

      return _parseSignal(signalData);
    } on TimeoutException {
      throw Exception(
        'The prediction request timed out. '
        'The model may still be downloading data or training.',
      );
    } on http.ClientException {
      throw Exception(
        'Cannot connect to the Python API at $baseUrl. '
        'Check that the FastAPI server is running.',
      );
    }
  }

  // ============================================================
  // SIGNAL RESPONSE PARSER
  // ============================================================

  Signal _parseSignal(Map<String, dynamic> data) {
    double numberValue(
      String key, {
      double fallback = 0,
    }) {
      final value = data[key];

      if (value is num) {
        return value.toDouble();
      }

      return double.tryParse(value?.toString() ?? '') ?? fallback;
    }

    final rawSignal = data['signal']?.toString().trim().toUpperCase();

    final TradeSignal tradeSignal;

    switch (rawSignal) {
      case 'BUY':
        tradeSignal = TradeSignal.buy;
        break;

      case 'SELL':
        tradeSignal = TradeSignal.sell;
        break;

      case 'NO TRADE':
      case 'NOTRADE':
        tradeSignal = TradeSignal.noTrade;
        break;

      default:
        throw Exception(
          'The API returned an unsupported signal: $rawSignal',
        );
    }

    // Format the timestamp for display.
    final rawTime = data['signal_time']?.toString() ?? '';

    String displayTime = rawTime;

    if (rawTime.isNotEmpty) {
      final parsedTime = DateTime.tryParse(rawTime);

      if (parsedTime != null) {
        displayTime = parsedTime.toLocal().toString();
      }
    }

    // The current backend returns "confidence" as the reported
    // probability associated with its predicted BUY or SELL side.
    // The current response does not provide buy_probability.
    final double? buyProbability;

    final rawBuyProbability = data['buy_probability'];

    if (rawBuyProbability is num) {
      buyProbability = rawBuyProbability.toDouble() * 100;
    } else {
      buyProbability = null;
    }

    final rawConfidence = numberValue('confidence');

    final double sellProbability;

    final rawSellProbability = data['sell_probability'];

    if (rawSellProbability is num) {
      sellProbability = rawSellProbability.toDouble() * 100;
    } else {
      sellProbability = rawConfidence * 100;
    }

    final ticker = data['ticker']?.toString();

    final symbolValue = data['symbol']?.toString() ?? 'UNKNOWN';

    final displaySymbol = ticker != null && ticker.isNotEmpty
        ? ticker
        : (symbolValue.endsWith('.NS')
            ? symbolValue
            : '$symbolValue.NS');

    final entryPrice = numberValue(
      'entry_price',
      fallback: numberValue('latest_close'),
    );

    return Signal(
      symbol: displaySymbol,
      time: displayTime.isEmpty ? 'Time unavailable' : displayTime,
      price: entryPrice,
      buyProbability: buyProbability,
      sellProbability: sellProbability,
      threshold: numberValue('threshold') * 100,
      signal: tradeSignal,
      target: data['target'] == null ? null : numberValue('target'),
      stopLoss:
          data['stop_loss'] == null ? null : numberValue('stop_loss'),
      maxHoldingMinutes: 180,
      reason: data['reason']?.toString() ?? '',
    );
  }

  // ============================================================
  // F&O OPTION-CHAIN API
  // ============================================================

  Future<OptionChainResponse> getOptionChain({
    String symbol = defaultSymbol,
  }) async {
    final normalizedSymbol = symbol.trim().toUpperCase();

    if (normalizedSymbol.isEmpty) {
      throw Exception('Please select a valid stock symbol.');
    }

    final uri = Uri.parse(
      '$baseUrl/api/fno/option-chain',
    ).replace(
      queryParameters: {
        'symbol': normalizedSymbol,
      },
    );

    try {
      final response = await http
          .get(
            uri,
            headers: const {
              'Accept': 'application/json',
            },
          )
          .timeout(const Duration(seconds: 30));

      dynamic decoded;

      try {
        decoded = jsonDecode(response.body);
      } on FormatException {
        throw Exception(
          'The option-chain API returned invalid JSON.',
        );
      }

      if (response.statusCode != 200) {
        String message = 'Unable to load the option chain.';

        if (decoded is Map) {
          final detail = decoded['detail'];

          if (detail is String) {
            message = detail;
          } else if (detail is Map) {
            message = detail['error']?.toString() ??
                detail['reason']?.toString() ??
                message;
          }

          message = decoded['message']?.toString() ?? message;
        }

        throw Exception(message);
      }

      if (decoded is! Map<String, dynamic>) {
        throw Exception(
          'The option-chain API returned an unexpected response.',
        );
      }

      if (decoded['success'] != true) {
        throw Exception(
          decoded['message']?.toString() ??
              'The option-chain request was unsuccessful.',
        );
      }

      final rawStrikes = decoded['strikes'];

      if (rawStrikes is! List) {
        throw Exception(
          'The API response does not contain a valid strikes list.',
        );
      }

      final strikes = <OptionStrike>[];

      for (final item in rawStrikes) {
        if (item is Map) {
          strikes.add(
            OptionStrike.fromJson(
              Map<String, dynamic>.from(item),
            ),
          );
        }
      }

      return OptionChainResponse(
        success: decoded['success'] == true,
        symbol: decoded['symbol']?.toString() ?? normalizedSymbol,
        dataStatus: decoded['data_status']?.toString() ?? 'unknown',
        dataSource: decoded['data_source']?.toString() ?? 'Unknown',
        marketTimestamp: decoded['market_timestamp']?.toString(),
        liveDataConfirmed: decoded['live_data_confirmed'] == true,
        sourceFile: decoded['source_file']?.toString() ?? '',
        strikeCount: _readInt(decoded['strike_count']) ?? strikes.length,
        message: decoded['message']?.toString() ?? '',
        strikes: strikes,
      );
    } on TimeoutException {
      throw Exception(
        'The option-chain request timed out. '
        'Check that the backend is running.',
      );
    } on http.ClientException {
      throw Exception(
        'Cannot connect to the Python API at $baseUrl. '
        'Check that the backend is running.',
      );
    }
  }

  // ============================================================
  // ============================================================
// PAPER TRADES
// ============================================================

Future<List<PaperTrade>> getPaperTrades() async {
  final uri = Uri.parse('$baseUrl/api/paper-trades');

  final response = await http
      .get(uri)
      .timeout(requestTimeout);

  if (response.statusCode < 200 || response.statusCode >= 300) {
    throw Exception(
      'Could not load paper trades (${response.statusCode}): '
      '${response.body}',
    );
  }

  final decoded = jsonDecode(response.body);

  if (decoded is! Map<String, dynamic>) {
    throw Exception('Invalid paper-trades API response.');
  }

  if (decoded['success'] == false) {
    throw Exception(
      decoded['message']?.toString() ??
          'The paper-trades API returned an error.',
    );
  }

  final rawTrades = decoded['trades'];

  if (rawTrades is! List) {
    throw Exception(
      'The paper-trades response does not contain a trades list.',
    );
  }

  return rawTrades
      .whereType<Map<String, dynamic>>()
      .map((json) => PaperTrade.fromJson(json))
      .toList();
}

Future<PaperTrade> createPaperTrade({
  required String symbol,
  required TradeSignal side,
  required double entryPrice,
  double? target,
  double? stopLoss,
  double quantity = 1,
}) async {
  final uri = Uri.parse('$baseUrl/api/paper-trades');

  final response = await http
      .post(
        uri,
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({
          'symbol': symbol.trim().toUpperCase(),
          'side': side == TradeSignal.buy ? 'BUY' : 'SELL',
          'entry_price': entryPrice,
          'target': target,
          'stop_loss': stopLoss,
          'quantity': quantity,
        }),
      )
      .timeout(requestTimeout);

  final decoded = jsonDecode(response.body);

  if (response.statusCode < 200 ||
      response.statusCode >= 300) {
    throw Exception(
      'Could not create paper trade (${response.statusCode}): '
      '${response.body}',
    );
  }

  if (decoded is! Map<String, dynamic> ||
      decoded['success'] == false) {
    throw Exception(
      decoded is Map
          ? decoded['message']?.toString() ??
              'Could not create paper trade.'
          : 'Invalid create-trade API response.',
    );
  }

  final rawTrade = decoded['trade'];

  if (rawTrade is Map<String, dynamic>) {
    return PaperTrade.fromJson(rawTrade);
  }

  // Some APIs return the created trade directly.
  if (decoded.containsKey('id') ||
      decoded.containsKey('entry_price') ||
      decoded.containsKey('entry')) {
    return PaperTrade.fromJson(decoded);
  }

  throw Exception(
    'The API did not return the created trade. '
    'Response: ${response.body}',
  );
}

Future<PaperTrade> closePaperTrade({
  required String tradeId,
  required double exitPrice,
}) async {
  final uri = Uri.parse(
    '$baseUrl/api/paper-trades/'
    '${Uri.encodeComponent(tradeId)}/close',
  );

  final response = await http
      .post(
        uri,
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'exit_price': exitPrice}),
      )
      .timeout(requestTimeout);

  final decoded = jsonDecode(response.body);

  if (response.statusCode < 200 ||
      response.statusCode >= 300) {
    throw Exception(
      'Could not close paper trade (${response.statusCode}): '
      '${response.body}',
    );
  }

  if (decoded is! Map<String, dynamic> ||
      decoded['success'] == false) {
    throw Exception(
      decoded is Map
          ? decoded['message']?.toString() ??
              'Could not close paper trade.'
          : 'Invalid close-trade API response.',
    );
  }

  final rawTrade = decoded['trade'];

  if (rawTrade is Map<String, dynamic>) {
    return PaperTrade.fromJson(rawTrade);
  }

  if (decoded.containsKey('id') ||
      decoded.containsKey('entry_price') ||
      decoded.containsKey('entry')) {
    return PaperTrade.fromJson(decoded);
  }

  throw Exception(
    'The API did not return the closed trade. '
    'Response: ${response.body}',
  );
}

Future<Map<String, dynamic>> getBacktestSummary() async {
  final uri = Uri.parse('$baseUrl/api/backtest/summary');

  final response = await http
      .get(uri)
      .timeout(requestTimeout);

  if (response.statusCode < 200 ||
      response.statusCode >= 300) {
    throw Exception(
      'Could not load backtest summary '
      '(${response.statusCode}): ${response.body}',
    );
  }

  final decoded = jsonDecode(response.body);

  if (decoded is! Map<String, dynamic>) {
    throw Exception('Invalid backtest API response.');
  }

  if (decoded['success'] == false) {
    throw Exception(
      decoded['message']?.toString() ??
          'The backtest API returned an error.',
    );
  }

  return decoded;
}

}
// OPTION-CHAIN RESPONSE MODEL
// ============================================================

class OptionChainResponse {
  final bool success;
  final String symbol;
  final String dataStatus;
  final String dataSource;
  final String? marketTimestamp;
  final bool liveDataConfirmed;
  final String sourceFile;
  final int strikeCount;
  final String message;
  final List<OptionStrike> strikes;

  const OptionChainResponse({
    required this.success,
    required this.symbol,
    required this.dataStatus,
    required this.dataSource,
    required this.marketTimestamp,
    required this.liveDataConfirmed,
    required this.sourceFile,
    required this.strikeCount,
    required this.message,
    required this.strikes,
  });
}

// ============================================================
// OPTION STRIKE MODEL
// ============================================================

class OptionStrike {
  final double strike;

  final double? callsLtp;
  final double? callsIv;
  final double? callsVolume;
  final double? callsOi;
  final double? callsChangeOi;
  final double? callsBid;
  final double? callsAsk;

  final double? putsLtp;
  final double? putsIv;
  final double? putsVolume;
  final double? putsOi;
  final double? putsChangeOi;
  final double? putsBid;
  final double? putsAsk;

  final double? totalOi;
  final double? pcrOi;

  const OptionStrike({
    required this.strike,
    this.callsLtp,
    this.callsIv,
    this.callsVolume,
    this.callsOi,
    this.callsChangeOi,
    this.callsBid,
    this.callsAsk,
    this.putsLtp,
    this.putsIv,
    this.putsVolume,
    this.putsOi,
    this.putsChangeOi,
    this.putsBid,
    this.putsAsk,
    this.totalOi,
    this.pcrOi,
  });

  factory OptionStrike.fromJson(Map<String, dynamic> json) {
    return OptionStrike(
      strike: _readDouble(json['strike']) ?? 0,
      callsLtp: _readDouble(json['calls_ltp']),
      callsIv: _readDouble(json['calls_iv']),
      callsVolume: _readDouble(json['calls_volume']),
      callsOi: _readDouble(json['calls_oi']),
      callsChangeOi: _readDouble(json['calls_chng_oi']),
      callsBid: _readDouble(json['calls_bid']),
      callsAsk: _readDouble(json['calls_ask']),
      putsLtp: _readDouble(json['puts_ltp']),
      putsIv: _readDouble(json['puts_iv']),
      putsVolume: _readDouble(json['puts_volume']),
      putsOi: _readDouble(json['puts_oi']),
      putsChangeOi: _readDouble(json['puts_chng_oi']),
      putsBid: _readDouble(json['puts_bid']),
      putsAsk: _readDouble(json['puts_ask']),
      totalOi: _readDouble(json['total_oi']),
      pcrOi: _readDouble(json['pcr_oi']),
    );
  }
}

// ============================================================
// JSON NUMBER HELPERS
// ============================================================

double? _readDouble(dynamic value) {
  if (value == null) return null;

  if (value is num) {
    final result = value.toDouble();
    return result.isFinite ? result : null;
  }

  final result = double.tryParse(value.toString());

  if (result == null || !result.isFinite) {
    return null;
  }

  return result;
}

int? _readInt(dynamic value) {
  if (value is int) return value;

  if (value is num && value.isFinite) {
    return value.toInt();
  }

  return int.tryParse(value?.toString() ?? '');
}

