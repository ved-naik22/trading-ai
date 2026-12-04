import 'package:flutter/material.dart';

import '../models/trading_models.dart';
import '../services/trading_service.dart';

class PaperTradesPage extends StatefulWidget {
  const PaperTradesPage({super.key});

  @override
  State<PaperTradesPage> createState() => _PaperTradesPageState();
}

class _PaperTradesPageState extends State<PaperTradesPage> {
  final TradingService _service = TradingService();

  late Future<List<PaperTrade>> _tradesFuture;

  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _loadTrades();
  }

  void _loadTrades() {
    _tradesFuture = _service.getPaperTrades();
  }

  Future<void> _refresh() async {
    setState(_loadTrades);

    try {
      await _tradesFuture;
    } catch (_) {
      // The FutureBuilder displays the error.
    }
  }

  double _realizedPnl(List<PaperTrade> trades) {
    double total = 0;

    for (final trade in trades) {
      if (!trade.isClosed || trade.exit == null) continue;

      final direction =
          trade.side == TradeSignal.sell ? -1.0 : 1.0;

      total +=
          (trade.exit! - trade.entry) *
          direction *
          trade.quantity;
    }

    return total;
  }

  double _winRate(List<PaperTrade> trades) {
    final closed = trades.where(
      (trade) => trade.isClosed && trade.exit != null,
    ).toList();

    if (closed.isEmpty) return 0;

    final winners = closed.where((trade) {
      final direction =
          trade.side == TradeSignal.sell ? -1.0 : 1.0;

      final pnl =
          (trade.exit! - trade.entry) *
          direction *
          trade.quantity;

      return pnl > 0;
    }).length;

    return winners * 100 / closed.length;
  }

  Future<void> _createTrade() async {
    final symbolController =
        TextEditingController(text: 'HDFCBANK');

    final entryController = TextEditingController();
    final quantityController = TextEditingController(text: '1');
    final targetController = TextEditingController();
    final stopController = TextEditingController();

    TradeSignal selectedSide = TradeSignal.buy;
    String? validationError;

    final formResult = await showDialog<Map<String, dynamic>>(
      context: context,
      builder: (dialogContext) {
        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              title: const Text('New Paper Trade'),
              content: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextField(
                      controller: symbolController,
                      textCapitalization:
                          TextCapitalization.characters,
                      decoration: const InputDecoration(
                        labelText: 'Stock symbol',
                        hintText: 'HDFCBANK or HDFCBANK.NS',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 12),
                    DropdownButtonFormField<TradeSignal>(
                      initialValue: selectedSide,
                      decoration: const InputDecoration(
                        labelText: 'Direction',
                        border: OutlineInputBorder(),
                      ),
                      items: const [
                        DropdownMenuItem(
                          value: TradeSignal.buy,
                          child: Text('BUY'),
                        ),
                        DropdownMenuItem(
                          value: TradeSignal.sell,
                          child: Text('SELL'),
                        ),
                      ],
                      onChanged: (value) {
                        if (value != null) {
                          setDialogState(() {
                            selectedSide = value;
                          });
                        }
                      },
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: entryController,
                      keyboardType:
                          const TextInputType.numberWithOptions(
                        decimal: true,
                      ),
                      decoration: const InputDecoration(
                        labelText: 'Entry price',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: quantityController,
                      keyboardType:
                          const TextInputType.numberWithOptions(
                        decimal: true,
                      ),
                      decoration: const InputDecoration(
                        labelText: 'Quantity',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: targetController,
                      keyboardType:
                          const TextInputType.numberWithOptions(
                        decimal: true,
                      ),
                      decoration: const InputDecoration(
                        labelText: 'Target price (optional)',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    const SizedBox(height: 12),
                    TextField(
                      controller: stopController,
                      keyboardType:
                          const TextInputType.numberWithOptions(
                        decimal: true,
                      ),
                      decoration: const InputDecoration(
                        labelText: 'Stop-loss price (optional)',
                        border: OutlineInputBorder(),
                      ),
                    ),
                    if (validationError != null) ...[
                      const SizedBox(height: 12),
                      Text(
                        validationError!,
                        style: const TextStyle(
                          color: Colors.red,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () =>
                      Navigator.pop(dialogContext),
                  child: const Text('Cancel'),
                ),
                FilledButton(
                  onPressed: () {
                    final symbol = symbolController.text
                        .trim()
                        .toUpperCase();

                    final entry = double.tryParse(
                      entryController.text.trim(),
                    );

                    final quantity = double.tryParse(
                      quantityController.text.trim(),
                    );

                    final targetText =
                        targetController.text.trim();

                    final stopText =
                        stopController.text.trim();

                    final target = targetText.isEmpty
                        ? null
                        : double.tryParse(targetText);

                    final stop = stopText.isEmpty
                        ? null
                        : double.tryParse(stopText);

                    if (symbol.isEmpty) {
                      setDialogState(() {
                        validationError =
                            'Enter a stock symbol.';
                      });
                      return;
                    }

                    if (entry == null ||
                        !entry.isFinite ||
                        entry <= 0) {
                      setDialogState(() {
                        validationError =
                            'Enter a valid positive entry price.';
                      });
                      return;
                    }

                    if (quantity == null ||
                        !quantity.isFinite ||
                        quantity <= 0) {
                      setDialogState(() {
                        validationError =
                            'Enter a valid positive quantity.';
                      });
                      return;
                    }

                    if (targetText.isNotEmpty &&
                        (target == null ||
                            !target.isFinite ||
                            target <= 0)) {
                      setDialogState(() {
                        validationError =
                            'Enter a valid target price.';
                      });
                      return;
                    }

                    if (stopText.isNotEmpty &&
                        (stop == null ||
                            !stop.isFinite ||
                            stop <= 0)) {
                      setDialogState(() {
                        validationError =
                            'Enter a valid stop-loss price.';
                      });
                      return;
                    }

                    if (target != null &&
                        stop != null &&
                        target == stop) {
                      setDialogState(() {
                        validationError =
                            'Target and stop-loss must differ.';
                      });
                      return;
                    }

                    Navigator.pop(
                      dialogContext,
                      <String, dynamic>{
                        'symbol': symbol,
                        'side': selectedSide,
                        'entry': entry,
                        'quantity': quantity,
                        'target': target,
                        'stop': stop,
                      },
                    );
                  },
                  child: const Text('Create'),
                ),
              ],
            );
          },
        );
      },
    );

    symbolController.dispose();
    entryController.dispose();
    quantityController.dispose();
    targetController.dispose();
    stopController.dispose();

    if (formResult == null || !mounted) return;

    setState(() {
      _busy = true;
    });

    try {
      await _service.createPaperTrade(
        symbol: formResult['symbol'] as String,
        side: formResult['side'] as TradeSignal,
        entryPrice: formResult['entry'] as double,
        quantity: formResult['quantity'] as double,
        target: formResult['target'] as double?,
        stopLoss: formResult['stop'] as double?,
      );

      if (!mounted) return;

      setState(_loadTrades);

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Paper trade created successfully.'),
        ),
      );
    } catch (error) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Could not create trade: $error'),
          duration: const Duration(seconds: 6),
        ),
      );
    } finally {
      if (mounted) {
        setState(() {
          _busy = false;
        });
      }
    }
  }

  Future<void> _closeTrade(PaperTrade trade) async {
    final controller = TextEditingController();

    final exitPrice = await showDialog<double>(
      context: context,
      builder: (dialogContext) {
        String? errorText;

        return StatefulBuilder(
          builder: (context, setDialogState) {
            return AlertDialog(
              title: Text('Close ${trade.symbol}'),
              content: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Text(
                    'Entry price: ${trade.entry.toStringAsFixed(2)}',
                  ),
                  const SizedBox(height: 12),
                  TextField(
                    controller: controller,
                    autofocus: true,
                    keyboardType:
                        const TextInputType.numberWithOptions(
                      decimal: true,
                    ),
                    decoration: InputDecoration(
                      labelText: 'Exit price',
                      border: const OutlineInputBorder(),
                      errorText: errorText,
                    ),
                  ),
                  const SizedBox(height: 8),
                  const Text(
                    'Enter the exit price you want to record. '
                    'This does not fetch a live quote.',
                    style: TextStyle(fontSize: 12),
                  ),
                ],
              ),
              actions: [
                TextButton(
                  onPressed: () =>
                      Navigator.pop(dialogContext),
                  child: const Text('Cancel'),
                ),
                FilledButton(
                  onPressed: () {
                    final value = double.tryParse(
                      controller.text.trim(),
                    );

                    if (value == null ||
                        !value.isFinite ||
                        value <= 0) {
                      setDialogState(() {
                        errorText =
                            'Enter a valid positive exit price.';
                      });
                      return;
                    }

                    Navigator.pop(dialogContext, value);
                  },
                  child: const Text('Close Trade'),
                ),
              ],
            );
          },
        );
      },
    );

    controller.dispose();

    if (exitPrice == null || !mounted) return;

    if (trade.id.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text(
            'This trade has no ID. Check the backend trade response.',
          ),
        ),
      );
      return;
    }

    setState(() {
      _busy = true;
    });

    try {
      await _service.closePaperTrade(
        tradeId: trade.id,
        exitPrice: exitPrice,
      );

      if (!mounted) return;

      setState(_loadTrades);

      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Paper trade closed successfully.'),
        ),
      );
    } catch (error) {
      if (!mounted) return;

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Could not close trade: $error'),
          duration: const Duration(seconds: 6),
        ),
      );
    } finally {
      if (mounted) {
        setState(() {
          _busy = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Paper Trading'),
        actions: [
          IconButton(
            tooltip: 'Refresh trades',
            onPressed: _busy
                ? null
                : () {
                    setState(_loadTrades);
                  },
            icon: const Icon(Icons.refresh),
          ),
        ],
      ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _busy ? null : _createTrade,
        icon: const Icon(Icons.add),
        label: const Text('New Trade'),
      ),
      body: Column(
        children: [
          Container(
            width: double.infinity,
            margin: const EdgeInsets.fromLTRB(16, 12, 16, 4),
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: Theme.of(context)
                  .colorScheme
                  .secondaryContainer,
              borderRadius: BorderRadius.circular(12),
            ),
            child: const Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(Icons.info_outline),
                SizedBox(width: 10),
                Expanded(
                  child: Text(
                    'Simulation only. No broker orders are placed. '
                    'Trades are stored by your local backend. '
                    'Closing a trade records the exit price you enter.',
                  ),
                ),
              ],
            ),
          ),
          if (_busy) const LinearProgressIndicator(),
          Expanded(
            child: FutureBuilder<List<PaperTrade>>(
              future: _tradesFuture,
              builder: (context, snapshot) {
                if (snapshot.connectionState ==
                        ConnectionState.waiting &&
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
                          const Icon(
                            Icons.cloud_off,
                            size: 48,
                          ),
                          const SizedBox(height: 12),
                          const Text(
                            'Could not load paper trades.',
                            style: TextStyle(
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
                              setState(_loadTrades);
                            },
                            icon: const Icon(Icons.refresh),
                            label: const Text('Retry'),
                          ),
                        ],
                      ),
                    ),
                  );
                }

                final trades =
                    snapshot.data ?? <PaperTrade>[];

                final openTrades = trades
                    .where((trade) => trade.isOpen)
                    .toList();

                final closedTrades = trades
                    .where((trade) => trade.isClosed)
                    .toList();

                final pnl = _realizedPnl(trades);
                final winRate = _winRate(trades);

                return RefreshIndicator(
                  onRefresh: _refresh,
                  child: ListView(
                    physics:
                        const AlwaysScrollableScrollPhysics(),
                    padding: const EdgeInsets.fromLTRB(
                      16,
                      12,
                      16,
                      100,
                    ),
                    children: [
                      _buildSummary(
                        trades.length,
                        openTrades.length,
                        closedTrades.length,
                        pnl,
                        winRate,
                      ),
                      const SizedBox(height: 24),
                      _sectionTitle(
                        'Open Trades',
                        openTrades.length,
                      ),
                      const SizedBox(height: 8),
                      if (openTrades.isEmpty)
                        _emptySection(
                          'No open trades. Create a paper trade to begin.',
                        )
                      else
                        ...openTrades.map(
                          (trade) => _tradeCard(trade),
                        ),
                      const SizedBox(height: 24),
                      _sectionTitle(
                        'Closed Trades',
                        closedTrades.length,
                      ),
                      const SizedBox(height: 8),
                      if (closedTrades.isEmpty)
                        _emptySection(
                          'Closed trades will appear here.',
                        )
                      else
                        ...closedTrades.reversed.map(
                          (trade) => _tradeCard(trade),
                        ),
                    ],
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSummary(
    int total,
    int open,
    int closed,
    double pnl,
    double winRate,
  ) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Paper Trading Summary',
              style: TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: _stat(
                    'Total',
                    '$total',
                    Icons.receipt_long,
                  ),
                ),
                Expanded(
                  child: _stat(
                    'Open',
                    '$open',
                    Icons.pending_actions,
                  ),
                ),
                Expanded(
                  child: _stat(
                    'Closed',
                    '$closed',
                    Icons.check_circle_outline,
                  ),
                ),
              ],
            ),
            const Divider(height: 28),
            Row(
              children: [
                Expanded(
                  child: _stat(
                    'Realized P&L',
                    pnl.toStringAsFixed(2),
                    Icons.account_balance_wallet_outlined,
                    valueColor: pnl >= 0
                        ? Colors.green
                        : Colors.red,
                  ),
                ),
                Expanded(
                  child: _stat(
                    'Win Rate',
                    '${winRate.toStringAsFixed(1)}%',
                    Icons.trending_up,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            const Text(
              'P&L is calculated from recorded entry and exit prices, '
              'multiplied by quantity. Fees and taxes are excluded.',
              style: TextStyle(fontSize: 11),
            ),
          ],
        ),
      ),
    );
  }

  Widget _stat(
    String label,
    String value,
    IconData icon, {
    Color? valueColor,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 4),
      child: Column(
        children: [
          Icon(icon, size: 21),
          const SizedBox(height: 6),
          Text(
            value,
            style: TextStyle(
              fontSize: 17,
              fontWeight: FontWeight.bold,
              color: valueColor,
            ),
            textAlign: TextAlign.center,
          ),
          const SizedBox(height: 4),
          Text(
            label,
            style: const TextStyle(fontSize: 12),
            textAlign: TextAlign.center,
          ),
        ],
      ),
    );
  }

  Widget _sectionTitle(String title, int count) {
    return Row(
      children: [
        Expanded(
          child: Text(
            title,
            style: const TextStyle(
              fontSize: 18,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        Chip(label: Text('$count')),
      ],
    );
  }

  Widget _emptySection(String message) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(20),
        child: Center(
          child: Text(
            message,
            textAlign: TextAlign.center,
          ),
        ),
      ),
    );
  }

  Widget _tradeCard(PaperTrade trade) {
    final isOpen = trade.isOpen;

    double? tradePnl;

    if (!isOpen && trade.exit != null) {
      final direction =
          trade.side == TradeSignal.sell ? -1.0 : 1.0;

      tradePnl =
          (trade.exit! - trade.entry) *
          direction *
          trade.quantity;
    }

    final pnlPercent = trade.pnlPercent;

    final isProfit = tradePnl != null
        ? tradePnl >= 0
        : pnlPercent != null && pnlPercent >= 0;

    final sideColor = trade.side == TradeSignal.buy
        ? Colors.green
        : Colors.red;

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
                    trade.symbol.replaceAll('.NS', ''),
                    style: const TextStyle(
                      fontSize: 17,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
                _statusChip(
                  isOpen ? 'OPEN' : 'CLOSED',
                  isOpen ? Colors.orange : Colors.blueGrey,
                ),
              ],
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                _statusChip(
                  trade.side == TradeSignal.buy
                      ? 'BUY'
                      : trade.side == TradeSignal.sell
                          ? 'SELL'
                          : 'NO TRADE',
                  sideColor,
                ),
                const SizedBox(width: 8),
                Text(
                  'Qty: ${trade.quantity}',
                  style: const TextStyle(fontSize: 12),
                ),
                const Spacer(),
                if (!isOpen && tradePnl != null)
                  Text(
                    '${tradePnl >= 0 ? '+' : ''}'
                    '${tradePnl.toStringAsFixed(2)}',
                    style: TextStyle(
                      fontWeight: FontWeight.bold,
                      color: tradePnl >= 0
                          ? Colors.green
                          : Colors.red,
                    ),
                  )
                else if (!isOpen && pnlPercent != null)
                  Text(
                    '${pnlPercent >= 0 ? '+' : ''}'
                    '${pnlPercent.toStringAsFixed(2)}%',
                    style: TextStyle(
                      fontWeight: FontWeight.bold,
                      color: isProfit
                          ? Colors.green
                          : Colors.red,
                    ),
                  ),
              ],
            ),
            const Divider(height: 24),
            _priceRow(
              'Entry',
              trade.entry.toStringAsFixed(2),
            ),
            if (trade.exit != null)
              _priceRow(
                'Exit',
                trade.exit!.toStringAsFixed(2),
              ),
            if (trade.target != null)
              _priceRow(
                'Target',
                trade.target!.toStringAsFixed(2),
              ),
            if (trade.stopLoss != null)
              _priceRow(
                'Stop-loss',
                trade.stopLoss!.toStringAsFixed(2),
              ),
            _priceRow('Opened', trade.entryTime),
            if (trade.exitTime != null)
              _priceRow('Closed', trade.exitTime!),
            if (isOpen) ...[
              const SizedBox(height: 12),
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed:
                      _busy ? null : () => _closeTrade(trade),
                  icon: const Icon(Icons.stop_circle_outlined),
                  label: const Text('Close Paper Trade'),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _priceRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 3),
      child: Row(
        children: [
          Expanded(
            child: Text(
              label,
              style: const TextStyle(fontSize: 13),
            ),
          ),
          Text(
            value,
            style: const TextStyle(
              fontWeight: FontWeight.w600,
              fontSize: 13,
            ),
          ),
        ],
      ),
    );
  }

  Widget _statusChip(String text, Color color) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 9,
        vertical: 5,
      ),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(8),
      ),
      child: Text(
        text,
        style: TextStyle(
          color: color,
          fontSize: 11,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
  }
}

