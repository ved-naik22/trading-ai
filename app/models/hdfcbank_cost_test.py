import numpy as np
import pandas as pd

# ------------------------------------------------------------
# INPUT FILE
# ------------------------------------------------------------

TRADE_FILE = "hdfcbank_indicator_only_test.csv"

# Round-trip trading cost assumptions
COSTS = [
    0.00,
    0.025,
    0.05,
    0.075,
    0.10,
]


def calculate_stats(returns):

    returns = np.array(returns, dtype=float)

    if len(returns) == 0:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "pf": 0.0,
            "max_dd": 0.0,
        }

    wins = returns[returns > 0]
    losses = returns[returns < 0]

    win_rate = (
        (returns > 0).mean() * 100
    )

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:
        profit_factor = (
            gross_profit / gross_loss
        )
    else:
        profit_factor = np.inf

    equity = np.cumsum(returns)

    peak = np.maximum.accumulate(
        equity
    )

    drawdown = equity - peak

    max_drawdown = drawdown.min()

    return {
        "trades": len(returns),
        "win_rate": win_rate,
        "pnl": returns.sum(),
        "pf": profit_factor,
        "max_dd": max_drawdown,
    }


def test_cost(trades, cost):

    net_returns = (
        trades["return"] - cost
    )

    return calculate_stats(
        net_returns
    )


def print_result(label, stats):

    print(
        f"{label:<12}"
        f"{stats['trades']:>8}"
        f"{stats['win_rate']:>12.2f}"
        f"{stats['pnl']:>12.2f}"
        f"{stats['pf']:>10.3f}"
        f"{stats['max_dd']:>12.2f}"
    )


def main():

    print("=" * 72)
    print("HDFCBANK INDICATOR-ONLY COST SENSITIVITY TEST")
    print("=" * 72)

    try:
        trades = pd.read_csv(
            TRADE_FILE
        )
    except FileNotFoundError:

        print(
            f"\nERROR: Could not find {TRADE_FILE}"
        )

        print(
            "\nRun this first:"
        )

        print(
            "python -m app.models.hdfcbank_pattern_comparison"
        )

        return

    if "return" not in trades.columns:
        raise RuntimeError(
            "Trade file does not contain 'return' column."
        )

    if "signal" not in trades.columns:
        raise RuntimeError(
            "Trade file does not contain 'signal' column."
        )

    print(
        f"\nLoaded trades: {len(trades)}"
    )

    print(
        "\nOriginal gross performance:"
    )

    gross = calculate_stats(
        trades["return"]
    )

    print(
        f"Trades       : {gross['trades']}"
    )

    print(
        f"Win rate     : {gross['win_rate']:.2f}%"
    )

    print(
        f"P&L          : {gross['pnl']:.2f}%"
    )

    print(
        f"Profit factor: {gross['pf']:.3f}"
    )

    print(
        f"Max drawdown : {gross['max_dd']:.2f}%"
    )

    # --------------------------------------------------------
    # ALL TRADES
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("ALL TRADES — COST SENSITIVITY")
    print("=" * 72)

    print(
        f"{'Cost %':<12}"
        f"{'Trades':>8}"
        f"{'Win %':>12}"
        f"{'P&L %':>12}"
        f"{'PF':>10}"
        f"{'Max DD %':>12}"
    )

    print("-" * 68)

    results = []

    for cost in COSTS:

        stats = test_cost(
            trades,
            cost
        )

        print_result(
            f"{cost:.3f}",
            stats
        )

        results.append({
            "cost": cost,
            **stats,
        })

    # --------------------------------------------------------
    # BUY / SELL
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("BUY / SELL COST ANALYSIS")
    print("=" * 72)

    for signal in [
        "BUY",
        "SELL",
    ]:

        subset = trades[
            trades["signal"] == signal
        ].copy()

        print(
            f"\n{signal}"
        )

        print(
            f"Trades: {len(subset)}"
        )

        print(
            f"{'Cost %':<12}"
            f"{'Win %':>12}"
            f"{'P&L %':>12}"
            f"{'PF':>10}"
            f"{'Max DD %':>12}"
        )

        print("-" * 60)

        for cost in COSTS:

            stats = test_cost(
                subset,
                cost
            )

            print(
                f"{cost:<12.3f}"
                f"{stats['win_rate']:>12.2f}"
                f"{stats['pnl']:>12.2f}"
                f"{stats['pf']:>10.3f}"
                f"{stats['max_dd']:>12.2f}"
            )

    # --------------------------------------------------------
    # EXIT ANALYSIS
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("EXIT TYPE")
    print("=" * 72)

    if "exit" in trades.columns:

        exit_counts = (
            trades["exit"]
            .value_counts()
        )

        for exit_type, count in exit_counts.items():

            subset = trades[
                trades["exit"] == exit_type
            ]

            print(
                f"{exit_type:<20}"
                f"{count:>6} trades | "
                f"{subset['return'].sum():>8.2f}% P&L"
            )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    output_file = (
        "hdfcbank_cost_sensitivity_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    print(
        f"\nSaved: {output_file}"
    )

    print("=" * 72)


if __name__ == "__main__":
    main()