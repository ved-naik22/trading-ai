from pathlib import Path

import pandas as pd


TRADE_FILE = Path(
    "data/intraday/"
    "hdfcbank_intraday_backtest_results.csv"
)


COSTS = [
    0.000,
    0.010,
    0.015,
    0.025,
    0.050,
    0.075,
    0.100,
]


def profit_factor(returns):

    gross_profit = returns[
        returns > 0
    ].sum()

    gross_loss = abs(
        returns[
            returns < 0
        ].sum()
    )

    if gross_loss == 0:
        return float("inf")

    return gross_profit / gross_loss


def main():

    if not TRADE_FILE.exists():

        raise FileNotFoundError(
            f"Trade file not found:\n"
            f"{TRADE_FILE}\n\n"
            "Run the backtest first."
        )

    data = pd.read_csv(
        TRADE_FILE
    )

    if data.empty:

        print("No trades.")
        return

    print()
    print("=" * 70)
    print("INTRADAY TRANSACTION COST TEST")
    print("=" * 70)

    print(
        f"Trades: {len(data)}"
    )

    print()

    print(
        f"{'Cost %':>10} "
        f"{'P&L %':>12} "
        f"{'PF':>10} "
        f"{'Win %':>10}"
    )

    print("-" * 48)

    for cost in COSTS:

        returns = (
            data["Return"] - cost
        )

        pnl = returns.sum()

        pf = profit_factor(
            returns
        )

        win_rate = (
            returns > 0
        ).mean() * 100

        print(
            f"{cost:10.3f} "
            f"{pnl:12.2f} "
            f"{pf:10.3f} "
            f"{win_rate:10.2f}"
        )

    print()

    print(
        "Interpretation:"
    )

    print(
        "The strategy should remain profitable "
        "after reasonable trading costs before "
        "we consider it suitable for further development."
    )


if __name__ == "__main__":
    main()