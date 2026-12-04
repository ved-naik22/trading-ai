from pathlib import Path

import pandas as pd


TEST_FILE = Path(
    "data/intraday/"
    "intraday_test_predictions.csv"
)

TARGET_PCT = 0.30
STOP_PCT = 0.20
HORIZON_BARS = 6

CONFIDENCE_THRESHOLD = 0.50


def profit_factor(returns):

    profits = returns[
        returns > 0
    ].sum()

    losses = abs(
        returns[
            returns < 0
        ].sum()
    )

    if losses == 0:

        return float("inf")

    return profits / losses


def max_drawdown(returns):

    equity = (
        1 + returns / 100
    ).cumprod()

    peak = equity.cummax()

    drawdown = (
        equity / peak - 1
    ) * 100

    return drawdown.min()


def simulate_trade(
    data,
    index_position,
    signal,
):

    future = data.iloc[
        index_position + 1:
        index_position + 1
        + HORIZON_BARS
    ]

    if future.empty:

        return None

    entry = float(
        data["Close"].iloc[
            index_position
        ]
    )

    if signal == "BUY":

        target = (
            entry
            * (1 + TARGET_PCT / 100)
        )

        stop = (
            entry
            * (1 - STOP_PCT / 100)
        )

    else:

        target = (
            entry
            * (1 - TARGET_PCT / 100)
        )

        stop = (
            entry
            * (1 + STOP_PCT / 100)
        )

    for _, candle in future.iterrows():

        high = float(
            candle["High"]
        )

        low = float(
            candle["Low"]
        )

        if signal == "BUY":

            target_hit = (
                high >= target
            )

            stop_hit = (
                low <= stop
            )

        else:

            target_hit = (
                low <= target
            )

            stop_hit = (
                high >= stop
            )

        # Conservative assumption
        if target_hit and stop_hit:

            return {
                "Return": -STOP_PCT,
                "Exit": "STOP",
            }

        if target_hit:

            return {
                "Return": TARGET_PCT,
                "Exit": "TARGET",
            }

        if stop_hit:

            return {
                "Return": -STOP_PCT,
                "Exit": "STOP",
            }

    return {
        "Return": 0.0,
        "Exit": "TIME",
    }


def main():

    print("=" * 70)
    print("INTRADAY BACKTEST")
    print("=" * 70)

    if not TEST_FILE.exists():

        raise FileNotFoundError(
            f"Missing file:\n{TEST_FILE}\n\n"
            "Run intraday_target_model first."
        )

    data = pd.read_csv(
        TEST_FILE,
        index_col=0,
        parse_dates=True,
    )

    trades = []

    occupied_until = -1

    for i, (_, row) in enumerate(
        data.iterrows()
    ):

        if i <= occupied_until:

            continue

        signal = row["Signal"]

        if signal not in [
            "BUY",
            "SELL",
        ]:

            continue

        confidence = float(
            row["Confidence"]
        )

        if confidence < CONFIDENCE_THRESHOLD:

            continue

        result = simulate_trade(
            data,
            i,
            signal,
        )

        if result is None:

            continue

        trades.append(
            {
                "Time":
                    data.index[i],

                "Signal":
                    signal,

                "Confidence":
                    confidence,

                "Entry":
                    float(
                        row["Close"]
                    ),

                "Return":
                    result["Return"],

                "Exit":
                    result["Exit"],
            }
        )

        occupied_until = (
            i + HORIZON_BARS
        )

    trades = pd.DataFrame(
        trades
    )

    if trades.empty:

        print("No trades generated.")

        return

    returns = trades[
        "Return"
    ]

    wins = (
        returns > 0
    ).sum()

    print()
    print(
        f"Trades       : "
        f"{len(trades)}"
    )

    print(
        f"Wins         : "
        f"{wins}"
    )

    print(
        f"Win rate     : "
        f"{wins / len(trades) * 100:.2f}%"
    )

    print(
        f"P&L          : "
        f"{returns.sum():.2f}%"
    )

    print(
        f"Profit factor: "
        f"{profit_factor(returns):.3f}"
    )

    print(
        f"Max drawdown : "
        f"{max_drawdown(returns):.2f}%"
    )

    print()
    print("SIGNAL BREAKDOWN")

    for signal in [
        "BUY",
        "SELL",
    ]:

        subset = trades[
            trades["Signal"]
            == signal
        ]

        if subset.empty:

            continue

        print(
            f"{signal:5s} | "
            f"{len(subset):4d} trades | "
            f"{(subset['Return'] > 0).mean() * 100:6.2f}% | "
            f"{subset['Return'].sum():7.2f}%"
        )

    print()
    print("EXIT BREAKDOWN")

    print(
        trades["Exit"]
        .value_counts()
        .to_string()
    )

    output = Path(
        "data/intraday/"
        "intraday_backtest_results.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    trades.to_csv(
        output,
        index=False
    )

    print()
    print(
        f"Trades saved: {output}"
    )


if __name__ == "__main__":
    main()