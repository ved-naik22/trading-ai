from pathlib import Path

import numpy as np
import pandas as pd

from app.models.hdfcbank_intraday_target_model import (
    TARGET_PCT,
    STOP_PCT,
    HORIZON_BARS,
    TEST_FILE,
)


COSTS = [0.0, 0.025, 0.05]


def max_drawdown(returns):

    equity = (1 + returns / 100).cumprod()

    peak = equity.cummax()

    drawdown = (equity / peak - 1) * 100

    return float(drawdown.min())


def profit_factor(returns):

    profits = returns[returns > 0].sum()

    losses = abs(returns[returns < 0].sum())

    if losses == 0:
        return float("inf")

    return float(profits / losses)


def simulate_trade(row):

    signal = row["Signal"]

    if signal not in ["BUY", "SELL"]:
        return None

    entry = float(row["Open"])

    target = float(row["Target"])
    stop = float(row["Stop"])

    if signal == "BUY":

        if row["FutureHigh"] >= target:
            return TARGET_PCT

        if row["FutureLow"] <= stop:
            return -STOP_PCT

    else:

        if row["FutureLow"] <= target:
            return TARGET_PCT

        if row["FutureHigh"] >= stop:
            return -STOP_PCT

    return 0.0


def build_future_ranges(data):

    data = data.copy()

    highs = []
    lows = []

    for i in range(len(data)):

        future = data.iloc[
            i + 1:
            i + 1 + HORIZON_BARS
        ]

        if future.empty:
            highs.append(np.nan)
            lows.append(np.nan)

        else:
            highs.append(float(future["High"].max()))
            lows.append(float(future["Low"].min()))

    data["FutureHigh"] = highs
    data["FutureLow"] = lows

    return data


def run_backtest():

    print("=" * 70)
    print("HDFCBANK INTRADAY BACKTEST")
    print("=" * 70)

    data = pd.read_csv(
        TEST_FILE,
        index_col=0,
        parse_dates=True,
    )

    data = build_future_ranges(data)

    trades = []

    occupied_until = -1

    for i, (index, row) in enumerate(data.iterrows()):

        if i <= occupied_until:
            continue

        signal = row["Signal"]

        if signal not in ["BUY", "SELL"]:
            continue

        confidence = float(row["Confidence"])

        if confidence < 0.50:
            continue

        entry = float(row["Close"])

        if signal == "BUY":

            target = entry * (
                1 + TARGET_PCT / 100
            )

            stop = entry * (
                1 - STOP_PCT / 100
            )

        else:

            target = entry * (
                1 - TARGET_PCT / 100
            )

            stop = entry * (
                1 + STOP_PCT / 100
            )

        future = data.iloc[
            i + 1:
            i + 1 + HORIZON_BARS
        ]

        if future.empty:
            continue

        result = None
        exit_type = "TIME"

        for _, candle in future.iterrows():

            high = float(candle["High"])
            low = float(candle["Low"])

            if signal == "BUY":

                target_hit = high >= target
                stop_hit = low <= stop

            else:

                target_hit = low <= target
                stop_hit = high >= stop

            if target_hit and stop_hit:

                result = -STOP_PCT
                exit_type = "STOP"
                break

            if target_hit:

                result = TARGET_PCT
                exit_type = "TARGET"
                break

            if stop_hit:

                result = -STOP_PCT
                exit_type = "STOP"
                break

        if result is None:
            result = 0.0

        trades.append(
            {
                "Time": index,
                "Signal": signal,
                "Confidence": confidence,
                "Entry": entry,
                "Target": target,
                "Stop": stop,
                "Return": result,
                "Exit": exit_type,
            }
        )

        occupied_until = i + HORIZON_BARS

    trades = pd.DataFrame(trades)

    if trades.empty:
        print("No trades generated.")
        return

    print()
    print(f"Trades      : {len(trades)}")

    wins = (trades["Return"] > 0).sum()

    print(f"Wins        : {wins}")
    print(
        f"Win rate    : "
        f"{wins / len(trades) * 100:.2f}%"
    )

    print(
        f"Raw P&L     : "
        f"{trades['Return'].sum():.2f}%"
    )

    print(
        f"Profit factor: "
        f"{profit_factor(trades['Return']):.3f}"
    )

    print(
        f"Max drawdown: "
        f"{max_drawdown(trades['Return']):.2f}%"
    )

    print()
    print("SIGNAL BREAKDOWN")

    for signal in ["BUY", "SELL"]:

        subset = trades[
            trades["Signal"] == signal
        ]

        if subset.empty:
            continue

        win_rate = (
            (subset["Return"] > 0).mean() * 100
        )

        print(
            f"{signal:5s} | "
            f"{len(subset):4d} trades | "
            f"{win_rate:6.2f}% | "
            f"{subset['Return'].sum():7.2f}%"
        )

    print()
    print("EXIT BREAKDOWN")

    print(
        trades["Exit"]
        .value_counts()
        .to_string()
    )

    print()
    print("COST SENSITIVITY")

    for cost in COSTS:

        adjusted = trades["Return"] - cost

        print(
            f"Cost {cost:.3f}% | "
            f"P&L {adjusted.sum():8.2f}% | "
            f"PF {profit_factor(adjusted):.3f}"
        )

    output = Path(
        "data/intraday/"
        "hdfcbank_intraday_backtest_results.csv"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    trades.to_csv(
        output,
        index=False,
    )

    print()
    print(f"Trades saved: {output}")


if __name__ == "__main__":
    run_backtest()