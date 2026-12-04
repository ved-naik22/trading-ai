from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "HDFCBANK.NS"

TARGET_PCT = 0.75
STOP_PCT = 0.50
HORIZON_DAYS = 2

DEVELOPMENT_PERCENT = 0.70


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data():

    print("=" * 80)
    print("DOWNLOADING HDFCBANK")
    print("=" * 80)

    data = yf.download(
        SYMBOL,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError("No HDFCBANK data returned.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[
        ["Open", "High", "Low", "Close", "Volume"]
    ].copy()

    data.index = pd.to_datetime(data.index)
    data.sort_index(inplace=True)

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    data,
    index,
    direction,
):

    entry_index = index + 1

    if (
        entry_index >= len(data)
        or entry_index + HORIZON_DAYS > len(data)
    ):
        return None

    entry = float(data.iloc[entry_index]["Open"])

    if direction == "BUY":

        target = entry * (1 + TARGET_PCT / 100)
        stop = entry * (1 - STOP_PCT / 100)

    else:

        target = entry * (1 - TARGET_PCT / 100)
        stop = entry * (1 + STOP_PCT / 100)

    for j in range(
        entry_index,
        entry_index + HORIZON_DAYS,
    ):

        high = float(data.iloc[j]["High"])
        low = float(data.iloc[j]["Low"])

        if direction == "BUY":

            target_hit = high >= target
            stop_hit = low <= stop

            if target_hit and stop_hit:
                return -STOP_PCT

            if stop_hit:
                return -STOP_PCT

            if target_hit:
                return TARGET_PCT

        else:

            target_hit = low <= target
            stop_hit = high >= stop

            if target_hit and stop_hit:
                return -STOP_PCT

            if stop_hit:
                return -STOP_PCT

            if target_hit:
                return TARGET_PCT

    final_close = float(
        data.iloc[
            entry_index + HORIZON_DAYS - 1
        ]["Close"]
    )

    if direction == "BUY":

        return (
            (final_close - entry)
            / entry
            * 100
        )

    else:

        return (
            (entry - final_close)
            / entry
            * 100
        )


# ============================================================
# STATISTICS
# ============================================================

def calculate_stats(returns):

    returns = [
        x for x in returns
        if x is not None
    ]

    if not returns:

        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "pf": 0,
            "dd": 0,
        }

    series = pd.Series(
        returns,
        dtype=float,
    )

    wins = series[series > 0]
    losses = series[series < 0]

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    if gross_loss > 0:
        pf = gross_profit / gross_loss
    else:
        pf = float("inf")

    equity = series.cumsum()
    peak = equity.cummax()
    drawdown = equity - peak

    return {
        "trades": len(series),
        "win_rate": (
            len(wins)
            / len(series)
            * 100
        ),
        "pnl": series.sum(),
        "pf": pf,
        "dd": drawdown.min(),
    }


# ============================================================
# STRATEGY DEFINITIONS
# ============================================================

def strategy_rsi(row):

    rsi = row["RSI_14"]

    if rsi < 30:
        return "BUY"

    if rsi > 70:
        return "SELL"

    return "NO TRADE"


def strategy_ema(row):

    if (
        row["EMA_20"]
        > row["EMA_50"]
    ):
        return "BUY"

    if (
        row["EMA_20"]
        < row["EMA_50"]
    ):
        return "SELL"

    return "NO TRADE"


def strategy_macd(row):

    if (
        row["MACD"]
        > row["MACD_Signal"]
    ):
        return "BUY"

    if (
        row["MACD"]
        < row["MACD_Signal"]
    ):
        return "SELL"

    return "NO TRADE"


def strategy_sma(row):

    if (
        row["Close"]
        > row["SMA_50"]
    ):
        return "BUY"

    if (
        row["Close"]
        < row["SMA_50"]
    ):
        return "SELL"

    return "NO TRADE"


def strategy_bollinger(row):

    position = row["BB_Position"]

    if position < 0.10:
        return "BUY"

    if position > 0.90:
        return "SELL"

    return "NO TRADE"


# ============================================================
# RUN STRATEGY
# ============================================================

def run_strategy(
    data,
    strategy_name,
    strategy_function,
    start_index,
    end_index,
):

    returns = []

    signal_count = 0

    for i in range(
        start_index,
        end_index,
    ):

        row = data.iloc[i]

        signal = strategy_function(
            row
        )

        if signal == "NO TRADE":
            continue

        signal_count += 1

        result = simulate_trade(
            data,
            i,
            signal,
        )

        if result is not None:
            returns.append(result)

    stats = calculate_stats(
        returns
    )

    return {
        "strategy": strategy_name,
        "signals": signal_count,
        **stats,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 80)
    print("HDFCBANK SIMPLE STRATEGY BASELINE")
    print("=" * 80)

    print()
    print(
        f"Target  : {TARGET_PCT:.2f}%"
    )

    print(
        f"Stop    : {STOP_PCT:.2f}%"
    )

    print(
        f"Horizon : {HORIZON_DAYS} days"
    )

    raw_data = download_data()

    data = add_technical_indicators(
        raw_data.copy()
    )

    data = data.dropna(
        subset=[
            "RSI_14",
            "EMA_20",
            "EMA_50",
            "MACD",
            "MACD_Signal",
            "SMA_50",
            "BB_Position",
        ]
    )

    print()
    print(
        f"Usable rows: {len(data)}"
    )

    development_end = int(
        len(data)
        * DEVELOPMENT_PERCENT
    )

    # --------------------------------------------------------
    # DEVELOPMENT
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("DEVELOPMENT PERIOD")
    print("=" * 80)

    development_results = []

    strategies = [
        (
            "RSI 30/70",
            strategy_rsi,
        ),
        (
            "EMA20/50",
            strategy_ema,
        ),
        (
            "MACD",
            strategy_macd,
        ),
        (
            "SMA50",
            strategy_sma,
        ),
        (
            "Bollinger 10/90",
            strategy_bollinger,
        ),
    ]

    for name, function in strategies:

        result = run_strategy(
            data,
            name,
            function,
            0,
            development_end,
        )

        development_results.append(
            result
        )

        print(
            f"{name:<20}"
            f"Signals {result['signals']:>4} | "
            f"Trades {result['trades']:>4} | "
            f"Win {result['win_rate']:>6.2f}% | "
            f"P&L {result['pnl']:>+8.2f}% | "
            f"PF {result['pf']:>6.3f}"
        )

    # --------------------------------------------------------
    # SELECT BASELINE
    # --------------------------------------------------------

    valid_results = [
        r
        for r in development_results
        if r["trades"] >= 10
    ]

    if valid_results:

        selected = max(
            valid_results,
            key=lambda r: r["pnl"],
        )

    else:

        selected = None

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("FINAL UNTOUCHED TEST")
    print("=" * 80)

    final_results = []

    for name, function in strategies:

        result = run_strategy(
            data,
            name,
            function,
            development_end,
            len(data),
        )

        final_results.append(
            result
        )

        print(
            f"{name:<20}"
            f"Signals {result['signals']:>4} | "
            f"Trades {result['trades']:>4} | "
            f"Win {result['win_rate']:>6.2f}% | "
            f"P&L {result['pnl']:>+8.2f}% | "
            f"PF {result['pf']:>6.3f} | "
            f"DD {result['dd']:>+7.2f}%"
        )

    # --------------------------------------------------------
    # SELECTED BASELINE
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("SELECTED DEVELOPMENT BASELINE")
    print("=" * 80)

    if selected is None:

        print(
            "No strategy had enough development trades."
        )

    else:

        selected_name = selected[
            "strategy"
        ]

        selected_test = next(
            r
            for r in final_results
            if r["strategy"]
            == selected_name
        )

        print(
            f"Selected strategy: "
            f"{selected_name}"
        )

        print()
        print(
            "Development:"
        )

        print(
            f"Trades     : "
            f"{selected['trades']}"
        )

        print(
            f"Win rate   : "
            f"{selected['win_rate']:.2f}%"
        )

        print(
            f"P&L        : "
            f"{selected['pnl']:+.2f}%"
        )

        print(
            f"PF         : "
            f"{selected['pf']:.3f}"
        )

        print()
        print(
            "Untouched test:"
        )

        print(
            f"Trades     : "
            f"{selected_test['trades']}"
        )

        print(
            f"Win rate   : "
            f"{selected_test['win_rate']:.2f}%"
        )

        print(
            f"P&L        : "
            f"{selected_test['pnl']:+.2f}%"
        )

        print(
            f"PF         : "
            f"{selected_test['pf']:.3f}"
        )

        print(
            f"Max DD     : "
            f"{selected_test['dd']:+.2f}%"
        )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output = pd.DataFrame(
        final_results
    )

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_simple_strategy_results.csv"
    )

    output.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        f"Results saved to:\n{output_file}"
    )

    print()
    print("=" * 80)
    print(
        "Research baseline only."
    )
    print(
        "No options data or live trading is involved."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()