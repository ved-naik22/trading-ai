from __future__ import annotations

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


# =========================================================
# STRATEGY
# =========================================================

HORIZON = 6

TARGET = 0.0020       # 0.20%
STOP = 0.0020         # 0.20%

# We will test several cost assumptions.
COST_SCENARIOS = {
    "ZERO_COST": 0.0000,
    "0.05%_ROUND_TRIP": 0.0005,
    "0.10%_ROUND_TRIP": 0.0010,
    "0.20%_ROUND_TRIP": 0.0020,
}


# =========================================================
# TARGET
# =========================================================

def create_target(data: pd.DataFrame) -> pd.Series:

    entry_price = data["Open"].shift(-1)

    future_price = data["Close"].shift(
        -(HORIZON + 1)
    )

    future_return = (
        future_price / entry_price
    ) - 1.0

    target = pd.Series(
        0,
        index=data.index,
        dtype="int64",
    )

    target[
        future_return >= TARGET
    ] = 1

    target[
        future_return <= -TARGET
    ] = -1

    target[
        future_return.isna()
    ] = pd.NA

    return target.astype("Int64")


# =========================================================
# MODEL
# =========================================================

def train_model(
    data: pd.DataFrame,
    target: pd.Series,
):

    dataset = data[
        INTRADAY_FEATURE_COLUMNS
    ].copy()

    dataset["Target"] = target

    dataset = dataset.dropna()

    total = len(dataset)

    train_end = int(
        total * 0.70
    )

    validation_end = int(
        total * 0.85
    )

    train = dataset.iloc[
        :train_end
    ]

    test = dataset.iloc[
        validation_end:
    ]

    X_train = train[
        INTRADAY_FEATURE_COLUMNS
    ]

    y_train = train["Target"].astype(int)

    X_test = test[
        INTRADAY_FEATURE_COLUMNS
    ]

    y_test = test["Target"].astype(int)

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    return (
        model,
        dataset,
        test,
        predictions,
        y_test,
    )


# =========================================================
# TRADE SIMULATION
# =========================================================

def simulate_trade(
    data: pd.DataFrame,
    position: int,
    signal: int,
) -> dict | None:

    start = position + 1

    end = start + HORIZON

    if end > len(data):

        return None

    future = data.iloc[
        start:end
    ]

    if len(future) < HORIZON:

        return None

    entry_candle = future.iloc[0]

    entry_price = float(
        entry_candle["Open"]
    )

    if signal == 1:

        target_price = (
            entry_price
            * (1 + TARGET)
        )

        stop_price = (
            entry_price
            * (1 - STOP)
        )

    elif signal == -1:

        target_price = (
            entry_price
            * (1 - TARGET)
        )

        stop_price = (
            entry_price
            * (1 + STOP)
        )

    else:

        return None

    exit_price = None
    exit_reason = None
    exit_time = None

    ambiguous = False

    # -----------------------------------------------------
    # Monitor next 30 minutes
    # -----------------------------------------------------

    for timestamp, candle in future.iterrows():

        high = float(
            candle["High"]
        )

        low = float(
            candle["Low"]
        )

        if signal == 1:

            target_hit = (
                high >= target_price
            )

            stop_hit = (
                low <= stop_price
            )

        else:

            target_hit = (
                low <= target_price
            )

            stop_hit = (
                high >= stop_price
            )

        # -------------------------------------------------
        # Both target and stop in same candle
        # -------------------------------------------------

        if target_hit and stop_hit:

            ambiguous = True

            # Conservative assumption:
            # stop happened first.

            exit_price = stop_price

            exit_reason = (
                "STOP_AMBIGUOUS"
            )

            exit_time = timestamp

            break

        if target_hit:

            exit_price = target_price

            exit_reason = "TARGET"

            exit_time = timestamp

            break

        if stop_hit:

            exit_price = stop_price

            exit_reason = "STOP"

            exit_time = timestamp

            break

    # -----------------------------------------------------
    # Neither target nor stop hit
    # -----------------------------------------------------

    if exit_price is None:

        last_candle = future.iloc[-1]

        exit_price = float(
            last_candle["Close"]
        )

        exit_reason = "TIME_EXIT"

        exit_time = future.index[-1]

    # -----------------------------------------------------
    # Gross return
    # -----------------------------------------------------

    if signal == 1:

        gross_return = (
            exit_price
            / entry_price
        ) - 1.0

    else:

        gross_return = (
            entry_price
            / exit_price
        ) - 1.0

    return {
        "Entry_Time":
            future.index[0],

        "Exit_Time":
            exit_time,

        "Signal":
            signal,

        "Entry_Price":
            entry_price,

        "Exit_Price":
            exit_price,

        "Target_Price":
            target_price,

        "Stop_Price":
            stop_price,

        "Gross_Return":
            gross_return,

        "Exit_Reason":
            exit_reason,

        "Ambiguous":
            ambiguous,
    }


# =========================================================
# BACKTEST STOCK
# =========================================================

def backtest_stock(
    stock_name: str,
    symbol: str,
):

    print()
    print("=" * 70)
    print(
        f"BACKTESTING {stock_name}"
    )
    print("=" * 70)

    data = get_historical_data(
        symbol,
        period="1mo",
        interval="5m",
    )

    if data.empty:

        print("No data.")

        return []

    print(
        f"Raw candles: {len(data)}"
    )

    data = add_technical_indicators(
        data
    )

    target = create_target(
        data
    )

    (
        model,
        dataset,
        test,
        predictions,
        y_test,
    ) = train_model(
        data,
        target,
    )

    results = []

    for timestamp, prediction in zip(
        test.index,
        predictions,
    ):

        signal = int(
            prediction
        )

        if signal == 0:

            continue

        try:

            position = data.index.get_loc(
                timestamp
            )

        except KeyError:

            continue

        trade = simulate_trade(
            data,
            position,
            signal,
        )

        if trade is None:

            continue

        trade["Stock"] = stock_name

        results.append(
            trade
        )

    return results


# =========================================================
# STATISTICS
# =========================================================

def calculate_statistics(
    trades: pd.DataFrame,
    cost: float,
):

    if trades.empty:

        return {
            "Trades": 0,
            "Wins": 0,
            "Losses": 0,
            "Win_Rate": 0.0,
            "Gross_Return": 0.0,
            "Net_Return": 0.0,
            "Profit_Factor": 0.0,
            "Max_Drawdown": 0.0,
            "Average_Trade": 0.0,
        }

    net_returns = (
        trades["Gross_Return"]
        - cost
    )

    wins = net_returns[
        net_returns > 0
    ]

    losses = net_returns[
        net_returns <= 0
    ]

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    else:

        profit_factor = np.inf

    equity = (
        1
        + net_returns
    ).cumprod()

    running_max = (
        equity.cummax()
    )

    drawdown = (
        equity
        / running_max
    ) - 1

    return {
        "Trades":
            len(trades),

        "Wins":
            len(wins),

        "Losses":
            len(losses),

        "Win_Rate":
            len(wins)
            / len(trades),

        "Gross_Return":
            trades[
                "Gross_Return"
            ].sum(),

        "Net_Return":
            net_returns.sum(),

        "Profit_Factor":
            profit_factor,

        "Max_Drawdown":
            drawdown.min(),

        "Average_Trade":
            net_returns.mean(),
    }


# =========================================================
# PRINT STATISTICS
# =========================================================

def print_statistics(
    title: str,
    trades: pd.DataFrame,
):

    print()
    print("-" * 70)
    print(title)
    print("-" * 70)

    if trades.empty:

        print("No trades.")

        return

    # -----------------------------------------------------
    # Gross
    # -----------------------------------------------------

    gross = trades[
        "Gross_Return"
    ].sum()

    print(
        f"Trades          : "
        f"{len(trades)}"
    )

    print(
        f"Gross return    : "
        f"{gross:.2%}"
    )

    print()

    # -----------------------------------------------------
    # Cost scenarios
    # -----------------------------------------------------

    print(
        "COST SENSITIVITY"
    )

    print(
        "-" * 70
    )

    for name, cost in COST_SCENARIOS.items():

        stats = calculate_statistics(
            trades,
            cost,
        )

        print(
            f"{name:<22}"
            f" Net: {stats['Net_Return']:>8.2%}"
            f" | Win: {stats['Win_Rate']:>6.2%}"
            f" | PF: {stats['Profit_Factor']:>7.3f}"
            f" | DD: {stats['Max_Drawdown']:>8.2%}"
        )


# =========================================================
# PER-STOCK COST TABLE
# =========================================================

def print_cost_table(
    trades: pd.DataFrame,
):

    print()
    print("=" * 70)
    print(
        "COST SENSITIVITY — ALL STOCKS"
    )
    print("=" * 70)

    print()

    for name, cost in COST_SCENARIOS.items():

        stats = calculate_statistics(
            trades,
            cost,
        )

        print(
            f"{name:<22} "
            f"Net Return: "
            f"{stats['Net_Return']:>9.2%} | "
            f"Win Rate: "
            f"{stats['Win_Rate']:>7.2%} | "
            f"PF: "
            f"{stats['Profit_Factor']:>7.3f} | "
            f"Max DD: "
            f"{stats['Max_Drawdown']:>8.2%}"
        )


# =========================================================
# MAIN
# =========================================================

def main():

    print("#" * 70)

    print(
        "CANDIDATE A — COST SENSITIVITY BACKTEST"
    )

    print("#" * 70)

    print()
    print(
        "Target: ±0.20%"
    )

    print(
        "Stop: ±0.20%"
    )

    print(
        "Horizon: 30 minutes"
    )

    print(
        "Entry: next candle OPEN"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "The model and trades are unchanged."
    )

    print(
        "Only transaction-cost assumptions are varied."
    )

    all_trades = []

    for stock_name, symbol in STOCKS.items():

        stock_trades = backtest_stock(
            stock_name,
            symbol,
        )

        all_trades.extend(
            stock_trades
        )

    if not all_trades:

        print(
            "No trades generated."
        )

        return

    trades = pd.DataFrame(
        all_trades
    )

    # -----------------------------------------------------
    # Overall
    # -----------------------------------------------------

    print_statistics(
        "ALL STOCKS",
        trades,
    )

    # -----------------------------------------------------
    # BUY
    # -----------------------------------------------------

    buy_trades = trades[
        trades["Signal"] == 1
    ]

    print_statistics(
        "BUY TRADES",
        buy_trades,
    )

    # -----------------------------------------------------
    # SELL
    # -----------------------------------------------------

    sell_trades = trades[
        trades["Signal"] == -1
    ]

    print_statistics(
        "SELL TRADES",
        sell_trades,
    )

    # -----------------------------------------------------
    # Per stock
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print(
        "PER-STOCK RESULTS"
    )
    print("=" * 70)

    for stock_name in STOCKS:

        stock_trades = trades[
            trades["Stock"]
            == stock_name
        ]

        print_statistics(
            stock_name,
            stock_trades,
        )

    # -----------------------------------------------------
    # Exit reasons
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print(
        "EXIT REASONS"
    )
    print("=" * 70)

    print(
        trades[
            "Exit_Reason"
        ].value_counts()
    )

    # -----------------------------------------------------
    # Ambiguous trades
    # -----------------------------------------------------

    ambiguous_count = int(
        trades["Ambiguous"].sum()
    )

    print()

    print(
        f"Ambiguous trades: "
        f"{ambiguous_count}"
    )

    # -----------------------------------------------------
    # Cost sensitivity summary
    # -----------------------------------------------------

    print_cost_table(
        trades
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    output_file = (
        "candidate_a_backtest_trades.csv"
    )

    trades.to_csv(
        output_file,
        index=False,
    )

    print()

    print(
        f"Trades saved to: "
        f"{output_file}"
    )

    print()
    print("#" * 70)

    print(
        "BACKTEST COMPLETE"
    )

    print("#" * 70)


if __name__ == "__main__":
    main()