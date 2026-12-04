"""
Walk-forward validation for the intraday BUY/SELL direction models.

Purpose:
- Avoid choosing the best threshold on the final test set.
- Train chronologically.
- Select confidence threshold on validation data.
- Evaluate the locked threshold on the following unseen test window.
- Repeat across multiple windows.

BUY:
    +0.30% target before -0.20% stop

SELL:
    -0.30% target before +0.20% stop

Entry:
    NEXT candle OPEN

No overlapping trades.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIG
# ============================================================

SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"

TARGET_PERCENT = 0.30
STOP_PERCENT = 0.20
HORIZON_BARS = 6

TRAIN_BARS = 500
VALIDATION_BARS = 150
TEST_BARS = 150
STEP_BARS = 100

THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

MIN_PROBABILITY_EDGE = 0.05

OUTPUT_PATH = Path(
    "data/intraday/intraday_direction_validation_results.csv"
)


# ============================================================
# DATA
# ============================================================

def download_data():

    print(f"\nDownloading {SYMBOL}...")
    print(f"Interval : {INTERVAL}")
    print(f"Period   : {PERIOD}")

    data = yf.download(
        SYMBOL,
        interval=INTERVAL,
        period=PERIOD,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError("No data downloaded.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    data = data[columns].copy()
    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    data = add_technical_indicators(
        data
    )

    features = [
        c
        for c in INTRADAY_FEATURE_COLUMNS
        if c in data.columns
    ]

    data = data.dropna(
        subset=features
    ).copy()

    print(f"Usable rows: {len(data)}")

    return data, features


# ============================================================
# TARGET
# ============================================================

def trade_outcome(data, index, direction):

    entry_index = index + 1

    if entry_index >= len(data):
        return np.nan

    entry = float(
        data.iloc[entry_index]["Open"]
    )

    if direction == "BUY":

        target = entry * (
            1 + TARGET_PERCENT / 100
        )

        stop = entry * (
            1 - STOP_PERCENT / 100
        )

    else:

        target = entry * (
            1 - TARGET_PERCENT / 100
        )

        stop = entry * (
            1 + STOP_PERCENT / 100
        )

    last_index = min(
        entry_index + HORIZON_BARS,
        len(data) - 1
    )

    for j in range(
        entry_index,
        last_index + 1
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        if direction == "BUY":

            target_hit = high >= target
            stop_hit = low <= stop

        else:

            target_hit = low <= target
            stop_hit = high >= stop

        # Conservative same-candle handling
        if target_hit and stop_hit:
            return 0

        if target_hit:
            return 1

        if stop_hit:
            return 0

    return 0


def build_targets(data):

    buy = []
    sell = []

    for i in range(len(data)):

        buy.append(
            trade_outcome(
                data,
                i,
                "BUY"
            )
        )

        sell.append(
            trade_outcome(
                data,
                i,
                "SELL"
            )
        )

    data["BUY_TARGET"] = buy
    data["SELL_TARGET"] = sell

    data = data.dropna(
        subset=[
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ).copy()

    data["BUY_TARGET"] = (
        data["BUY_TARGET"]
        .astype(int)
    )

    data["SELL_TARGET"] = (
        data["SELL_TARGET"]
        .astype(int)
    )

    return data


# ============================================================
# MODEL
# ============================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    data,
    signal_position,
    direction,
):

    entry_position = signal_position + 1

    if entry_position >= len(data):
        return None

    entry = float(
        data.iloc[entry_position]["Open"]
    )

    if direction == "BUY":

        target = entry * (
            1 + TARGET_PERCENT / 100
        )

        stop = entry * (
            1 - STOP_PERCENT / 100
        )

    else:

        target = entry * (
            1 - TARGET_PERCENT / 100
        )

        stop = entry * (
            1 + STOP_PERCENT / 100
        )

    last_position = min(
        entry_position + HORIZON_BARS,
        len(data) - 1
    )

    exit_price = None
    reason = None

    for j in range(
        entry_position,
        last_position + 1
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        if direction == "BUY":

            target_hit = high >= target
            stop_hit = low <= stop

        else:

            target_hit = low <= target
            stop_hit = high >= stop

        if target_hit and stop_hit:

            exit_price = stop
            reason = "STOP"
            break

        if target_hit:

            exit_price = target
            reason = "TARGET"
            break

        if stop_hit:

            exit_price = stop
            reason = "STOP"
            break

    if exit_price is None:

        exit_price = float(
            data.iloc[last_position]["Close"]
        )

        reason = "TIME"

    if direction == "BUY":

        pnl = (
            (exit_price - entry)
            / entry
        ) * 100

    else:

        pnl = (
            (entry - exit_price)
            / entry
        ) * 100

    return {
        "direction": direction,
        "pnl": pnl,
        "reason": reason,
        "entry_position": entry_position,
        "last_position": last_position,
    }


# ============================================================
# BACKTEST
# ============================================================

def run_backtest(
    data,
    buy_probability,
    sell_probability,
    threshold,
):

    trades = []

    next_available = 0

    for i in range(len(data)):

        if i < next_available:
            continue

        buy_p = float(
            buy_probability[i]
        )

        sell_p = float(
            sell_probability[i]
        )

        buy_valid = (
            buy_p >= threshold
        )

        sell_valid = (
            sell_p >= threshold
        )

        direction = None

        if buy_valid and sell_valid:

            if buy_p >= (
                sell_p
                + MIN_PROBABILITY_EDGE
            ):

                direction = "BUY"

            elif sell_p >= (
                buy_p
                + MIN_PROBABILITY_EDGE
            ):

                direction = "SELL"

        elif buy_valid:

            direction = "BUY"

        elif sell_valid:

            direction = "SELL"

        if direction is None:
            continue

        trade = simulate_trade(
            data,
            i,
            direction
        )

        if trade is None:
            continue

        trade["buy_probability"] = buy_p
        trade["sell_probability"] = sell_p

        trades.append(trade)

        next_available = min(
            i + HORIZON_BARS + 2,
            len(data)
        )

    return trades


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(trades):

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "profit_factor": 0.0,
            "drawdown": 0.0,
            "buy": 0,
            "sell": 0,
        }

    pnl = np.array(
        [
            t["pnl"]
            for t in trades
        ],
        dtype=float,
    )

    wins = (
        pnl > 0
    ).sum()

    gross_profit = pnl[
        pnl > 0
    ].sum()

    gross_loss = abs(
        pnl[pnl < 0].sum()
    )

    if gross_loss == 0:

        profit_factor = (
            float("inf")
            if gross_profit > 0
            else 0.0
        )

    else:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    equity = np.cumsum(pnl)

    peak = np.maximum.accumulate(
        equity
    )

    drawdown = (
        equity - peak
    ).min()

    buy_count = sum(
        t["direction"] == "BUY"
        for t in trades
    )

    sell_count = sum(
        t["direction"] == "SELL"
        for t in trades
    )

    return {
        "trades": len(trades),
        "win_rate": (
            wins
            / len(trades)
            * 100
        ),
        "pnl": pnl.sum(),
        "profit_factor": profit_factor,
        "drawdown": drawdown,
        "buy": buy_count,
        "sell": sell_count,
    }


# ============================================================
# SELECT THRESHOLD ON VALIDATION
# ============================================================

def choose_threshold(
    validation_data,
    buy_model,
    sell_model,
    features,
):

    X = validation_data[
        features
    ]

    buy_probability = (
        buy_model.predict_proba(X)[:, 1]
    )

    sell_probability = (
        sell_model.predict_proba(X)[:, 1]
    )

    best_threshold = None
    best_metrics = None

    for threshold in THRESHOLDS:

        trades = run_backtest(
            validation_data,
            buy_probability,
            sell_probability,
            threshold,
        )

        metrics = calculate_metrics(
            trades
        )

        # Require at least 5 trades.
        if metrics["trades"] < 5:
            continue

        if (
            best_metrics is None
            or metrics["pnl"]
            > best_metrics["pnl"]
        ):

            best_threshold = threshold
            best_metrics = metrics

    return (
        best_threshold,
        best_metrics,
    )


# ============================================================
# MAIN WALK-FORWARD PROCESS
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("INTRADAY WALK-FORWARD VALIDATION")
    print("=" * 70)

    data, features = download_data()

    data = build_targets(data)

    print(
        f"\nFinal usable rows: {len(data)}"
    )

    results = []

    start = 0
    window_number = 1

    while True:

        train_start = start
        train_end = (
            train_start
            + TRAIN_BARS
        )

        validation_end = (
            train_end
            + VALIDATION_BARS
        )

        test_end = (
            validation_end
            + TEST_BARS
        )

        if test_end > len(data):
            break

        train = data.iloc[
            train_start:train_end
        ].copy()

        validation = data.iloc[
            train_end:validation_end
        ].copy()

        test = data.iloc[
            validation_end:test_end
        ].copy()

        print("\n" + "=" * 70)
        print(
            f"WINDOW {window_number}"
        )
        print("=" * 70)

        print(
            f"Train      : {len(train)} rows"
        )

        print(
            f"Validation : {len(validation)} rows"
        )

        print(
            f"Test       : {len(test)} rows"
        )

        # ----------------------------------------------------
        # TRAIN BUY
        # ----------------------------------------------------

        buy_model = create_model()

        buy_model.fit(
            train[features],
            train["BUY_TARGET"]
        )

        # ----------------------------------------------------
        # TRAIN SELL
        # ----------------------------------------------------

        sell_model = create_model()

        sell_model.fit(
            train[features],
            train["SELL_TARGET"]
        )

        # ----------------------------------------------------
        # SELECT THRESHOLD ONLY ON VALIDATION
        # ----------------------------------------------------

        threshold, validation_metrics = (
            choose_threshold(
                validation,
                buy_model,
                sell_model,
                features,
            )
        )

        if threshold is None:

            print(
                "No valid threshold found."
            )

            start += STEP_BARS
            window_number += 1
            continue

        print(
            f"\nLocked threshold: "
            f"{threshold:.2f}"
        )

        print(
            "\nValidation performance:"
        )

        print(
            f"Trades : "
            f"{validation_metrics['trades']}"
        )

        print(
            f"Win %  : "
            f"{validation_metrics['win_rate']:.2f}"
        )

        print(
            f"P&L    : "
            f"{validation_metrics['pnl']:.2f}%"
        )

        print(
            f"PF     : "
            f"{validation_metrics['profit_factor']:.3f}"
        )

        # ----------------------------------------------------
        # FINAL UNSEEN TEST
        # ----------------------------------------------------

        X_test = test[
            features
        ]

        buy_probability = (
            buy_model.predict_proba(
                X_test
            )[:, 1]
        )

        sell_probability = (
            sell_model.predict_proba(
                X_test
            )[:, 1]
        )

        test_trades = run_backtest(
            test,
            buy_probability,
            sell_probability,
            threshold,
        )

        test_metrics = calculate_metrics(
            test_trades
        )

        print(
            "\nUNSEEN TEST:"
        )

        print(
            f"Trades : "
            f"{test_metrics['trades']}"
        )

        print(
            f"Win %  : "
            f"{test_metrics['win_rate']:.2f}"
        )

        print(
            f"P&L    : "
            f"{test_metrics['pnl']:.2f}%"
        )

        print(
            f"PF     : "
            f"{test_metrics['profit_factor']:.3f}"
        )

        print(
            f"DD     : "
            f"{test_metrics['drawdown']:.2f}%"
        )

        print(
            f"BUY    : "
            f"{test_metrics['buy']}"
        )

        print(
            f"SELL   : "
            f"{test_metrics['sell']}"
        )

        results.append({
            "window": window_number,
            "threshold": threshold,
            "validation_trades":
                validation_metrics["trades"],
            "validation_win_rate":
                validation_metrics["win_rate"],
            "validation_pnl":
                validation_metrics["pnl"],
            "validation_pf":
                validation_metrics["profit_factor"],
            "test_trades":
                test_metrics["trades"],
            "test_win_rate":
                test_metrics["win_rate"],
            "test_pnl":
                test_metrics["pnl"],
            "test_pf":
                test_metrics["profit_factor"],
            "test_drawdown":
                test_metrics["drawdown"],
            "test_buy":
                test_metrics["buy"],
            "test_sell":
                test_metrics["sell"],
        })

        start += STEP_BARS
        window_number += 1

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("WALK-FORWARD SUMMARY")
    print("=" * 70)

    if not results:

        print(
            "No complete validation windows available."
        )

        return

    results_df = pd.DataFrame(
        results
    )

    print(
        results_df.to_string(
            index=False
        )
    )

    total_test_trades = int(
        results_df[
            "test_trades"
        ].sum()
    )

    total_test_pnl = float(
        results_df[
            "test_pnl"
        ].sum()
    )

    positive_windows = int(
        (
            results_df[
                "test_pnl"
            ] > 0
        ).sum()
    )

    total_windows = len(
        results_df
    )

    print("\n" + "-" * 70)

    print(
        f"Total test trades : "
        f"{total_test_trades}"
    )

    print(
        f"Total test P&L    : "
        f"{total_test_pnl:.2f}%"
    )

    print(
        f"Positive windows  : "
        f"{positive_windows}/"
        f"{total_windows}"
    )

    print(
        f"Window success %  : "
        f"{positive_windows / total_windows * 100:.2f}%"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nResults saved:"
        f"\n{OUTPUT_PATH}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()