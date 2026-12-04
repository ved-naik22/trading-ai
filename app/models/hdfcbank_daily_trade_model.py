from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "HDFCBANK.NS"

TARGET_PCT = 0.75
STOP_PCT = 0.50
HORIZON_DAYS = 3

# First 70% of the data is used for model development.
# Final 30% remains completely untouched until final test.
DEVELOPMENT_PERCENT = 0.70

# Within development data:
# 70% -> model training
# 30% -> threshold validation
VALIDATION_PERCENT = 0.30

# Minimum validation trades required for a threshold.
MIN_VALIDATION_TRADES = 20

# Confidence thresholds to test.
CONFIDENCE_THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ROC_10",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "Volatility_20D",
    "Volume_Ratio",
    "OBV",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data():

    print()
    print("=" * 80)
    print("DOWNLOADING HDFCBANK DAILY DATA")
    print("=" * 80)

    data = yf.download(
        SYMBOL,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError(
            "Could not download HDFCBANK daily data."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns: {missing}"
        )

    data = data[required].copy()

    data.index = pd.to_datetime(data.index)

    data.sort_index(inplace=True)

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# CREATE TRADE TARGET
# ============================================================

def create_trade_target(data):

    """
    Creates a mutually-exclusive trading target.

    0 = NO TRADE
    1 = BUY
    2 = SELL

    Entry:
        Next day's OPEN

    BUY:
        +0.75% target reached before
        -0.50% stop

    SELL:
        -0.75% target reached before
        +0.50% stop

    If the daily candle is ambiguous or neither
    direction reaches its target:
        NO TRADE

    Important:
    Daily OHLC does not reveal the exact order of
    intraday price movements. Therefore ambiguous
    candles are treated conservatively.
    """

    data = data.copy()

    targets = []

    for i in range(len(data)):

        entry_index = i + 1

        # Need complete future horizon.
        if (
            entry_index >= len(data)
            or entry_index + HORIZON_DAYS > len(data)
        ):
            targets.append(np.nan)
            continue

        entry_price = float(
            data.iloc[entry_index]["Open"]
        )

        buy_target = (
            entry_price
            * (1 + TARGET_PCT / 100)
        )

        buy_stop = (
            entry_price
            * (1 - STOP_PCT / 100)
        )

        sell_target = (
            entry_price
            * (1 - TARGET_PCT / 100)
        )

        sell_stop = (
            entry_price
            * (1 + STOP_PCT / 100)
        )

        result = 0

        for j in range(
            entry_index,
            entry_index + HORIZON_DAYS,
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            # BUY conditions
            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            # SELL conditions
            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            # ------------------------------------------------
            # Ambiguous candle
            # ------------------------------------------------

            if (
                buy_target_hit
                and buy_stop_hit
            ):
                result = 0
                break

            if (
                sell_target_hit
                and sell_stop_hit
            ):
                result = 0
                break

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if buy_target_hit:
                result = 1
                break

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            if sell_target_hit:
                result = 2
                break

        targets.append(result)

    data["Target"] = targets

    return data


# ============================================================
# PREPARE DATASET
# ============================================================

def prepare_dataset(data):

    data = add_technical_indicators(
        data.copy()
    )

    data = create_trade_target(data)

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    data["Target"] = data["Target"].astype(int)

    X = data[FEATURE_COLUMNS].copy()

    y = data["Target"].copy()

    return data, X, y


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
        n_jobs=2,
    )


# ============================================================
# SIMULATE UNDERLYING TRADE
# ============================================================

def simulate_trade(
    data,
    index,
    signal,
):

    """
    Simulates the same trade definition used
    by the target.

    Returns:
        +TARGET_PCT
        -STOP_PCT
        or 0 for NO TRADE / unresolved.
    """

    entry_index = index + 1

    if (
        entry_index >= len(data)
        or entry_index + HORIZON_DAYS > len(data)
    ):
        return 0.0

    entry_price = float(
        data.iloc[entry_index]["Open"]
    )

    if signal == 1:

        target_price = (
            entry_price
            * (1 + TARGET_PCT / 100)
        )

        stop_price = (
            entry_price
            * (1 - STOP_PCT / 100)
        )

    elif signal == 2:

        target_price = (
            entry_price
            * (1 - TARGET_PCT / 100)
        )

        stop_price = (
            entry_price
            * (1 + STOP_PCT / 100)
        )

    else:

        return 0.0

    for j in range(
        entry_index,
        entry_index + HORIZON_DAYS,
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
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

        # Conservative ambiguity handling.
        if target_hit and stop_hit:

            return -STOP_PCT

        if stop_hit:

            return -STOP_PCT

        if target_hit:

            return TARGET_PCT

    return 0.0


# ============================================================
# CALCULATE TRADE STATISTICS
# ============================================================

def calculate_stats(returns):

    returns = list(returns)

    if not returns:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    series = pd.Series(
        returns,
        dtype=float,
    )

    wins = series[
        series > 0
    ]

    losses = series[
        series < 0
    ]

    trades = len(series)

    win_count = len(wins)

    loss_count = len(losses)

    win_rate = (
        win_count
        / trades
        * 100
    )

    pnl = series.sum()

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

        profit_factor = float("inf")

    equity = series.cumsum()

    peak = equity.cummax()

    drawdown = (
        equity - peak
    )

    max_drawdown = drawdown.min()

    return {
        "trades": trades,
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "pnl": pnl,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

def get_probability_columns(
    model,
    X,
):

    probabilities = model.predict_proba(X)

    result = {
        "BUY": np.zeros(len(X)),
        "SELL": np.zeros(len(X)),
        "NO_TRADE": np.zeros(len(X)),
    }

    for column_index, class_value in enumerate(
        model.classes_
    ):

        if class_value == 1:

            result["BUY"] = (
                probabilities[:, column_index]
            )

        elif class_value == 2:

            result["SELL"] = (
                probabilities[:, column_index]
            )

        elif class_value == 0:

            result["NO_TRADE"] = (
                probabilities[:, column_index]
            )

    return result


# ============================================================
# APPLY CONFIDENCE THRESHOLD
# ============================================================

def generate_signals(
    probabilities,
    threshold,
):

    signals = []

    for buy_probability, sell_probability in zip(
        probabilities["BUY"],
        probabilities["SELL"],
    ):

        if (
            buy_probability >= threshold
            and buy_probability > sell_probability
        ):

            signals.append(1)

        elif (
            sell_probability >= threshold
            and sell_probability > buy_probability
        ):

            signals.append(2)

        else:

            signals.append(0)

    return np.array(
        signals,
        dtype=int,
    )


# ============================================================
# EVALUATE SIGNALS
# ============================================================

def evaluate_signals(
    data,
    signals,
    start_index,
):

    returns = []

    trade_records = []

    for local_index, signal in enumerate(
        signals
    ):

        if signal == 0:
            continue

        absolute_index = (
            start_index
            + local_index
        )

        result = simulate_trade(
            data,
            absolute_index,
            signal,
        )

        returns.append(result)

        trade_records.append(
            {
                "index": absolute_index,
                "signal": (
                    "BUY"
                    if signal == 1
                    else "SELL"
                ),
                "return": result,
            }
        )

    stats = calculate_stats(
        returns
    )

    return stats, trade_records


# ============================================================
# MAIN
# ============================================================

def run_model():

    data = download_data()

    data, X, y = prepare_dataset(
        data
    )

    print()
    print("=" * 80)
    print("DAILY TRADE MODEL DATASET")
    print("=" * 80)

    print(
        f"Usable rows: {len(data)}"
    )

    # ========================================================
    # SPLIT
    # ========================================================

    development_end = int(
        len(data)
        * DEVELOPMENT_PERCENT
    )

    development_data = data.iloc[
        :development_end
    ].copy()

    test_data = data.iloc[
        development_end:
    ].copy()

    X_development = X.iloc[
        :development_end
    ]

    y_development = y.iloc[
        :development_end
    ]

    X_test = X.iloc[
        development_end:
    ]

    y_test = y.iloc[
        development_end:
    ]

    print()
    print(
        f"Development rows : "
        f"{len(development_data)}"
    )

    print(
        f"Final test rows  : "
        f"{len(test_data)}"
    )

    # ========================================================
    # TRAIN / VALIDATION SPLIT
    # ========================================================

    validation_split = int(
        len(development_data)
        * (1 - VALIDATION_PERCENT)
    )

    X_train = X_development.iloc[
        :validation_split
    ]

    y_train = y_development.iloc[
        :validation_split
    ]

    X_validation = X_development.iloc[
        validation_split:
    ]

    y_validation = y_development.iloc[
        validation_split:
    ]

    print()
    print(
        f"Training rows    : "
        f"{len(X_train)}"
    )

    print(
        f"Validation rows  : "
        f"{len(X_validation)}"
    )

    print()
    print("Training target distribution:")

    print(
        y_train.value_counts()
        .sort_index()
        .to_string()
    )

    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("=" * 80)
    print("TRAINING DAILY TRADE MODEL")
    print("=" * 80)

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    # ========================================================
    # VALIDATION PROBABILITIES
    # ========================================================

    validation_probabilities = (
        get_probability_columns(
            model,
            X_validation,
        )
    )

    # ========================================================
    # TEST DIFFERENT THRESHOLDS
    # ========================================================

    print()
    print("=" * 80)
    print("CONFIDENCE THRESHOLD VALIDATION")
    print("=" * 80)

    validation_results = []

    validation_start_index = (
        validation_split
    )

    for threshold in CONFIDENCE_THRESHOLDS:

        signals = generate_signals(
            validation_probabilities,
            threshold,
        )

        stats, _ = evaluate_signals(
            data,
            signals,
            validation_start_index,
        )

        validation_results.append(
            {
                "threshold": threshold,
                **stats,
            }
        )

        print(
            f"{threshold:.2f} | "
            f"{stats['trades']:4d} trades | "
            f"{stats['win_rate']:6.2f}% | "
            f"{stats['pnl']:+7.2f}% | "
            f"PF {stats['profit_factor']:.3f} | "
            f"DD {stats['max_drawdown']:+7.2f}%"
        )

    # ========================================================
    # SELECT THRESHOLD
    # ========================================================

    eligible = [
        row
        for row in validation_results
        if row["trades"]
        >= MIN_VALIDATION_TRADES
    ]

    if not eligible:

        raise RuntimeError(
            "No confidence threshold produced "
            "enough validation trades."
        )

    # Highest validation P&L.
    # If tied, prefer higher profit factor.
    selected = max(
        eligible,
        key=lambda row: (
            row["pnl"],
            row["profit_factor"],
        ),
    )

    selected_threshold = (
        selected["threshold"]
    )

    print()
    print(
        f"LOCKED CONFIDENCE THRESHOLD: "
        f"{selected_threshold:.2f}"
    )

    # ========================================================
    # FINAL TEST
    # ========================================================

    print()
    print("=" * 80)
    print("FINAL UNTOUCHED TEST")
    print("=" * 80)

    # IMPORTANT:
    # Retrain using ALL development data.
    # Final test remains untouched.
    final_model = create_model()

    final_model.fit(
        X_development,
        y_development,
    )

    test_probabilities = (
        get_probability_columns(
            final_model,
            X_test,
        )
    )

    test_signals = generate_signals(
        test_probabilities,
        selected_threshold,
    )

    final_test_start_index = (
        development_end
    )

    test_stats, test_trades = (
        evaluate_signals(
            data,
            test_signals,
            final_test_start_index,
        )
    )

    print()
    print(
        f"Threshold       : "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Trades          : "
        f"{test_stats['trades']}"
    )

    print(
        f"Wins            : "
        f"{test_stats['wins']}"
    )

    print(
        f"Losses          : "
        f"{test_stats['losses']}"
    )

    print(
        f"Win rate        : "
        f"{test_stats['win_rate']:.2f}%"
    )

    print(
        f"P&L             : "
        f"{test_stats['pnl']:+.2f}%"
    )

    print(
        f"Profit factor   : "
        f"{test_stats['profit_factor']:.3f}"
    )

    print(
        f"Max drawdown    : "
        f"{test_stats['max_drawdown']:+.2f}%"
    )

    # ========================================================
    # BUY / SELL BREAKDOWN
    # ========================================================

    test_trade_df = pd.DataFrame(
        test_trades
    )

    print()
    print("-" * 80)
    print("FINAL TEST DIRECTION BREAKDOWN")
    print("-" * 80)

    if test_trade_df.empty:

        print("No trades.")

    else:

        for signal_name in [
            "BUY",
            "SELL",
        ]:

            subset = test_trade_df[
                test_trade_df["signal"]
                == signal_name
            ]

            if subset.empty:
                continue

            direction_stats = (
                calculate_stats(
                    subset["return"]
                )
            )

            print(
                f"{signal_name:5s} | "
                f"{direction_stats['trades']:4d} trades | "
                f"{direction_stats['win_rate']:6.2f}% | "
                f"{direction_stats['pnl']:+7.2f}% | "
                f"PF {direction_stats['profit_factor']:.3f}"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output = test_data.copy()

    output["BUY_Probability"] = (
        test_probabilities["BUY"]
    )

    output["SELL_Probability"] = (
        test_probabilities["SELL"]
    )

    output["NO_TRADE_Probability"] = (
        test_probabilities["NO_TRADE"]
    )

    output["Signal"] = test_signals

    output["Signal_Name"] = output[
        "Signal"
    ].map(
        {
            0: "NO TRADE",
            1: "BUY",
            2: "SELL",
        }
    )

    result_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_daily_trade_model_test.csv"
    )

    output.to_csv(
        result_file
    )

    print()
    print(
        f"Test predictions saved to:"
    )

    print(result_file)

    # ========================================================
    # LATEST SIGNAL
    # ========================================================

    latest = data.iloc[-1:]

    latest_features = latest[
        FEATURE_COLUMNS
    ]

    latest_probabilities = (
        get_probability_columns(
            final_model,
            latest_features,
        )
    )

    latest_signals = generate_signals(
        latest_probabilities,
        selected_threshold,
    )

    latest_signal = int(
        latest_signals[0]
    )

    signal_names = {
        0: "NO TRADE",
        1: "BUY",
        2: "SELL",
    }

    print()
    print("=" * 80)
    print("LATEST DAILY HDFCBANK TRADE SIGNAL")
    print("=" * 80)

    print(
        f"Date             : "
        f"{latest.index[0].date()}"
    )

    print(
        f"Close            : "
        f"₹{float(latest['Close'].iloc[0]):.2f}"
    )

    print(
        f"BUY Probability  : "
        f"{latest_probabilities['BUY'][0] * 100:.2f}%"
    )

    print(
        f"SELL Probability : "
        f"{latest_probabilities['SELL'][0] * 100:.2f}%"
    )

    print(
        f"NO TRADE Prob.   : "
        f"{latest_probabilities['NO_TRADE'][0] * 100:.2f}%"
    )

    print(
        f"Threshold        : "
        f"{selected_threshold * 100:.2f}%"
    )

    print()
    print(
        f"FINAL SIGNAL     : "
        f"{signal_names[latest_signal]}"
    )

    print("=" * 80)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_model()