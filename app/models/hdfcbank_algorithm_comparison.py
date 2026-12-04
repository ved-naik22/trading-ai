from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "HDFCBANK.NS"

TARGET_PCT = 0.75
STOP_PCT = 0.50
HORIZON_DAYS = 2

DEVELOPMENT_PERCENT = 0.70

# Minimum probability required before taking a trade.
CONFIDENCE_THRESHOLD = 0.40

RANDOM_STATE = 42


# ============================================================
# DATA
# ============================================================

def download_data():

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
            "No HDFCBANK data returned."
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

    data = data[required].copy()

    data.index = pd.to_datetime(data.index)
    data.sort_index(inplace=True)

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# TARGET CREATION
# ============================================================

def create_target(
    data,
    target_pct,
    stop_pct,
    horizon_days,
):

    data = data.copy()

    targets = []

    for i in range(len(data)):

        entry_index = i + 1

        if (
            entry_index >= len(data)
            or entry_index + horizon_days > len(data)
        ):
            targets.append(np.nan)
            continue

        entry = float(
            data.iloc[entry_index]["Open"]
        )

        buy_target = entry * (
            1 + target_pct / 100
        )

        buy_stop = entry * (
            1 - stop_pct / 100
        )

        sell_target = entry * (
            1 - target_pct / 100
        )

        sell_stop = entry * (
            1 + stop_pct / 100
        )

        buy_hit = False
        sell_hit = False

        buy_result = None
        sell_result = None

        for j in range(
            entry_index,
            entry_index + horizon_days,
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            # BUY path
            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            if (
                buy_target_hit
                and buy_stop_hit
            ):
                buy_result = "AMBIGUOUS"

            elif buy_target_hit:
                buy_result = "BUY"

            elif buy_stop_hit:
                buy_result = "FAIL"

            # SELL path
            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            if (
                sell_target_hit
                and sell_stop_hit
            ):
                sell_result = "AMBIGUOUS"

            elif sell_target_hit:
                sell_result = "SELL"

            elif sell_stop_hit:
                sell_result = "FAIL"

            # Once one side resolves, stop.
            if (
                buy_result is not None
                or sell_result is not None
            ):
                break

        # Conservative classification.
        #
        # If BUY target succeeds and SELL does not,
        # label BUY.
        #
        # If SELL target succeeds and BUY does not,
        # label SELL.
        #
        # Everything else = NO TRADE.

        if buy_result == "BUY":
            targets.append(1)

        elif sell_result == "SELL":
            targets.append(2)

        else:
            targets.append(0)

    data["Target"] = targets

    return data


# ============================================================
# FEATURES
# ============================================================

def prepare_dataset(data):

    data = add_technical_indicators(
        data.copy()
    )

    feature_columns = [
        column
        for column in INTRADAY_FEATURE_COLUMNS
        if column in data.columns
    ]

    required_columns = (
        feature_columns
        + ["Target"]
    )

    data = data.dropna(
        subset=required_columns
    ).copy()

    # Remove rows where target cannot be known.
    data = data[
        data["Target"].notna()
    ].copy()

    data["Target"] = (
        data["Target"]
        .astype(int)
    )

    return data, feature_columns


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    data,
    signal_index,
    signal,
):

    entry_index = signal_index + 1

    if (
        entry_index >= len(data)
        or entry_index + HORIZON_DAYS > len(data)
    ):
        return None

    entry = float(
        data.iloc[entry_index]["Open"]
    )

    if signal == 1:

        target = entry * (
            1 + TARGET_PCT / 100
        )

        stop = entry * (
            1 - STOP_PCT / 100
        )

    elif signal == 2:

        target = entry * (
            1 - TARGET_PCT / 100
        )

        stop = entry * (
            1 + STOP_PCT / 100
        )

    else:

        return None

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

        # BUY
        if signal == 1:

            target_hit = (
                high >= target
            )

            stop_hit = (
                low <= stop
            )

            # Conservative:
            # if both happen on same candle,
            # assume stop happened first.
            if (
                target_hit
                and stop_hit
            ):
                return -STOP_PCT

            if stop_hit:
                return -STOP_PCT

            if target_hit:
                return TARGET_PCT

        # SELL
        elif signal == 2:

            target_hit = (
                low <= target
            )

            stop_hit = (
                high >= stop
            )

            if (
                target_hit
                and stop_hit
            ):
                return -STOP_PCT

            if stop_hit:
                return -STOP_PCT

            if target_hit:
                return TARGET_PCT

    # TIME EXIT
    final_close = float(
        data.iloc[
            entry_index + HORIZON_DAYS - 1
        ]["Close"]
    )

    if signal == 1:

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
# MODEL FACTORIES
# ============================================================

def build_models():

    models = {

        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),

        "Logistic Regression": Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=8,
            random_state=RANDOM_STATE,
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            random_state=RANDOM_STATE,
        ),
    }

    return models


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    name,
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    test_data,
):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    classes = list(
        model.classes_
    )

    # --------------------------------------------------------
    # CLASSIFICATION METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print()
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                "NO TRADE",
                "BUY",
                "SELL",
            ],
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # CONFIDENCE FILTER
    # --------------------------------------------------------

    trade_predictions = []

    for prediction, probability in zip(
        predictions,
        probabilities,
    ):

        confidence = float(
            np.max(probability)
        )

        if (
            prediction == 0
            or confidence
            < CONFIDENCE_THRESHOLD
        ):
            trade_predictions.append(0)

        else:
            trade_predictions.append(
                int(prediction)
            )

    # --------------------------------------------------------
    # TRADING SIMULATION
    # --------------------------------------------------------

    returns = []

    trade_signals = []

    buy_count = 0
    sell_count = 0

    for local_i, signal in enumerate(
        trade_predictions
    ):

        if signal == 0:
            continue

        global_index = (
            test_data.index[
                local_i
            ]
        )

        # Find original row.
        original_position = (
            full_data.index.get_loc(
                global_index
            )
        )

        result = simulate_trade(
            full_data,
            original_position,
            signal,
        )

        if result is None:
            continue

        returns.append(
            result
        )

        trade_signals.append(
            signal
        )

        if signal == 1:
            buy_count += 1

        elif signal == 2:
            sell_count += 1

    # --------------------------------------------------------
    # TRADING STATISTICS
    # --------------------------------------------------------

    returns_series = pd.Series(
        returns,
        dtype=float,
    )

    if len(returns_series) == 0:

        trades = 0
        win_rate = 0
        pnl = 0
        pf = 0
        max_dd = 0

    else:

        wins = returns_series[
            returns_series > 0
        ]

        losses = returns_series[
            returns_series < 0
        ]

        trades = len(
            returns_series
        )

        win_rate = (
            len(wins)
            / trades
            * 100
        )

        pnl = (
            returns_series.sum()
        )

        gross_profit = (
            wins.sum()
        )

        gross_loss = abs(
            losses.sum()
        )

        if gross_loss > 0:
            pf = (
                gross_profit
                / gross_loss
            )
        else:
            pf = float("inf")

        equity = (
            returns_series.cumsum()
        )

        peak = (
            equity.cummax()
        )

        drawdown = (
            equity - peak
        )

        max_dd = drawdown.min()

    print(
        "TRADING RESULTS"
    )

    print(
        f"Trades       : {trades}"
    )

    print(
        f"BUY trades   : {buy_count}"
    )

    print(
        f"SELL trades  : {sell_count}"
    )

    print(
        f"Win rate     : {win_rate:.2f}%"
    )

    print(
        f"P&L          : {pnl:+.2f}%"
    )

    print(
        f"Profit factor: {pf:.3f}"
    )

    print(
        f"Max drawdown : {max_dd:+.2f}%"
    )

    return {
        "Algorithm": name,
        "Accuracy": accuracy,
        "Trades": trades,
        "BUY": buy_count,
        "SELL": sell_count,
        "WinRate": win_rate,
        "PnL": pnl,
        "PF": pf,
        "MaxDD": max_dd,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    global full_data

    print()
    print("=" * 80)
    print("HDFCBANK ML ALGORITHM COMPARISON")
    print("=" * 80)

    print()
    print(
        f"Target       : +{TARGET_PCT:.2f}%"
    )

    print(
        f"Stop         : -{STOP_PCT:.2f}%"
    )

    print(
        f"Horizon      : {HORIZON_DAYS} days"
    )

    print(
        f"Threshold    : {CONFIDENCE_THRESHOLD:.2f}"
    )

    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    full_data = download_data()

    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    full_data = create_target(
        full_data,
        TARGET_PCT,
        STOP_PCT,
        HORIZON_DAYS,
    )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    dataset, feature_columns = (
        prepare_dataset(
            full_data
        )
    )

    print()
    print(
        f"Usable rows: {len(dataset)}"
    )

    print()
    print(
        "Features:"
    )

    for feature in feature_columns:
        print(
            f"  - {feature}"
        )

    print()
    print(
        "TARGET DISTRIBUTION"
    )

    distribution = (
        dataset["Target"]
        .value_counts()
        .sort_index()
    )

    print(
        f"NO TRADE : "
        f"{distribution.get(0, 0)}"
    )

    print(
        f"BUY      : "
        f"{distribution.get(1, 0)}"
    )

    print(
        f"SELL     : "
        f"{distribution.get(2, 0)}"
    )

    # --------------------------------------------------------
    # CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    split_index = int(
        len(dataset)
        * DEVELOPMENT_PERCENT
    )

    train = dataset.iloc[
        :split_index
    ].copy()

    test = dataset.iloc[
        split_index:
    ].copy()

    X_train = train[
        feature_columns
    ]

    y_train = train[
        "Target"
    ]

    X_test = test[
        feature_columns
    ]

    y_test = test[
        "Target"
    ]

    print()
    print("=" * 80)
    print("CHRONOLOGICAL SPLIT")
    print("=" * 80)

    print(
        f"Training rows : {len(train)}"
    )

    print(
        f"Test rows     : {len(test)}"
    )

    print(
        f"Train start   : {train.index[0]}"
    )

    print(
        f"Train end     : {train.index[-1]}"
    )

    print(
        f"Test start    : {test.index[0]}"
    )

    print(
        f"Test end      : {test.index[-1]}"
    )

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    models = build_models()

    results = []

    for name, model in models.items():

        result = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            test,
        )

        results.append(
            result
        )

    # --------------------------------------------------------
    # FINAL COMPARISON
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 80)
    print("FINAL ALGORITHM COMPARISON")
    print("=" * 80)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Accuracy":
                    "{:.4f}".format,
                "WinRate":
                    "{:.2f}".format,
                "PnL":
                    "{:+.2f}".format,
                "PF":
                    "{:.3f}".format,
                "MaxDD":
                    "{:+.2f}".format,
            },
        )
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_algorithm_comparison.csv"
    )

    results_df.to_csv(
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
        "IMPORTANT:"
    )
    print(
        "These are research/backtest results."
    )
    print(
        "No live orders are placed."
    )
    print("=" * 80)


if __name__ == "__main__":
    main()