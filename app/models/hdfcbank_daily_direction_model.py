from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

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

TEST_PERCENT = 0.30

MIN_TRAIN_ROWS = 300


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
# DOWNLOAD DAILY DATA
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
# CREATE MUTUALLY EXCLUSIVE TARGET
# ============================================================

def create_target(data):

    """
    Target definition:

    BUY:
        +0.75% target is reached before
        -0.50% stop.

    SELL:
        -0.75% target is reached before
        +0.50% stop.

    NO TRADE:
        Neither direction reaches its target
        within the horizon.

    IMPORTANT:
    If both directional targets/stops become
    possible on the same candle, classify as
    NO TRADE because daily OHLC cannot tell
    us which happened first.
    """

    data = data.copy()

    targets = []

    for i in range(len(data)):

        # We enter at the NEXT day's open.
        entry_index = i + 1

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

        # ----------------------------------------------------
        # Look forward HORIZON_DAYS
        # ----------------------------------------------------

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

            # ------------------------------------------------
            # BUY direction
            # ------------------------------------------------

            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            # ------------------------------------------------
            # SELL direction
            # ------------------------------------------------

            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            # ------------------------------------------------
            # Ambiguous daily candle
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

    data = create_target(data)

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    X = data[FEATURE_COLUMNS].copy()

    y = data["Target"].astype(int)

    return data, X, y


# ============================================================
# PRINT CLASS DISTRIBUTION
# ============================================================

def print_distribution(y, title):

    print()
    print(title)
    print("-" * 50)

    labels = {
        0: "NO TRADE",
        1: "BUY",
        2: "SELL",
    }

    counts = y.value_counts()

    for value in [0, 1, 2]:

        count = int(
            counts.get(value, 0)
        )

        percentage = (
            count / len(y) * 100
            if len(y) > 0
            else 0
        )

        print(
            f"{labels[value]:10s}: "
            f"{count:5d} "
            f"({percentage:6.2f}%)"
        )


# ============================================================
# TRAIN MODEL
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
# MAIN MODEL
# ============================================================

def run_model():

    data = download_data()

    data, X, y = prepare_dataset(data)

    print()
    print("=" * 80)
    print("DAILY AI DATASET")
    print("=" * 80)

    print(
        f"Usable rows: {len(data)}"
    )

    if len(data) < MIN_TRAIN_ROWS:

        raise RuntimeError(
            "Not enough training data."
        )

    # ========================================================
    # CHRONOLOGICAL SPLIT
    # ========================================================

    split_index = int(
        len(data)
        * (1 - TEST_PERCENT)
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print(
        f"Training rows: {len(X_train)}"
    )

    print(
        f"Test rows    : {len(X_test)}"
    )

    print_distribution(
        y_train,
        "TRAINING TARGET DISTRIBUTION"
    )

    print_distribution(
        y_test,
        "TEST TARGET DISTRIBUTION"
    )

    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("=" * 80)
    print("TRAINING RANDOM FOREST")
    print("=" * 80)

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    # ========================================================
    # TEST
    # ========================================================

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    print()
    print("=" * 80)
    print("DAILY MODEL TEST RESULTS")
    print("=" * 80)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    print(
        f"Accuracy: {accuracy * 100:.2f}%"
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

    # ========================================================
    # PREDICTION DATAFRAME
    # ========================================================

    test = data.iloc[
        split_index:
    ].copy()

    test["Prediction"] = predictions

    probability_map = {
        int(cls): probabilities[:, index]
        for index, cls in enumerate(
            model.classes_
        )
    }

    test["NO_TRADE_Probability"] = (
        probability_map.get(
            0,
            np.zeros(len(test))
        )
    )

    test["BUY_Probability"] = (
        probability_map.get(
            1,
            np.zeros(len(test))
        )
    )

    test["SELL_Probability"] = (
        probability_map.get(
            2,
            np.zeros(len(test))
        )
    )

    # ========================================================
    # SIGNAL SUMMARY
    # ========================================================

    print()
    print("=" * 80)
    print("SIGNAL SUMMARY")
    print("=" * 80)

    prediction_counts = (
        test["Prediction"]
        .value_counts()
    )

    print(
        f"BUY signals     : "
        f"{prediction_counts.get(1, 0)}"
    )

    print(
        f"SELL signals    : "
        f"{prediction_counts.get(2, 0)}"
    )

    print(
        f"NO TRADE        : "
        f"{prediction_counts.get(0, 0)}"
    )

    # ========================================================
    # DIRECTIONAL SIGNAL QUALITY
    # ========================================================

    for prediction_value, label in [
        (1, "BUY"),
        (2, "SELL"),
    ]:

        actual_direction = (
            test["Target"]
            == prediction_value
        )

        predicted_direction = (
            test["Prediction"]
            == prediction_value
        )

        selected = test[
            predicted_direction
        ]

        if len(selected) == 0:
            continue

        correct = (
            selected["Target"]
            == prediction_value
        ).sum()

        precision = (
            correct
            / len(selected)
            * 100
        )

        print()
        print(
            f"{label} signal precision: "
            f"{precision:.2f}%"
        )

        print(
            f"{label} signals: "
            f"{len(selected)}"
        )

    # ========================================================
    # SAVE TEST RESULTS
    # ========================================================

    result_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_daily_ai_predictions.csv"
    )

    test.to_csv(
        result_file
    )

    print()
    print(
        f"Predictions saved to:"
    )

    print(result_file)

    # ========================================================
    # LATEST SIGNAL
    # ========================================================

    latest = data.iloc[-1:]

    latest_features = latest[
        FEATURE_COLUMNS
    ]

    latest_prediction = model.predict(
        latest_features
    )[0]

    latest_probabilities = (
        model.predict_proba(
            latest_features
        )[0]
    )

    latest_probability_map = {
        int(cls): float(prob)
        for cls, prob in zip(
            model.classes_,
            latest_probabilities,
        )
    }

    signal_names = {
        0: "NO TRADE",
        1: "BUY",
        2: "SELL",
    }

    signal = signal_names[
        int(latest_prediction)
    ]

    print()
    print("=" * 80)
    print("LATEST DAILY HDFCBANK AI SIGNAL")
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
        f"{latest_probability_map.get(1, 0) * 100:.2f}%"
    )

    print(
        f"SELL Probability : "
        f"{latest_probability_map.get(2, 0) * 100:.2f}%"
    )

    print(
        f"NO TRADE Prob.   : "
        f"{latest_probability_map.get(0, 0) * 100:.2f}%"
    )

    print()
    print(
        f"FINAL SIGNAL     : {signal}"
    )

    print("=" * 80)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    run_model()