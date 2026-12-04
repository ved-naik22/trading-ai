from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIG
# ============================================================

SYMBOL = "HDFCBANK.NS"

INTERVAL = "5m"
PERIOD = "1mo"

# Intraday target
TARGET_PCT = 0.30
STOP_PCT = 0.20

# 6 x 5-minute candles = 30 minutes
HORIZON_BARS = 6

TRAIN_RATIO = 0.70

# Initial threshold only.
# Confidence testing can later determine a better threshold.
CONFIDENCE_THRESHOLD = 0.50


MODEL_DIR = Path("data/models")
DATA_DIR = Path("data/intraday")

MODEL_FILE = MODEL_DIR / "intraday_rf.joblib"
TEST_FILE = DATA_DIR / "intraday_test_predictions.csv"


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
# DOWNLOAD
# ============================================================

def download_data():

    print(f"Downloading {SYMBOL}...")
    print(f"Interval : {INTERVAL}")
    print(f"Period   : {PERIOD}")

    data = yf.download(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError("No market data downloaded.")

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

    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# TARGET
# ============================================================

def create_target(data):

    data = data.copy()

    targets = []

    for i in range(len(data)):

        # Need enough future candles
        if i + HORIZON_BARS >= len(data):

            targets.append(np.nan)
            continue

        # Entry is next candle OPEN
        entry = float(
            data["Open"].iloc[i + 1]
        )

        buy_target = (
            entry * (1 + TARGET_PCT / 100)
        )

        buy_stop = (
            entry * (1 - STOP_PCT / 100)
        )

        sell_target = (
            entry * (1 - TARGET_PCT / 100)
        )

        sell_stop = (
            entry * (1 + STOP_PCT / 100)
        )

        result = 0

        for j in range(
            i + 1,
            i + 1 + HORIZON_BARS
        ):

            high = float(
                data["High"].iloc[j]
            )

            low = float(
                data["Low"].iloc[j]
            )

            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            # Ambiguous candle
            if (
                (
                    buy_target_hit
                    and buy_stop_hit
                )
                or
                (
                    sell_target_hit
                    and sell_stop_hit
                )
                or
                (
                    buy_target_hit
                    and sell_target_hit
                )
            ):

                result = 0
                break

            # BUY target hit first
            if buy_target_hit:

                result = 1
                break

            # SELL target hit first
            if sell_target_hit:

                result = 2
                break

            # Stop hit without target
            if (
                buy_stop_hit
                or sell_stop_hit
            ):

                result = 0
                break

        targets.append(result)

    data["Target"] = targets

    return data


# ============================================================
# DATASET
# ============================================================

def prepare_dataset(data):

    data = add_technical_indicators(data)

    data = create_target(data)

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    data["Target"] = (
        data["Target"]
        .astype(int)
    )

    return data


# ============================================================
# TRAIN
# ============================================================

def train_model(data):

    X = data[FEATURE_COLUMNS]
    y = data["Target"]

    split = int(
        len(data) * TRAIN_RATIO
    )

    X_train = X.iloc[:split]
    y_train = y.iloc[:split]

    X_test = X.iloc[split:]
    y_test = y.iloc[split:]

    print()
    print("=" * 70)
    print("INTRADAY TARGET MODEL")
    print("=" * 70)

    print(
        f"Total rows    : {len(data)}"
    )

    print(
        f"Training rows : {len(X_train)}"
    )

    print(
        f"Testing rows  : {len(X_test)}"
    )

    print()
    print("TRAINING TARGET DISTRIBUTION")

    labels = {
        0: "NO TRADE",
        1: "BUY",
        2: "SELL",
    }

    counts = (
        y_train
        .value_counts()
        .sort_index()
    )

    for value in [0, 1, 2]:

        count = int(
            counts.get(value, 0)
        )

        percentage = (
            count
            / len(y_train)
            * 100
        )

        print(
            f"{labels[value]:10s}: "
            f"{count:5d} "
            f"({percentage:6.2f}%)"
        )

    # ========================================================
    # MODEL
    # ========================================================

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )

    print()
    print("Training Random Forest...")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    probabilities = (
        model.predict_proba(X_test)
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print("=" * 70)
    print("MODEL TEST RESULTS")
    print("=" * 70)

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

    print("CONFUSION MATRIX")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2],
        )
    )

    # ========================================================
    # PROBABILITIES
    # ========================================================

    class_map = {
        int(class_value): index
        for index, class_value
        in enumerate(model.classes_)
    }

    def get_probability(class_value):

        if class_value not in class_map:

            return np.zeros(
                len(probabilities)
            )

        return probabilities[
            :,
            class_map[class_value]
        ]

    result = data.iloc[
        split:
    ].copy()

    result["Predicted"] = predictions

    result["Prob_NoTrade"] = (
        get_probability(0)
    )

    result["Prob_Buy"] = (
        get_probability(1)
    )

    result["Prob_Sell"] = (
        get_probability(2)
    )

    result["Confidence"] = result[
        [
            "Prob_NoTrade",
            "Prob_Buy",
            "Prob_Sell",
        ]
    ].max(axis=1)

    result["Signal"] = "NO TRADE"

    buy_condition = (
        (result["Predicted"] == 1)
        &
        (
            result["Prob_Buy"]
            >= CONFIDENCE_THRESHOLD
        )
    )

    sell_condition = (
        (result["Predicted"] == 2)
        &
        (
            result["Prob_Sell"]
            >= CONFIDENCE_THRESHOLD
        )
    )

    result.loc[
        buy_condition,
        "Signal"
    ] = "BUY"

    result.loc[
        sell_condition,
        "Signal"
    ] = "SELL"

    # ========================================================
    # SAVE
    # ========================================================

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = {
        "model": model,
        "features": FEATURE_COLUMNS,
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "target_pct": TARGET_PCT,
        "stop_pct": STOP_PCT,
        "horizon_bars": HORIZON_BARS,
        "confidence_threshold":
            CONFIDENCE_THRESHOLD,
    }

    joblib.dump(
        artifact,
        MODEL_FILE
    )

    result.to_csv(
        TEST_FILE
    )

    print()
    print(
        f"Model saved : {MODEL_FILE}"
    )

    print(
        f"Test saved  : {TEST_FILE}"
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    data = download_data()

    data = prepare_dataset(
        data
    )

    print()
    print(
        f"Usable rows: {len(data)}"
    )

    if len(data) < 500:

        raise RuntimeError(
            "Too little data for this experiment."
        )

    train_model(data)


if __name__ == "__main__":
    main()