"""
Intraday BUY/SELL Direction Models

Trains two separate binary Random Forest models:

1. BUY model:
   Predicts whether a long trade reaches +0.30% before -0.20%.

2. SELL model:
   Predicts whether a short trade reaches -0.30% before +0.20%.

This avoids the severe class imbalance caused by treating NO TRADE
as a third training class.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "HDFCBANK.NS"

INTERVAL = "5m"
PERIOD = "1mo"

TARGET_PERCENT = 0.30
STOP_PERCENT = 0.20

HORIZON_BARS = 6

TRAIN_RATIO = 0.70

RANDOM_STATE = 42

MODEL_PATH = Path("data/models/intraday_direction_models.joblib")
PREDICTION_PATH = Path(
    "data/intraday/intraday_direction_test_predictions.csv"
)


# ============================================================
# DOWNLOAD DATA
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
        raise RuntimeError("No market data downloaded.")

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise RuntimeError(
            f"Missing required columns: {missing}"
        )

    data = data[required].copy()

    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# CREATE FEATURES
# ============================================================

def create_features(data):

    data = add_technical_indicators(data.copy())

    available_features = [
        column
        for column in INTRADAY_FEATURE_COLUMNS
        if column in data.columns
    ]

    if not available_features:
        raise RuntimeError("No usable technical features found.")

    data = data.dropna(
        subset=available_features
    ).copy()

    print(f"Usable rows: {len(data)}")

    return data, available_features


# ============================================================
# TRADE OUTCOME
# ============================================================

def get_trade_outcome(
    data,
    index,
    direction,
):
    """
    Entry = NEXT candle OPEN.

    BUY:
        target = +0.30%
        stop   = -0.20%

    SELL:
        target = -0.30%
        stop   = +0.20%

    If target and stop occur on the same candle,
    conservatively classify as failure.

    Returns:
        1 = successful trade
        0 = unsuccessful / no valid target
       -1 = insufficient future data
    """

    entry_index = index + 1

    if entry_index >= len(data):
        return -1

    entry_price = float(
        data.iloc[entry_index]["Open"]
    )

    if direction == "BUY":

        target_price = entry_price * (
            1 + TARGET_PERCENT / 100
        )

        stop_price = entry_price * (
            1 - STOP_PERCENT / 100
        )

    else:

        target_price = entry_price * (
            1 - TARGET_PERCENT / 100
        )

        stop_price = entry_price * (
            1 + STOP_PERCENT / 100
        )

    last_index = min(
        entry_index + HORIZON_BARS,
        len(data) - 1
    )

    for future_index in range(
        entry_index,
        last_index + 1
    ):

        high = float(
            data.iloc[future_index]["High"]
        )

        low = float(
            data.iloc[future_index]["Low"]
        )

        if direction == "BUY":

            target_hit = high >= target_price
            stop_hit = low <= stop_price

        else:

            target_hit = low <= target_price
            stop_hit = high >= stop_price

        # Conservative handling:
        # If both happen during same candle,
        # assume STOP happened first.
        if target_hit and stop_hit:
            return 0

        if target_hit:
            return 1

        if stop_hit:
            return 0

    return 0


# ============================================================
# BUILD TARGETS
# ============================================================

def build_targets(data):

    buy_targets = []
    sell_targets = []

    for i in range(len(data)):

        buy_result = get_trade_outcome(
            data,
            i,
            "BUY"
        )

        sell_result = get_trade_outcome(
            data,
            i,
            "SELL"
        )

        buy_targets.append(
            np.nan if buy_result == -1 else buy_result
        )

        sell_targets.append(
            np.nan if sell_result == -1 else sell_result
        )

    data["BUY_TARGET"] = buy_targets
    data["SELL_TARGET"] = sell_targets

    data = data.dropna(
        subset=[
            "BUY_TARGET",
            "SELL_TARGET"
        ]
    ).copy()

    data["BUY_TARGET"] = data[
        "BUY_TARGET"
    ].astype(int)

    data["SELL_TARGET"] = data[
        "SELL_TARGET"
    ].astype(int)

    return data


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model():

    data = download_data()

    data, feature_columns = create_features(
        data
    )

    data = build_targets(data)

    print("\n" + "=" * 70)
    print("INTRADAY BUY / SELL DIRECTION MODELS")
    print("=" * 70)

    print(f"Total rows : {len(data)}")

    split_index = int(
        len(data) * TRAIN_RATIO
    )

    train = data.iloc[
        :split_index
    ].copy()

    test = data.iloc[
        split_index:
    ].copy()

    print(f"Training rows : {len(train)}")
    print(f"Testing rows  : {len(test)}")

    # --------------------------------------------------------
    # TARGET DISTRIBUTION
    # --------------------------------------------------------

    print("\nBUY TARGET DISTRIBUTION")

    buy_counts = train[
        "BUY_TARGET"
    ].value_counts().sort_index()

    print(
        f"FAIL : {buy_counts.get(0, 0)}"
    )

    print(
        f"WIN  : {buy_counts.get(1, 0)}"
    )

    print("\nSELL TARGET DISTRIBUTION")

    sell_counts = train[
        "SELL_TARGET"
    ].value_counts().sort_index()

    print(
        f"FAIL : {sell_counts.get(0, 0)}"
    )

    print(
        f"WIN  : {sell_counts.get(1, 0)}"
    )

    X_train = train[
        feature_columns
    ]

    X_test = test[
        feature_columns
    ]

    y_buy_train = train[
        "BUY_TARGET"
    ]

    y_buy_test = test[
        "BUY_TARGET"
    ]

    y_sell_train = train[
        "SELL_TARGET"
    ]

    y_sell_test = test[
        "SELL_TARGET"
    ]

    # ========================================================
    # BUY MODEL
    # ========================================================

    print("\nTraining BUY model...")

    buy_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    buy_model.fit(
        X_train,
        y_buy_train
    )

    buy_probability = buy_model.predict_proba(
        X_test
    )[:, 1]

    buy_prediction = (
        buy_probability >= 0.50
    ).astype(int)

    print("\n" + "-" * 70)
    print("BUY MODEL TEST RESULTS")
    print("-" * 70)

    print(
        classification_report(
            y_buy_test,
            buy_prediction,
            zero_division=0
        )
    )

    print("BUY CONFUSION MATRIX")

    print(
        confusion_matrix(
            y_buy_test,
            buy_prediction
        )
    )

    # ========================================================
    # SELL MODEL
    # ========================================================

    print("\nTraining SELL model...")

    sell_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    sell_model.fit(
        X_train,
        y_sell_train
    )

    sell_probability = sell_model.predict_proba(
        X_test
    )[:, 1]

    sell_prediction = (
        sell_probability >= 0.50
    ).astype(int)

    print("\n" + "-" * 70)
    print("SELL MODEL TEST RESULTS")
    print("-" * 70)

    print(
        classification_report(
            y_sell_test,
            sell_prediction,
            zero_division=0
        )
    )

    print("SELL CONFUSION MATRIX")

    print(
        confusion_matrix(
            y_sell_test,
            sell_prediction
        )
    )

    # ========================================================
    # SAVE TEST PREDICTIONS
    # ========================================================

    predictions = test[
        [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ].copy()

    predictions["BUY_PROBABILITY"] = (
        buy_probability
    )

    predictions["SELL_PROBABILITY"] = (
        sell_probability
    )

    predictions["BUY_PREDICTION"] = (
        buy_prediction
    )

    predictions["SELL_PREDICTION"] = (
        sell_prediction
    )

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        PREDICTION_PATH
    )

    # ========================================================
    # SAVE MODELS
    # ========================================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_package = {
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "target_percent": TARGET_PERCENT,
        "stop_percent": STOP_PERCENT,
        "horizon_bars": HORIZON_BARS,
        "feature_columns": feature_columns,
        "buy_model": buy_model,
        "sell_model": sell_model,
    }

    joblib.dump(
        model_package,
        MODEL_PATH
    )

    print("\n" + "=" * 70)
    print("MODELS SAVED")
    print("=" * 70)

    print(
        f"Model file       : {MODEL_PATH}"
    )

    print(
        f"Predictions file : {PREDICTION_PATH}"
    )

    return model_package


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train_model()
    