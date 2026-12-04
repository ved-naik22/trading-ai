from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOLS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


# Locked confidence thresholds from validation
CONFIDENCE_THRESHOLDS = {
    "HDFCBANK": 0.55,
    "ICICIBANK": 0.65,
    "SBIN": 0.70,
    "RELIANCE": 0.50,
    "INFY": 0.60,
    "TCS": 0.50,
}


TARGET_PCT = 0.0075       # 0.75%
STOP_PCT = 0.0050         # 0.50%
HORIZON_BARS = 3          # 3 hourly candles


# Random Forest configuration
N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8
RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# RESULT
# ============================================================

@dataclass
class LiveSignal:
    symbol: str
    ticker: str
    signal: str

    confidence: float
    threshold: float

    signal_time: object
    entry_price: float
    stop_loss: float
    target: float

    latest_close: float

    reason: str


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data(ticker: str) -> pd.DataFrame:

    print(f"Downloading {ticker}...")

    data = yf.download(
        ticker,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Handle yfinance MultiIndex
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
        raise ValueError(
            f"{ticker}: missing columns: {missing}"
        )

    data = data[required].copy()

    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# CREATE TRAINING TARGET
# ============================================================

def create_training_dataset(
    data: pd.DataFrame,
) -> pd.DataFrame:

    data = add_technical_indicators(data).copy()

    labels = []

    for i in range(len(data)):

        # Need future candles to calculate training target
        if i + HORIZON_BARS >= len(data):
            labels.append(np.nan)
            continue

        # Backtest enters at next candle OPEN
        entry = float(
            data["Open"].iloc[i + 1]
        )

        target_price = (
            entry * (1.0 - TARGET_PCT)
        )

        stop_price = (
            entry * (1.0 + STOP_PCT)
        )

        # Default = NO TRADE
        label = 0

        for j in range(
            i + 1,
            i + 1 + HORIZON_BARS,
        ):

            high = float(
                data["High"].iloc[j]
            )

            low = float(
                data["Low"].iloc[j]
            )

            hit_target = (
                low <= target_price
            )

            hit_stop = (
                high >= stop_price
            )

            # Same conservative assumption
            # used in walk-forward testing
            if hit_target and hit_stop:
                label = 1
                break

            if hit_target:
                label = 1
                break

            if hit_stop:
                label = 0
                break

        labels.append(label)

    data["Target"] = labels

    data = data.dropna(
        subset=INTRADAY_FEATURE_COLUMNS + ["Target"]
    ).copy()

    return data


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


# ============================================================
# PREPARE LATEST CANDLE
# ============================================================

def prepare_latest_features(
    raw_data: pd.DataFrame,
) -> pd.DataFrame:

    data = add_technical_indicators(
        raw_data.copy()
    )

    data = data.dropna(
        subset=INTRADAY_FEATURE_COLUMNS
    ).copy()

    if data.empty:
        raise ValueError(
            "No usable feature rows available."
        )

    return data


# ============================================================
# PREDICT ONE STOCK
# ============================================================

def predict_stock(
    name: str,
    ticker: str,
) -> LiveSignal:

    print()
    print("=" * 70)
    print(f"ANALYZING {name}")
    print("=" * 70)

    # --------------------------------------------------------
    # Download
    # --------------------------------------------------------

    raw_data = download_data(ticker)

    # --------------------------------------------------------
    # Training dataset
    # --------------------------------------------------------

    training_data = create_training_dataset(
        raw_data
    )

    if len(training_data) < 500:
        raise ValueError(
            f"{name}: insufficient training rows: "
            f"{len(training_data)}"
        )

    print(
        f"Training rows: {len(training_data)}"
    )

    # --------------------------------------------------------
    # Latest feature data
    # --------------------------------------------------------

    feature_data = prepare_latest_features(
        raw_data
    )

    latest_row = feature_data.iloc[-1]

    latest_features = (
        feature_data[
            INTRADAY_FEATURE_COLUMNS
        ]
        .iloc[-1:]
    )

    latest_close = float(
        latest_row["Close"]
    )

    signal_time = feature_data.index[-1]

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    X_train = training_data[
        INTRADAY_FEATURE_COLUMNS
    ]

    y_train = training_data[
        "Target"
    ].astype(int)

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # Predict SELL probability
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        latest_features
    )

    classes = list(
        model.classes_
    )

    if 1 in classes:

        sell_index = classes.index(1)

        sell_probability = float(
            probabilities[0][sell_index]
        )

    else:

        sell_probability = 0.0

    # --------------------------------------------------------
    # Locked threshold
    # --------------------------------------------------------

    threshold = CONFIDENCE_THRESHOLDS[
        name
    ]

    # --------------------------------------------------------
    # Signal
    # --------------------------------------------------------

    if sell_probability >= threshold:

        signal = "SELL"

        # For live/paper use we use the
        # latest available candle close
        # as the reference entry.
        entry_price = latest_close

        stop_loss = (
            entry_price
            * (1.0 + STOP_PCT)
        )

        target = (
            entry_price
            * (1.0 - TARGET_PCT)
        )

        reason = (
            f"SELL probability "
            f"{sell_probability:.2%} "
            f">= locked threshold "
            f"{threshold:.2%}."
        )

    else:

        signal = "NO TRADE"

        entry_price = latest_close

        stop_loss = (
            entry_price
            * (1.0 + STOP_PCT)
        )

        target = (
            entry_price
            * (1.0 - TARGET_PCT)
        )

        reason = (
            f"SELL probability "
            f"{sell_probability:.2%} "
            f"is below locked threshold "
            f"{threshold:.2%}."
        )

    result = LiveSignal(
        symbol=name,
        ticker=ticker,
        signal=signal,

        confidence=sell_probability,
        threshold=threshold,

        signal_time=signal_time,

        entry_price=entry_price,
        stop_loss=stop_loss,
        target=target,

        latest_close=latest_close,

        reason=reason,
    )

    return result


# ============================================================
# PRINT SIGNAL
# ============================================================

def print_signal(
    result: LiveSignal,
):

    print()
    print("=" * 70)
    print("TRADING AI SIGNAL")
    print("=" * 70)

    print(
        f"Stock       : {result.symbol}"
    )

    print(
        f"Ticker      : {result.ticker}"
    )

    print(
        f"Signal Time : {result.signal_time}"
    )

    print(
        f"Signal      : {result.signal}"
    )

    print(
        f"Confidence  : "
        f"{result.confidence:.2%}"
    )

    print(
        f"Threshold   : "
        f"{result.threshold:.2%}"
    )

    print(
        f"Entry       : "
        f"₹{result.entry_price:.2f}"
    )

    print(
        f"Stop Loss   : "
        f"₹{result.stop_loss:.2f}"
    )

    print(
        f"Target      : "
        f"₹{result.target:.2f}"
    )

    print(
        f"Reason      : "
        f"{result.reason}"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("TRADING AI - LIVE PAPER SIGNAL")
    print("=" * 70)

    print()
    print("Strategy : SELL only")
    print("Timeframe: 1 hour")
    print("Target   : 0.75%")
    print("Stop     : 0.50%")
    print("Horizon  : 3 hours")
    print()
    print(
        "IMPORTANT: Signals are informational only."
    )
    print(
        "No automatic orders are placed."
    )

    print()

    # --------------------------------------------------------
    # Ask user for stock
    # --------------------------------------------------------

    print("Available stocks:")

    for name in SYMBOLS:
        print(f"  - {name}")

    print()

    choice = input(
        "Enter stock name: "
    ).strip().upper()

    if choice not in SYMBOLS:

        print()
        print(
            f"Unknown stock: {choice}"
        )

        print(
            "Please choose one of:"
        )

        print(
            ", ".join(SYMBOLS.keys())
        )

        return

    ticker = SYMBOLS[choice]

    # --------------------------------------------------------
    # Analyze
    # --------------------------------------------------------

    try:

        result = predict_stock(
            choice,
            ticker,
        )

        print_signal(result)

    except Exception as exc:

        print()
        print("=" * 70)
        print("ERROR")
        print("=" * 70)

        print(exc)


if __name__ == "__main__":
    main()