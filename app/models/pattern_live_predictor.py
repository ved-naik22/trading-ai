import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS
from app.models.candle_patterns import (
    add_candlestick_patterns,
    PATTERN_COLUMNS,
    get_pattern_summary,
)


SYMBOLS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}


# Locked thresholds from the current model
THRESHOLDS = {
    "HDFCBANK": 0.55,
    "ICICIBANK": 0.65,
    "SBIN": 0.70,
    "RELIANCE": 0.50,
    "INFY": 0.60,
    "TCS": 0.50,
}


TARGET_PCT = 0.0075
STOP_PCT = 0.005
HORIZON_BARS = 3


MODEL_FEATURES = (
    INTRADAY_FEATURE_COLUMNS
    + PATTERN_COLUMNS
)


def download_data(ticker):
    print(f"\nDownloading {ticker}...")

    data = yf.download(
        ticker,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError(f"No data received for {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns: {missing}"
        )

    data = data.dropna(subset=required)

    return data


def build_features(data):
    df = add_technical_indicators(data)

    df = add_candlestick_patterns(df)

    df = df.replace([np.inf, -np.inf], np.nan)

    return df


def create_target(data):
    """
    SELL target:

    Entry:
        next candle OPEN

    Target:
        -0.75%

    Stop:
        +0.50%

    Horizon:
        next 3 candles

    Conservative treatment:
        if both target and stop are reached inside
        the same candle, count STOP first.
    """

    df = data.copy()

    targets = []

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values

    n = len(df)

    for i in range(n):
        entry_index = i + 1

        if entry_index >= n:
            targets.append(np.nan)
            continue

        entry = opens[entry_index]

        target_price = entry * (1 - TARGET_PCT)
        stop_price = entry * (1 + STOP_PCT)

        result = 0

        for j in range(
            entry_index,
            min(entry_index + HORIZON_BARS, n),
        ):
            high = highs[j]
            low = lows[j]

            hit_target = low <= target_price
            hit_stop = high >= stop_price

            if hit_target and hit_stop:
                result = 0
                break

            if hit_stop:
                result = 0
                break

            if hit_target:
                result = 1
                break

        targets.append(result)

    df["Target"] = targets

    return df


def prepare_dataset(data):
    df = build_features(data)

    df = create_target(df)

    columns = MODEL_FEATURES + ["Target"]

    df = df.dropna(subset=columns)

    X = df[MODEL_FEATURES]
    y = df["Target"].astype(int)

    return df, X, y


def train_model(X, y):

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )

    model.fit(X, y)

    return model


def print_patterns(df):

    latest = df.iloc[-1]

    patterns = get_pattern_summary(latest)

    print("\nDetected patterns:")

    if patterns:
        for pattern in patterns:
            print(f"  - {pattern}")
    else:
        print("  - None")


def run_prediction(symbol_name):

    ticker = SYMBOLS[symbol_name]

    raw = download_data(ticker)

    print(f"Raw rows: {len(raw)}")

    features = build_features(raw)

    target_data = create_target(features)

    train_data = target_data.dropna(
        subset=MODEL_FEATURES + ["Target"]
    ).copy()

    if len(train_data) < 500:
        raise RuntimeError(
            f"Not enough training rows: {len(train_data)}"
        )

    latest = features.dropna(
        subset=MODEL_FEATURES
    ).iloc[-1]

    X_train = train_data[MODEL_FEATURES]
    y_train = train_data["Target"].astype(int)

    model = train_model(
        X_train,
        y_train,
    )

    X_latest = pd.DataFrame(
        [latest[MODEL_FEATURES].values],
        columns=MODEL_FEATURES,
    )

    probability = model.predict_proba(
        X_latest
    )[0]

    class_to_probability = {
        cls: prob
        for cls, prob in zip(
            model.classes_,
            probability,
        )
    }

    sell_probability = class_to_probability.get(
        1,
        0.0,
    )

    threshold = THRESHOLDS[symbol_name]

    entry = float(latest["Close"])

    signal_time = latest.name

    print_patterns(features)

    print("\n" + "=" * 60)
    print("TRADING AI V2 — PATTERN MODEL")
    print("=" * 60)

    print(f"Stock       : {symbol_name}")
    print(f"Ticker      : {ticker}")
    print(f"Signal Time : {signal_time}")

    if sell_probability >= threshold:

        stop_loss = entry * (1 + STOP_PCT)
        target = entry * (1 - TARGET_PCT)

        print("Signal      : SELL")
        print(
            f"Confidence  : {sell_probability:.2%}"
        )
        print(
            f"Threshold   : {threshold:.2%}"
        )
        print(
            f"Entry       : ₹{entry:.2f}"
        )
        print(
            f"Stop Loss   : ₹{stop_loss:.2f}"
        )
        print(
            f"Target      : ₹{target:.2f}"
        )

        print(
            f"Reason      : SELL probability "
            f"{sell_probability:.2%} >= "
            f"threshold {threshold:.2%}."
        )

    else:

        print("Signal      : NO TRADE")
        print(
            f"SELL Prob.  : {sell_probability:.2%}"
        )
        print(
            f"Threshold   : {threshold:.2%}"
        )

        print(
            "Reason      : SELL probability did not "
            "reach the required threshold."
        )

    print("=" * 60)


def main():

    print("=" * 60)
    print("TRADING AI V2")
    print("Technical Indicators + Candlestick Patterns")
    print("=" * 60)

    print("\nAvailable stocks:")

    for symbol in SYMBOLS:
        print(f"  - {symbol}")

    symbol = input(
        "\nEnter stock name: "
    ).strip().upper()

    if symbol not in SYMBOLS:
        print(
            f"Unknown stock: {symbol}"
        )
        return

    run_prediction(symbol)


if __name__ == "__main__":
    main()