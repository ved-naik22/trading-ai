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


TICKER = "HDFCBANK.NS"

TARGET_PCT = 0.0075
STOP_PCT = 0.005
HORIZON_BARS = 3


# Technical indicators + candle/price-action patterns
FEATURE_COLUMNS = (
    INTRADAY_FEATURE_COLUMNS
    + PATTERN_COLUMNS
)


def download_data():

    print(f"Downloading {TICKER}...")

    data = yf.download(
        TICKER,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError("No HDFCBANK data received.")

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
        c for c in required
        if c not in data.columns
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

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


def create_direction_target(data):

    """
    Three-class target.

    Entry:
        next candle OPEN

    BUY:
        +0.75% target reached before -0.50% stop

    SELL:
        -0.75% target reached before +0.50% stop

    NO TRADE:
        Neither target is reached within horizon,
        or both target and stop are touched in
        the same candle.

    Classes:
        0 = NO TRADE
        1 = BUY
        2 = SELL
    """

    df = data.copy()

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values

    targets = []

    n = len(df)

    for i in range(n):

        entry_index = i + 1

        if entry_index >= n:
            targets.append(np.nan)
            continue

        entry = opens[entry_index]

        buy_target = entry * (1 + TARGET_PCT)
        buy_stop = entry * (1 - STOP_PCT)

        sell_target = entry * (1 - TARGET_PCT)
        sell_stop = entry * (1 + STOP_PCT)

        result = 0

        for j in range(
            entry_index,
            min(
                entry_index + HORIZON_BARS,
                n,
            ),
        ):

            high = highs[j]
            low = lows[j]

            # BUY scenario
            buy_hit_target = high >= buy_target
            buy_hit_stop = low <= buy_stop

            # SELL scenario
            sell_hit_target = low <= sell_target
            sell_hit_stop = high >= sell_stop

            # ------------------------------------------------
            # Conservative same-candle treatment
            # ------------------------------------------------

            if (
                buy_hit_target
                and buy_hit_stop
            ):
                result = 0
                break

            if (
                sell_hit_target
                and sell_hit_stop
            ):
                result = 0
                break

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if buy_hit_target:
                result = 1
                break

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            if sell_hit_target:
                result = 2
                break

            # ------------------------------------------------
            # If stop is hit without target,
            # the opposite direction is not automatically
            # classified as a trade.
            # ------------------------------------------------

            if buy_hit_stop:
                result = 0
                break

            if sell_hit_stop:
                result = 0
                break

        targets.append(result)

    df["Target"] = targets

    return df


def prepare_dataset(data):

    df = build_features(data)

    df = create_direction_target(df)

    df = df.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    X = df[FEATURE_COLUMNS]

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


def print_training_distribution(y):

    print("\nTraining target distribution:")

    counts = y.value_counts().sort_index()

    names = {
        0: "NO TRADE",
        1: "BUY",
        2: "SELL",
    }

    for class_id, count in counts.items():

        name = names.get(
            class_id,
            str(class_id),
        )

        percentage = (
            count / len(y) * 100
        )

        print(
            f"{name:<10}: "
            f"{count:5d} "
            f"({percentage:6.2f}%)"
        )


def print_patterns(latest):

    patterns = get_pattern_summary(latest)

    print("\nCurrent candle patterns:")

    if patterns:

        for pattern in patterns:
            print(
                f"  - {pattern}"
            )

    else:

        print("  - None")


def run():

    print("=" * 65)
    print("HDFCBANK DIRECTION AI")
    print("BUY / SELL / NO TRADE")
    print("=" * 65)

    data = download_data()

    print(
        f"\nRaw rows: {len(data)}"
    )

    features = build_features(data)

    target_data = create_direction_target(
        features
    )

    train_data = target_data.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    ).copy()

    print(
        f"Training rows: {len(train_data)}"
    )

    if len(train_data) < 500:

        raise RuntimeError(
            "Not enough training data."
        )

    X_train = train_data[
        FEATURE_COLUMNS
    ]

    y_train = train_data[
        "Target"
    ].astype(int)

    print_training_distribution(
        y_train
    )

    model = train_model(
        X_train,
        y_train,
    )

    # Latest available candle
    latest = features.dropna(
        subset=FEATURE_COLUMNS
    ).iloc[-1]

    X_latest = pd.DataFrame(
        [latest[FEATURE_COLUMNS].values],
        columns=FEATURE_COLUMNS,
    )

    probabilities = model.predict_proba(
        X_latest
    )[0]

    probability_map = {
        int(cls): float(prob)
        for cls, prob in zip(
            model.classes_,
            probabilities,
        )
    }

    buy_probability = probability_map.get(
        1,
        0.0,
    )

    sell_probability = probability_map.get(
        2,
        0.0,
    )

    no_trade_probability = probability_map.get(
        0,
        0.0,
    )

    probabilities_all = {
        "BUY": buy_probability,
        "SELL": sell_probability,
        "NO TRADE": no_trade_probability,
    }

    signal = max(
        probabilities_all,
        key=probabilities_all.get,
    )

    confidence = probabilities_all[
        signal
    ]

    entry = float(
        latest["Close"]
    )

    signal_time = latest.name

    print_patterns(latest)

    print("\n" + "=" * 65)
    print("HDFCBANK AI SIGNAL")
    print("=" * 65)

    print(
        f"Signal Time       : {signal_time}"
    )

    print(
        f"Current Price     : ₹{entry:.2f}"
    )

    print()

    print(
        f"BUY Probability   : "
        f"{buy_probability:.2%}"
    )

    print(
        f"SELL Probability  : "
        f"{sell_probability:.2%}"
    )

    print(
        f"NO TRADE Prob.    : "
        f"{no_trade_probability:.2%}"
    )

    print()

    print(
        f"FINAL SIGNAL      : {signal}"
    )

    print(
        f"CONFIDENCE        : "
        f"{confidence:.2%}"
    )

    # --------------------------------------------------------
    # Risk levels
    # --------------------------------------------------------

    if signal == "BUY":

        stop_loss = (
            entry * (1 - STOP_PCT)
        )

        target = (
            entry * (1 + TARGET_PCT)
        )

        print(
            f"Entry             : ₹{entry:.2f}"
        )

        print(
            f"Stop Loss         : "
            f"₹{stop_loss:.2f}"
        )

        print(
            f"Target            : "
            f"₹{target:.2f}"
        )

        print(
            "\nF&O Direction     : BULLISH"
        )

        print(
            "Potential contract : HDFCBANK CE"
        )

    elif signal == "SELL":

        stop_loss = (
            entry * (1 + STOP_PCT)
        )

        target = (
            entry * (1 - TARGET_PCT)
        )

        print(
            f"Entry             : ₹{entry:.2f}"
        )

        print(
            f"Stop Loss         : "
            f"₹{stop_loss:.2f}"
        )

        print(
            f"Target            : "
            f"₹{target:.2f}"
        )

        print(
            "\nF&O Direction     : BEARISH"
        )

        print(
            "Potential contract : HDFCBANK PE"
        )

    else:

        print(
            "\nF&O Direction     : NONE"
        )

        print(
            "No option contract recommended."
        )

    print("=" * 65)


if __name__ == "__main__":
    run()