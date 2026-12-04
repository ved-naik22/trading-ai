import os
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# LOCKED D3 CONFIGURATION
# ============================================================

SYMBOLS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "TCS.NS",
]

TARGET_PCT = 0.40
STOP_PCT = 0.20
HORIZON_BARS = 6

# Frozen threshold procedure from the validation stage.
# Stock-specific thresholds discovered in the holdout audit.
# These are NOT being re-optimized now.
THRESHOLDS = {
    "HDFCBANK.NS": 0.50,
    "ICICIBANK.NS": 0.70,
    "SBIN.NS": 0.50,
    "RELIANCE.NS": 0.50,
    "INFY.NS": 0.50,
    "TCS.NS": 0.70,
}

# ------------------------------------------------------------
# Model configuration
# ------------------------------------------------------------

N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8

RANDOM_STATE = 42


# ============================================================
# DATA
# ============================================================

def download_data(symbol):

    data = yf.download(
        symbol,
        period="1mo",
        interval="5m",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        return None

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
        print(
            f"{symbol}: missing columns {missing}"
        )
        return None

    data = data[required].copy()

    data = data.dropna()

    return data


# ============================================================
# FEATURES
# ============================================================

def add_features(data):

    df = data.copy()

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

    delta = df["Close"].diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = (
        gain
        .rolling(14)
        .mean()
    )

    avg_loss = (
        loss
        .rolling(14)
        .mean()
    )

    rs = (
        avg_gain
        /
        avg_loss.replace(
            0,
            np.nan
        )
    )

    df["RSI_14"] = (
        100
        -
        (
            100
            /
            (1 + rs)
        )
    )

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["EMA_9"] = (
        df["Close"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["EMA_20"] = (
        df["Close"]
        .ewm(
            span=20,
            adjust=False
        )
        .mean()
    )

    df["EMA_50"] = (
        df["Close"]
        .ewm(
            span=50,
            adjust=False
        )
        .mean()
    )

    # --------------------------------------------------------
    # SMA
    # --------------------------------------------------------

    df["SMA_20"] = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    df["SMA_50"] = (
        df["Close"]
        .rolling(50)
        .mean()
    )

    df["SMA_200"] = (
        df["Close"]
        .rolling(200)
        .mean()
    )

    # --------------------------------------------------------
    # MACD
    # --------------------------------------------------------

    ema12 = (
        df["Close"]
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )

    ema26 = (
        df["Close"]
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )

    df["MACD"] = (
        ema12 - ema26
    )

    df["MACD_Signal"] = (
        df["MACD"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["MACD_Histogram"] = (
        df["MACD"]
        -
        df["MACD_Signal"]
    )

    # --------------------------------------------------------
    # ROC
    # --------------------------------------------------------

    df["ROC_10"] = (
        df["Close"]
        .pct_change(10)
        * 100
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    high_low = (
        df["High"]
        -
        df["Low"]
    )

    high_close = (
        df["High"]
        -
        df["Close"].shift()
    ).abs()

    low_close = (
        df["Low"]
        -
        df["Close"].shift()
    ).abs()

    true_range = pd.concat(
        [
            high_low,
            high_close,
            low_close,
        ],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = (
        true_range
        .rolling(14)
        .mean()
    )

    df["ATR_Percent"] = (
        df["ATR_14"]
        /
        df["Close"]
        * 100
    )

    # --------------------------------------------------------
    # Bollinger Bands
    # --------------------------------------------------------

    bb_middle = (
        df["Close"]
        .rolling(20)
        .mean()
    )

    bb_std = (
        df["Close"]
        .rolling(20)
        .std()
    )

    bb_upper = (
        bb_middle
        +
        2 * bb_std
    )

    bb_lower = (
        bb_middle
        -
        2 * bb_std
    )

    df["BB_Width"] = (
        (
            bb_upper
            -
            bb_lower
        )
        /
        bb_middle
    )

    df["BB_Position"] = (
        (
            df["Close"]
            -
            bb_lower
        )
        /
        (
            bb_upper
            -
            bb_lower
        )
    )

    # --------------------------------------------------------
    # Volatility
    # --------------------------------------------------------

    df["Volatility_20D"] = (
        df["Close"]
        .pct_change()
        .rolling(20)
        .std()
    )

    # --------------------------------------------------------
    # Volume
    # --------------------------------------------------------

    volume_mean = (
        df["Volume"]
        .rolling(20)
        .mean()
    )

    df["Volume_Ratio"] = (
        df["Volume"]
        /
        volume_mean
    )

    # --------------------------------------------------------
    # OBV
    # --------------------------------------------------------

    direction = (
        np.sign(
            df["Close"].diff()
        )
        .fillna(0)
    )

    df["OBV"] = (
        direction
        *
        df["Volume"]
    ).cumsum()

    # --------------------------------------------------------
    # Price relationships
    # --------------------------------------------------------

    df["Price_vs_SMA20"] = (
        df["Close"]
        /
        df["SMA_20"]
        -
        1
    )

    df["Price_vs_SMA50"] = (
        df["Close"]
        /
        df["SMA_50"]
        -
        1
    )

    df["Price_vs_SMA200"] = (
        df["Close"]
        /
        df["SMA_200"]
        -
        1
    )

    df["Price_vs_EMA20"] = (
        df["Close"]
        /
        df["EMA_20"]
        -
        1
    )

    df["EMA9_vs_EMA20"] = (
        df["EMA_9"]
        /
        df["EMA_20"]
        -
        1
    )

    df["EMA20_vs_EMA50"] = (
        df["EMA_20"]
        /
        df["EMA_50"]
        -
        1
    )

    df["SMA50_vs_SMA200"] = (
        df["SMA_50"]
        /
        df["SMA_200"]
        -
        1
    )

    return df


# ============================================================
# TARGET CREATION
# ============================================================

def create_targets(df):

    df = df.copy()

    buy_targets = []
    sell_targets = []

    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values

    n = len(df)

    for i in range(n):

        entry_index = i + 1

        if entry_index >= n:

            buy_targets.append(np.nan)
            sell_targets.append(np.nan)

            continue

        entry = opens[entry_index]

        buy_target = (
            entry
            *
            (1 + TARGET_PCT / 100)
        )

        buy_stop = (
            entry
            *
            (1 - STOP_PCT / 100)
        )

        sell_target = (
            entry
            *
            (1 - TARGET_PCT / 100)
        )

        sell_stop = (
            entry
            *
            (1 + STOP_PCT / 100)
        )

        end = min(
            entry_index + HORIZON_BARS,
            n - 1
        )

        # ----------------------------------------------------
        # BUY
        # ----------------------------------------------------

        buy_result = 0

        for j in range(
            entry_index,
            end + 1
        ):

            target_hit = (
                highs[j] >= buy_target
            )

            stop_hit = (
                lows[j] <= buy_stop
            )

            if target_hit and stop_hit:
                buy_result = 0
                break

            if target_hit:
                buy_result = 1
                break

            if stop_hit:
                buy_result = 0
                break

        # ----------------------------------------------------
        # SELL
        # ----------------------------------------------------

        sell_result = 0

        for j in range(
            entry_index,
            end + 1
        ):

            target_hit = (
                lows[j] <= sell_target
            )

            stop_hit = (
                highs[j] >= sell_stop
            )

            if target_hit and stop_hit:
                sell_result = 0
                break

            if target_hit:
                sell_result = 1
                break

            if stop_hit:
                sell_result = 0
                break

        buy_targets.append(
            buy_result
        )

        sell_targets.append(
            sell_result
        )

    df["BUY_TARGET"] = buy_targets
    df["SELL_TARGET"] = sell_targets

    return df


# ============================================================
# MODEL
# ============================================================

def train_model(X, y):

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X,
        y
    )

    return model


# ============================================================
# TRAIN + PREDICT
# ============================================================

def generate_prediction(
    symbol,
    data
):

    df = add_features(
        data
    )

    df = create_targets(
        df
    )

    df = df.dropna(
        subset=INTRADAY_FEATURE_COLUMNS
        + [
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ).copy()

    if len(df) < 500:

        print(
            f"{symbol}: "
            f"not enough usable data"
        )

        return None

    # --------------------------------------------------------
    # IMPORTANT
    #
    # The most recent candle is used only
    # for prediction.
    #
    # Training excludes it.
    # --------------------------------------------------------

    train_df = df.iloc[:-1].copy()

    live_row = df.iloc[-1:].copy()

    X_train = train_df[
        INTRADAY_FEATURE_COLUMNS
    ]

    y_buy = train_df[
        "BUY_TARGET"
    ]

    y_sell = train_df[
        "SELL_TARGET"
    ]

    buy_model = train_model(
        X_train,
        y_buy
    )

    sell_model = train_model(
        X_train,
        y_sell
    )

    X_live = live_row[
        INTRADAY_FEATURE_COLUMNS
    ]

    buy_probability = float(
        buy_model.predict_proba(
            X_live
        )[0, 1]
    )

    sell_probability = float(
        sell_model.predict_proba(
            X_live
        )[0, 1]
    )

    threshold = THRESHOLDS[
        symbol
    ]

    # --------------------------------------------------------
    # SIGNAL
    # --------------------------------------------------------

    signal = "NO TRADE"

    if (
        buy_probability >= threshold
        and
        buy_probability > sell_probability
    ):

        signal = "BUY"

    elif (
        sell_probability >= threshold
        and
        sell_probability > buy_probability
    ):

        signal = "SELL"

    # --------------------------------------------------------
    # PRICE
    # --------------------------------------------------------

    current_price = float(
        live_row["Close"].iloc[0]
    )

    if signal == "BUY":

        entry = current_price

        target = (
            entry
            *
            (1 + TARGET_PCT / 100)
        )

        stop = (
            entry
            *
            (1 - STOP_PCT / 100)
        )

    elif signal == "SELL":

        entry = current_price

        target = (
            entry
            *
            (1 - TARGET_PCT / 100)
        )

        stop = (
            entry
            *
            (1 + STOP_PCT / 100)
        )

    else:

        entry = None
        target = None
        stop = None

    timestamp = (
        live_row.index[-1]
    )

    return {
        "symbol": symbol,
        "timestamp": str(timestamp),
        "price": current_price,
        "buy_probability":
            buy_probability,
        "sell_probability":
            sell_probability,
        "threshold":
            threshold,
        "signal":
            signal,
        "entry":
            entry,
        "target":
            target,
        "stop_loss":
            stop,
    }


# ============================================================
# SAVE SIGNAL
# ============================================================

def save_signal(result):

    os.makedirs(
        "data",
        exist_ok=True
    )

    filename = (
        "data/"
        "paper_signals.csv"
    )

    row = pd.DataFrame(
        [result]
    )

    if os.path.exists(filename):

        row.to_csv(
            filename,
            mode="a",
            header=False,
            index=False
        )

    else:

        row.to_csv(
            filename,
            index=False
        )


# ============================================================
# DISPLAY
# ============================================================

def display_result(result):

    print("\n")
    print("=" * 65)

    print(
        result["symbol"]
    )

    print(
        f"Time: "
        f"{result['timestamp']}"
    )

    print(
        f"Current price: "
        f"₹{result['price']:.2f}"
    )

    print(
        f"BUY probability: "
        f"{result['buy_probability'] * 100:.2f}%"
    )

    print(
        f"SELL probability: "
        f"{result['sell_probability'] * 100:.2f}%"
    )

    print(
        f"Threshold: "
        f"{result['threshold'] * 100:.2f}%"
    )

    print(
        f"SIGNAL: "
        f"{result['signal']}"
    )

    if result["signal"] != "NO TRADE":

        print(
            f"Entry: "
            f"₹{result['entry']:.2f}"
        )

        print(
            f"Target: "
            f"₹{result['target']:.2f}"
        )

        print(
            f"Stop loss: "
            f"₹{result['stop_loss']:.2f}"
        )

        print(
            "Maximum holding: "
            "30 minutes"
        )

    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore"
    )

    print("=" * 65)
    print(
        "D3 PAPER-TRADING SIGNAL MONITOR"
    )
    print("=" * 65)

    print(
        "\nTHIS PROGRAM DOES NOT PLACE ORDERS."
    )

    print(
        "All signals are PAPER signals only."
    )

    print(
        "\nLocked strategy:"
    )

    print(
        "Target: +0.40%"
    )

    print(
        "Stop:   -0.20%"
    )

    print(
        "Horizon: 30 minutes"
    )

    print(
        "\nGenerating signals...\n"
    )

    results = []

    for symbol in SYMBOLS:

        try:

            data = download_data(
                symbol
            )

            if data is None:

                continue

            result = generate_prediction(
                symbol,
                data
            )

            if result is None:

                continue

            display_result(
                result
            )

            save_signal(
                result
            )

            results.append(
                result
            )

        except Exception as e:

            print(
                f"{symbol}: ERROR - {e}"
            )

    print("\n")
    print("=" * 65)
    print(
        "SUMMARY"
    )
    print("=" * 65)

    for result in results:

        print(
            f"{result['symbol']:15} "
            f"{result['signal']:10} "
            f"BUY={result['buy_probability'] * 100:6.2f}% "
            f"SELL={result['sell_probability'] * 100:6.2f}%"
        )

    print("\nSaved to:")
    print(
        "data/paper_signals.csv"
    )

    print(
        "\nNo orders were placed."
    )


if __name__ == "__main__":
    main()