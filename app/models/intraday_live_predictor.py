from pathlib import Path

import joblib
import pandas as pd
import yfinance as yf

from app.analysis.indicators import (
    add_technical_indicators
)


MODEL_FILE = Path(
    "data/models/"
    "intraday_rf.joblib"
)

SYMBOL = "HDFCBANK.NS"

PERIOD = "1mo"
INTERVAL = "5m"


def download_data():

    print(
        f"Downloading latest "
        f"{SYMBOL} {INTERVAL} data..."
    )

    data = yf.download(
        SYMBOL,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:

        raise RuntimeError(
            "No market data."
        )

    if isinstance(
        data.columns,
        pd.MultiIndex
    ):

        data.columns = (
            data.columns
            .get_level_values(0)
        )

    data = data[
        [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]
    ]

    return data.dropna()


def main():

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            "Model does not exist.\n"
            "Run intraday_target_model first."
        )

    artifact = joblib.load(
        MODEL_FILE
    )

    model = artifact["model"]

    features = artifact["features"]

    threshold = artifact[
        "confidence_threshold"
    ]

    target_pct = artifact[
        "target_pct"
    ]

    stop_pct = artifact[
        "stop_pct"
    ]

    data = download_data()

    data = add_technical_indicators(
        data
    )

    data = data.dropna(
        subset=features
    )

    latest = data.iloc[-1]

    X = pd.DataFrame(
        [latest[features].values],
        columns=features,
    )

    probabilities = (
        model.predict_proba(X)[0]
    )

    class_probability = {
        int(cls): float(prob)
        for cls, prob in zip(
            model.classes_,
            probabilities
        )
    }

    no_trade = (
        class_probability.get(
            0,
            0.0
        )
    )

    buy = (
        class_probability.get(
            1,
            0.0
        )
    )

    sell = (
        class_probability.get(
            2,
            0.0
        )
    )

    if (
        buy >= threshold
        and buy > sell
    ):

        signal = "BUY"
        confidence = buy

    elif (
        sell >= threshold
        and sell > buy
    ):

        signal = "SELL"
        confidence = sell

    else:

        signal = "NO TRADE"

        confidence = max(
            no_trade,
            buy,
            sell
        )

    price = float(
        latest["Close"]
    )

    stop = None
    target = None

    if signal == "BUY":

        target = (
            price
            * (1 + target_pct / 100)
        )

        stop = (
            price
            * (1 - stop_pct / 100)
        )

    elif signal == "SELL":

        target = (
            price
            * (1 - target_pct / 100)
        )

        stop = (
            price
            * (1 + stop_pct / 100)
        )

    print()
    print("=" * 70)
    print("INTRADAY AI SIGNAL")
    print("=" * 70)

    print(
        f"Signal Time : "
        f"{data.index[-1]}"
    )

    print(
        f"Price       : "
        f"₹{price:.2f}"
    )

    print(
        f"BUY         : "
        f"{buy * 100:.2f}%"
    )

    print(
        f"SELL        : "
        f"{sell * 100:.2f}%"
    )

    print(
        f"NO TRADE    : "
        f"{no_trade * 100:.2f}%"
    )

    print(
        f"Threshold   : "
        f"{threshold * 100:.2f}%"
    )

    print(
        f"FINAL SIGNAL: "
        f"{signal}"
    )

    print(
        f"CONFIDENCE  : "
        f"{confidence * 100:.2f}%"
    )

    if signal != "NO TRADE":

        print(
            f"Entry       : "
            f"₹{price:.2f}"
        )

        print(
            f"Stop Loss   : "
            f"₹{stop:.2f}"
        )

        print(
            f"Target      : "
            f"₹{target:.2f}"
        )

    print("=" * 70)


if __name__ == "__main__":
    main()