from pathlib import Path

import joblib
import pandas as pd
import yfinance as yf

from app.analysis.indicators import add_technical_indicators


SYMBOL = "HDFCBANK.NS"

INTERVAL = "5m"

PERIOD = "1mo"

MODEL_FILE = Path(
    "data/models/"
    "hdfcbank_intraday_rf.joblib"
)


def download_latest_data():

    print(
        f"Downloading latest {SYMBOL} "
        f"{INTERVAL} data..."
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
            "No market data available."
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
            f"Model not found: {MODEL_FILE}\n"
            "Run hdfcbank_intraday_target_model.py first."
        )

    artifact = joblib.load(
        MODEL_FILE
    )

    model = artifact["model"]

    features = artifact["features"]

    threshold = artifact[
        "confidence_threshold"
    ]

    target_pct = artifact["target_pct"]

    stop_pct = artifact["stop_pct"]

    data = download_latest_data()

    data = add_technical_indicators(
        data
    )

    data = data.dropna(
        subset=features
    )

    if data.empty:

        raise RuntimeError(
            "No usable feature row."
        )

    latest = data.iloc[-1]

    X = pd.DataFrame(
        [latest[features].values],
        columns=features,
    )

    probabilities = (
        model.predict_proba(X)[0]
    )

    class_to_probability = {
        int(cls): float(prob)
        for cls, prob in zip(
            model.classes_,
            probabilities,
        )
    }

    prob_no_trade = class_to_probability.get(
        0, 0.0
    )

    prob_buy = class_to_probability.get(
        1, 0.0
    )

    prob_sell = class_to_probability.get(
        2, 0.0
    )

    if (
        prob_buy >= threshold
        and prob_buy > prob_sell
    ):
        signal = "BUY"
        confidence = prob_buy

    elif (
        prob_sell >= threshold
        and prob_sell > prob_buy
    ):
        signal = "SELL"
        confidence = prob_sell

    else:
        signal = "NO TRADE"
        confidence = max(
            prob_no_trade,
            prob_buy,
            prob_sell,
        )

    price = float(latest["Close"])

    if signal == "BUY":

        stop = price * (
            1 - stop_pct / 100
        )

        target = price * (
            1 + target_pct / 100
        )

    elif signal == "SELL":

        stop = price * (
            1 + stop_pct / 100
        )

        target = price * (
            1 - target_pct / 100
        )

    else:

        stop = None
        target = None

    print()
    print("=" * 70)
    print("HDFCBANK INTRADAY AI SIGNAL")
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
        f"{prob_buy * 100:.2f}%"
    )

    print(
        f"SELL        : "
        f"{prob_sell * 100:.2f}%"
    )

    print(
        f"NO TRADE    : "
        f"{prob_no_trade * 100:.2f}%"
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

    if target is not None:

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