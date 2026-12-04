import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS
from app.models.candle_patterns import (
    add_candlestick_patterns,
    PATTERN_COLUMNS,
)


TICKER = "HDFCBANK.NS"

TARGET_PCT = 0.0075
STOP_PCT = 0.005
HORIZON_BARS = 3

FEATURE_COLUMNS = (
    INTRADAY_FEATURE_COLUMNS
    + PATTERN_COLUMNS
)

# Walk-forward parameters
TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100

# Confidence thresholds to test
THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
]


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
        raise RuntimeError(
            "No HDFCBANK data received."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]
    )

    return data


def build_features(data):

    df = add_technical_indicators(data)

    df = add_candlestick_patterns(df)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


def create_target(data):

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

        buy_target = entry * (
            1 + TARGET_PCT
        )

        buy_stop = entry * (
            1 - STOP_PCT
        )

        sell_target = entry * (
            1 - TARGET_PCT
        )

        sell_stop = entry * (
            1 + STOP_PCT
        )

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

            buy_hit_target = (
                high >= buy_target
            )

            buy_hit_stop = (
                low <= buy_stop
            )

            sell_hit_target = (
                low <= sell_target
            )

            sell_hit_stop = (
                high >= sell_stop
            )

            # Conservative ambiguity treatment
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

            # BUY
            if buy_hit_target:
                result = 1
                break

            # SELL
            if sell_hit_target:
                result = 2
                break

            # Stop hit = no trade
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

    df = create_target(df)

    df = df.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    ).copy()

    return df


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


def simulate_trade(
    data,
    index,
    signal,
):

    entry_index = index + 1

    if entry_index >= len(data):
        return 0.0, "NO_DATA"

    entry = float(
        data.iloc[entry_index]["Open"]
    )

    target = None
    stop = None

    if signal == "BUY":

        target = entry * (
            1 + TARGET_PCT
        )

        stop = entry * (
            1 - STOP_PCT
        )

    elif signal == "SELL":

        target = entry * (
            1 - TARGET_PCT
        )

        stop = entry * (
            1 + STOP_PCT
        )

    else:

        return 0.0, "NO_TRADE"

    last_index = min(
        entry_index + HORIZON_BARS,
        len(data),
    )

    for j in range(
        entry_index,
        last_index,
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        if signal == "BUY":

            hit_target = (
                high >= target
            )

            hit_stop = (
                low <= stop
            )

            # Conservative if both occur
            if hit_target and hit_stop:
                return (
                    -STOP_PCT * 100,
                    "STOP_AMBIGUOUS",
                )

            if hit_stop:
                return (
                    -STOP_PCT * 100,
                    "STOP",
                )

            if hit_target:
                return (
                    TARGET_PCT * 100,
                    "TARGET",
                )

        elif signal == "SELL":

            hit_target = (
                low <= target
            )

            hit_stop = (
                high >= stop
            )

            if hit_target and hit_stop:
                return (
                    -STOP_PCT * 100,
                    "STOP_AMBIGUOUS",
                )

            if hit_stop:
                return (
                    -STOP_PCT * 100,
                    "STOP",
                )

            if hit_target:
                return (
                    TARGET_PCT * 100,
                    "TARGET",
                )

    # Time exit
    exit_price = float(
        data.iloc[last_index - 1]["Close"]
    )

    if signal == "BUY":

        return (
            (exit_price / entry - 1) * 100,
            "TIME",
        )

    else:

        return (
            (entry / exit_price - 1) * 100,
            "TIME",
        )


def calculate_stats(trades):

    if not trades:
        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "profit_factor": 0,
            "max_drawdown": 0,
        }

    returns = np.array(
        [x["return"] for x in trades]
    )

    wins = returns[returns > 0]

    losses = returns[returns < 0]

    win_rate = (
        len(wins) / len(returns) * 100
    )

    pnl = returns.sum()

    gross_profit = (
        wins.sum()
        if len(wins)
        else 0
    )

    gross_loss = abs(
        losses.sum()
    ) if len(losses) else 0

    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = np.cumsum(returns)

    peak = np.maximum.accumulate(
        equity
    )

    drawdown = equity - peak

    max_drawdown = drawdown.min()

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": pnl,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


def run_threshold_test(
    df,
    threshold,
):

    trades = []

    start = TRAIN_SIZE

    while (
        start + TEST_SIZE <= len(df)
    ):

        train = df.iloc[
            start - TRAIN_SIZE:start
        ]

        test = df.iloc[
            start:start + TEST_SIZE
        ]

        X_train = train[
            FEATURE_COLUMNS
        ]

        y_train = train[
            "Target"
        ].astype(int)

        model = train_model(
            X_train,
            y_train,
        )

        X_test = test[
            FEATURE_COLUMNS
        ]

        probabilities = model.predict_proba(
            X_test
        )

        classes = model.classes_

        class_index = {
            int(cls): i
            for i, cls in enumerate(classes)
        }

        for local_i, (
            index,
            row,
        ) in enumerate(test.iterrows()):

            probs = probabilities[
                local_i
            ]

            buy_probability = probs[
                class_index[1]
            ] if 1 in class_index else 0.0

            sell_probability = probs[
                class_index[2]
            ] if 2 in class_index else 0.0

            signal = "NO TRADE"

            if buy_probability >= threshold:
                signal = "BUY"

            if (
                sell_probability >= threshold
                and sell_probability > buy_probability
            ):
                signal = "SELL"

            if signal == "NO TRADE":
                continue

            position = df.index.get_loc(
                index
            )

            result, exit_type = simulate_trade(
                df,
                position,
                signal,
            )

            trades.append({
                "time": index,
                "signal": signal,
                "buy_probability": buy_probability,
                "sell_probability": sell_probability,
                "return": result,
                "exit": exit_type,
            })

        start += STEP_SIZE

    return trades


def main():

    print("=" * 70)
    print("HDFCBANK 3-CLASS WALK-FORWARD BACKTEST")
    print("BUY / SELL / NO TRADE")
    print("Indicators + Candlestick + Price Action")
    print("=" * 70)

    data = download_data()

    print(
        f"Raw rows: {len(data)}"
    )

    df = prepare_dataset(data)

    print(
        f"Usable rows: {len(df)}"
    )

    print("\nTesting confidence thresholds...")

    results = []

    for threshold in THRESHOLDS:

        print(
            f"\nRunning threshold "
            f"{threshold:.2f}..."
        )

        trades = run_threshold_test(
            df,
            threshold,
        )

        stats = calculate_stats(
            trades
        )

        results.append({
            "threshold": threshold,
            **stats,
        })

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(
        f"{'Threshold':<12}"
        f"{'Trades':<10}"
        f"{'Win %':<10}"
        f"{'P&L %':<12}"
        f"{'PF':<10}"
        f"{'Max DD %':<12}"
    )

    for result in results:

        print(
            f"{result['threshold']:<12.2f}"
            f"{result['trades']:<10}"
            f"{result['win_rate']:<10.2f}"
            f"{result['pnl']:<12.2f}"
            f"{result['profit_factor']:<10.3f}"
            f"{result['max_drawdown']:<12.2f}"
        )

    print("=" * 70)

    # Save results
    output = pd.DataFrame(results)

    output.to_csv(
        "hdfcbank_direction_backtest_results.csv",
        index=False,
    )

    print(
        "\nSaved:"
        " hdfcbank_direction_backtest_results.csv"
    )


if __name__ == "__main__":
    main()