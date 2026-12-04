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

TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100

THRESHOLD = 0.40

PATTERN_FEATURES = (
    INTRADAY_FEATURE_COLUMNS +
    PATTERN_COLUMNS
)

BASE_FEATURES = INTRADAY_FEATURE_COLUMNS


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
        raise RuntimeError("No data received.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    return data.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
        ]
    )


def create_features(data):

    df = add_technical_indicators(data)
    df = add_candlestick_patterns(df)

    return df.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def create_target(data):

    df = data.copy()

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values

    targets = []

    for i in range(len(df)):

        entry_i = i + 1

        if entry_i >= len(df):
            targets.append(np.nan)
            continue

        entry = opens[entry_i]

        buy_target = entry * (1 + TARGET_PCT)
        buy_stop = entry * (1 - STOP_PCT)

        sell_target = entry * (1 - TARGET_PCT)
        sell_stop = entry * (1 + STOP_PCT)

        result = 0

        for j in range(
            entry_i,
            min(
                entry_i + HORIZON_BARS,
                len(df),
            ),
        ):

            high = highs[j]
            low = lows[j]

            buy_target_hit = high >= buy_target
            buy_stop_hit = low <= buy_stop

            sell_target_hit = low <= sell_target
            sell_stop_hit = high >= sell_stop

            # Any candle where both directions
            # could have occurred is ambiguous.
            if (
                (buy_target_hit and buy_stop_hit)
                or
                (sell_target_hit and sell_stop_hit)
            ):
                result = 0
                break

            if buy_target_hit:
                result = 1
                break

            if sell_target_hit:
                result = 2
                break

            if buy_stop_hit or sell_stop_hit:
                result = 0
                break

        targets.append(result)

    df["Target"] = targets

    return df


def prepare_data():

    raw = download_data()

    df = create_features(raw)

    df = create_target(df)

    df = df.dropna(
        subset=PATTERN_FEATURES + ["Target"]
    ).copy()

    return df


def train_model(train, features):

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )

    model.fit(
        train[features],
        train["Target"].astype(int),
    )

    return model


def simulate_trade(df, position, signal):

    entry_i = position + 1

    if entry_i >= len(df):
        return 0.0, "NO_DATA"

    entry = float(
        df.iloc[entry_i]["Open"]
    )

    if signal == "BUY":

        target = entry * (1 + TARGET_PCT)
        stop = entry * (1 - STOP_PCT)

    else:

        target = entry * (1 - TARGET_PCT)
        stop = entry * (1 + STOP_PCT)

    end = min(
        entry_i + HORIZON_BARS,
        len(df),
    )

    for j in range(entry_i, end):

        high = float(df.iloc[j]["High"])
        low = float(df.iloc[j]["Low"])

        if signal == "BUY":

            hit_target = high >= target
            hit_stop = low <= stop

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

        else:

            hit_target = low <= target
            hit_stop = high >= stop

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

    exit_price = float(
        df.iloc[end - 1]["Close"]
    )

    if signal == "BUY":

        result = (
            exit_price / entry - 1
        ) * 100

    else:

        result = (
            entry / exit_price - 1
        ) * 100

    return result, "TIME"


def run_test(
    df,
    features,
    test_start,
    test_end,
):

    trades = []

    cursor = test_start

    while cursor < test_end:

        train_start = max(
            0,
            cursor - TRAIN_SIZE,
        )

        test_end_window = min(
            cursor + TEST_SIZE,
            test_end,
        )

        train = df.iloc[
            train_start:cursor
        ]

        test = df.iloc[
            cursor:test_end_window
        ]

        if len(train) < TRAIN_SIZE:

            cursor += STEP_SIZE
            continue

        model = train_model(
            train,
            features,
        )

        probabilities = model.predict_proba(
            test[features]
        )

        class_index = {
            int(cls): i
            for i, cls in enumerate(
                model.classes_
            )
        }

        for local_i, (idx, _) in enumerate(
            test.iterrows()
        ):

            probs = probabilities[local_i]

            buy_prob = (
                probs[class_index[1]]
                if 1 in class_index
                else 0.0
            )

            sell_prob = (
                probs[class_index[2]]
                if 2 in class_index
                else 0.0
            )

            if (
                buy_prob >= THRESHOLD
                and buy_prob > sell_prob
            ):

                signal = "BUY"

            elif (
                sell_prob >= THRESHOLD
                and sell_prob > buy_prob
            ):

                signal = "SELL"

            else:

                continue

            position = df.index.get_loc(idx)

            result, exit_type = simulate_trade(
                df,
                position,
                signal,
            )

            trades.append(
                {
                    "time": idx,
                    "signal": signal,
                    "buy_probability": buy_prob,
                    "sell_probability": sell_prob,
                    "return": result,
                    "exit": exit_type,
                }
            )

        cursor += STEP_SIZE

    return trades


def calculate_stats(trades):

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "pf": 0,
            "max_dd": 0,
        }

    returns = np.array(
        [
            x["return"]
            for x in trades
        ]
    )

    wins = returns[
        returns > 0
    ]

    losses = returns[
        returns < 0
    ]

    win_rate = (
        (returns > 0).mean()
        * 100
    )

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = np.cumsum(
        returns
    )

    peak = np.maximum.accumulate(
        equity
    )

    drawdown = equity - peak

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": returns.sum(),
        "pf": pf,
        "max_dd": drawdown.min(),
    }


def print_result(name, trades):

    s = calculate_stats(trades)

    print(
        f"\n{name}"
    )

    print(
        f"Trades       : {s['trades']}"
    )

    print(
        f"Win rate     : {s['win_rate']:.2f}%"
    )

    print(
        f"P&L          : {s['pnl']:.2f}%"
    )

    print(
        f"Profit factor: {s['pf']:.3f}"
    )

    print(
        f"Max drawdown : {s['max_dd']:.2f}%"
    )

    if trades:

        trade_df = pd.DataFrame(
            trades
        )

        for signal in [
            "BUY",
            "SELL",
        ]:

            subset = trade_df[
                trade_df["signal"]
                == signal
            ]

            if subset.empty:
                continue

            signal_stats = calculate_stats(
                subset.to_dict("records")
            )

            print(
                f"{signal:5s} | "
                f"{signal_stats['trades']:3d} trades | "
                f"{signal_stats['win_rate']:.2f}% win | "
                f"{signal_stats['pnl']:.2f}% P&L | "
                f"PF {signal_stats['pf']:.3f}"
            )

    return s


def main():

    print("=" * 72)
    print(
        "HDFCBANK MODEL COMPARISON"
    )
    print(
        "INDICATORS ONLY vs "
        "INDICATORS + CANDLES + PRICE ACTION"
    )
    print("=" * 72)

    df = prepare_data()

    print(
        f"\nUsable rows: {len(df)}"
    )

    split = int(
        len(df) * 0.70
    )

    test_start = split
    test_end = len(df)

    print(
        f"Untouched test rows: "
        f"{test_end - test_start}"
    )

    print(
        f"Locked threshold: "
        f"{THRESHOLD:.2f}"
    )

    # =========================================================
    # MODEL A
    # =========================================================

    print("\n" + "=" * 72)
    print("MODEL A — INDICATORS ONLY")
    print("=" * 72)

    baseline_trades = run_test(
        df,
        BASE_FEATURES,
        test_start,
        test_end,
    )

    baseline_stats = print_result(
        "INDICATOR-ONLY RESULT",
        baseline_trades,
    )

    # =========================================================
    # MODEL B
    # =========================================================

    print("\n" + "=" * 72)
    print(
        "MODEL B — INDICATORS + "
        "CANDLESTICK + PRICE ACTION"
    )
    print("=" * 72)

    pattern_trades = run_test(
        df,
        PATTERN_FEATURES,
        test_start,
        test_end,
    )

    pattern_stats = print_result(
        "PATTERN MODEL RESULT",
        pattern_trades,
    )

    # =========================================================
    # COMPARISON
    # =========================================================

    print("\n" + "=" * 72)
    print("FINAL COMPARISON")
    print("=" * 72)

    print(
        f"{'Metric':<20}"
        f"{'Indicators':>15}"
        f"{'Patterns':>15}"
    )

    print("-" * 52)

    print(
        f"{'Trades':<20}"
        f"{baseline_stats['trades']:>15}"
        f"{pattern_stats['trades']:>15}"
    )

    print(
        f"{'Win rate %':<20}"
        f"{baseline_stats['win_rate']:>15.2f}"
        f"{pattern_stats['win_rate']:>15.2f}"
    )

    print(
        f"{'P&L %':<20}"
        f"{baseline_stats['pnl']:>15.2f}"
        f"{pattern_stats['pnl']:>15.2f}"
    )

    print(
        f"{'Profit factor':<20}"
        f"{baseline_stats['pf']:>15.3f}"
        f"{pattern_stats['pf']:>15.3f}"
    )

    print(
        f"{'Max drawdown %':<20}"
        f"{baseline_stats['max_dd']:>15.2f}"
        f"{pattern_stats['max_dd']:>15.2f}"
    )

    print("\nSaved trade files.")

    pd.DataFrame(
        baseline_trades
    ).to_csv(
        "hdfcbank_indicator_only_test.csv",
        index=False,
    )

    pd.DataFrame(
        pattern_trades
    ).to_csv(
        "hdfcbank_pattern_test.csv",
        index=False,
    )

    print("=" * 72)


if __name__ == "__main__":
    main()