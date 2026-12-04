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
    INTRADAY_FEATURE_COLUMNS + PATTERN_COLUMNS
)

THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100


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
        subset=["Open", "High", "Low", "Close", "Volume"]
    )


def create_features(data):
    df = add_technical_indicators(data)
    df = add_candlestick_patterns(df)
    return df.replace([np.inf, -np.inf], np.nan)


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
            min(entry_i + HORIZON_BARS, len(df)),
        ):
            high = highs[j]
            low = lows[j]

            buy_target_hit = high >= buy_target
            buy_stop_hit = low <= buy_stop

            sell_target_hit = low <= sell_target
            sell_stop_hit = high >= sell_stop

            # Conservative ambiguity
            if buy_target_hit and buy_stop_hit:
                result = 0
                break

            if sell_target_hit and sell_stop_hit:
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


def prepare():
    raw = download_data()
    df = create_features(raw)
    df = create_target(df)

    df = df.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    ).copy()

    return df


def train_model(train):
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )

    model.fit(
        train[FEATURE_COLUMNS],
        train["Target"].astype(int),
    )

    return model


def simulate_trade(df, position, signal):
    entry_i = position + 1

    if entry_i >= len(df):
        return 0.0, "NO_DATA"

    entry = float(df.iloc[entry_i]["Open"])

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
                return -STOP_PCT * 100, "STOP_AMBIGUOUS"

            if hit_stop:
                return -STOP_PCT * 100, "STOP"

            if hit_target:
                return TARGET_PCT * 100, "TARGET"

        else:
            hit_target = low <= target
            hit_stop = high >= stop

            if hit_target and hit_stop:
                return -STOP_PCT * 100, "STOP_AMBIGUOUS"

            if hit_stop:
                return -STOP_PCT * 100, "STOP"

            if hit_target:
                return TARGET_PCT * 100, "TARGET"

    exit_price = float(df.iloc[end - 1]["Close"])

    if signal == "BUY":
        result = (exit_price / entry - 1) * 100
    else:
        result = (entry / exit_price - 1) * 100

    return result, "TIME"


def run_period(df, start, end, threshold):
    trades = []

    # Expanding/rolling training window.
    cursor = start

    while cursor < end:
        train_start = max(
            0,
            cursor - TRAIN_SIZE,
        )

        test_end = min(
            cursor + TEST_SIZE,
            end,
        )

        train = df.iloc[train_start:cursor]
        test = df.iloc[cursor:test_end]

        if len(train) < TRAIN_SIZE:
            cursor += STEP_SIZE
            continue

        model = train_model(train)

        probabilities = model.predict_proba(
            test[FEATURE_COLUMNS]
        )

        class_index = {
            int(cls): i
            for i, cls in enumerate(model.classes_)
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

            if buy_prob >= threshold and buy_prob > sell_prob:
                signal = "BUY"

            elif sell_prob >= threshold and sell_prob > buy_prob:
                signal = "SELL"

            else:
                continue

            position = df.index.get_loc(idx)

            result, exit_type = simulate_trade(
                df,
                position,
                signal,
            )

            trades.append({
                "time": idx,
                "signal": signal,
                "buy_probability": buy_prob,
                "sell_probability": sell_prob,
                "return": result,
                "exit": exit_type,
            })

        cursor += STEP_SIZE

    return trades


def stats(trades):
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "pf": 0,
            "max_dd": 0,
        }

    returns = np.array(
        [x["return"] for x in trades]
    )

    wins = returns[returns > 0]
    losses = returns[returns < 0]

    win_rate = (
        (returns > 0).mean() * 100
    )

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    pf = (
        gross_profit / gross_loss
        if gross_loss > 0
        else np.inf
    )

    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    drawdown = equity - peak

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": returns.sum(),
        "pf": pf,
        "max_dd": drawdown.min(),
    }


def main():
    print("=" * 72)
    print("HDFCBANK PROPER WALK-FORWARD VALIDATION")
    print("Indicators + Candles + Price Action")
    print("=" * 72)

    df = prepare()

    print(f"Usable rows: {len(df)}")

    # ---------------------------------------------------------
    # Chronological split
    #
    # First 70%:
    #   threshold selection / validation
    #
    # Final 30%:
    #   completely untouched test
    # ---------------------------------------------------------

    split = int(len(df) * 0.70)

    validation_end = split
    test_start = split

    print(f"Validation rows: {validation_end}")
    print(f"Untouched test rows: {len(df) - test_start}")

    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------

    print("\n" + "=" * 72)
    print("VALIDATION — CHOOSING THRESHOLD")
    print("=" * 72)

    validation_results = []

    for threshold in THRESHOLDS:
        trades = run_period(
            df,
            TRAIN_SIZE,
            validation_end,
            threshold,
        )

        s = stats(trades)

        validation_results.append({
            "threshold": threshold,
            **s,
        })

        print(
            f"{threshold:.2f} | "
            f"Trades {s['trades']:4d} | "
            f"Win {s['win_rate']:6.2f}% | "
            f"P&L {s['pnl']:8.2f}% | "
            f"PF {s['pf']:.3f} | "
            f"DD {s['max_dd']:7.2f}%"
        )

    # Choose highest validation P&L among thresholds
    # with at least 20 trades.
    eligible = [
        x for x in validation_results
        if x["trades"] >= 20
    ]

    if not eligible:
        raise RuntimeError(
            "No threshold produced enough validation trades."
        )

    selected = max(
        eligible,
        key=lambda x: x["pnl"],
    )

    selected_threshold = selected["threshold"]

    print(
        f"\nLOCKED THRESHOLD: "
        f"{selected_threshold:.2f}"
    )

    # ---------------------------------------------------------
    # FINAL UNTOUCHED TEST
    # ---------------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL UNTOUCHED TEST")
    print("=" * 72)

    test_trades = run_period(
        df,
        test_start,
        len(df),
        selected_threshold,
    )

    final = stats(test_trades)

    print(
        f"Threshold : {selected_threshold:.2f}"
    )

    print(
        f"Trades    : {final['trades']}"
    )

    print(
        f"Win rate  : {final['win_rate']:.2f}%"
    )

    print(
        f"P&L       : {final['pnl']:.2f}%"
    )

    print(
        f"Profit factor : {final['pf']:.3f}"
    )

    print(
        f"Max drawdown  : {final['max_dd']:.2f}%"
    )

    # ---------------------------------------------------------
    # BUY / SELL breakdown
    # ---------------------------------------------------------

    if test_trades:

        test_df = pd.DataFrame(test_trades)

        print("\nSignal breakdown:")

        for signal in ["BUY", "SELL"]:

            subset = test_df[
                test_df["signal"] == signal
            ]

            if subset.empty:
                print(
                    f"{signal}: 0 trades"
                )
                continue

            s = stats(
                subset.to_dict("records")
            )

            print(
                f"{signal}: "
                f"{s['trades']} trades | "
                f"{s['win_rate']:.2f}% win | "
                f"{s['pnl']:.2f}% P&L | "
                f"PF {s['pf']:.3f}"
            )

        test_df.to_csv(
            "hdfcbank_direction_final_test_trades.csv",
            index=False,
        )

    pd.DataFrame(
        validation_results
    ).to_csv(
        "hdfcbank_direction_validation_results.csv",
        index=False,
    )

    print(
        "\nResults saved."
    )

    print("=" * 72)


if __name__ == "__main__":
    main()