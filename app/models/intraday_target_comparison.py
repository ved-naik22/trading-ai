"""
Intraday target / stop / horizon comparison.

Tests several trade designs using the same technical features
and separate BUY / SELL Random Forest models.

IMPORTANT:
Threshold selection is done on validation data only.
The final test window remains unseen.

Trade entry:
    NEXT candle OPEN
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"

TRAIN_BARS = 500
VALIDATION_BARS = 150
TEST_BARS = 150
STEP_BARS = 100

THRESHOLDS = [0.50, 0.55, 0.60, 0.65]

# Candidate trade designs
DESIGNS = [
    {"target": 0.20, "stop": 0.15, "horizon": 3},
    {"target": 0.30, "stop": 0.20, "horizon": 6},
    {"target": 0.40, "stop": 0.20, "horizon": 6},
    {"target": 0.50, "stop": 0.25, "horizon": 9},
    {"target": 0.60, "stop": 0.30, "horizon": 12},
]

OUTPUT = Path(
    "data/intraday/intraday_target_comparison_results.csv"
)


def download_data():

    print(f"\nDownloading {SYMBOL}...")

    data = yf.download(
        SYMBOL,
        interval=INTERVAL,
        period=PERIOD,
        auto_adjust=False,
        progress=False,
    )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[
        ["Open", "High", "Low", "Close", "Volume"]
    ].dropna()

    print(f"Raw rows: {len(data)}")

    data = add_technical_indicators(data)

    features = [
        c for c in INTRADAY_FEATURE_COLUMNS
        if c in data.columns
    ]

    data = data.dropna(
        subset=features
    ).copy()

    print(f"Usable rows: {len(data)}")

    return data, features


def outcome(data, index, direction, target, stop, horizon):

    entry_index = index + 1

    if entry_index >= len(data):
        return np.nan

    entry = float(
        data.iloc[entry_index]["Open"]
    )

    if direction == "BUY":

        target_price = entry * (
            1 + target / 100
        )

        stop_price = entry * (
            1 - stop / 100
        )

    else:

        target_price = entry * (
            1 - target / 100
        )

        stop_price = entry * (
            1 + stop / 100
        )

    last = min(
        entry_index + horizon,
        len(data) - 1
    )

    for j in range(
        entry_index,
        last + 1
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        if direction == "BUY":

            target_hit = high >= target_price
            stop_hit = low <= stop_price

        else:

            target_hit = low <= target_price
            stop_hit = high >= stop_price

        # Conservative assumption.
        if target_hit and stop_hit:
            return 0

        if target_hit:
            return 1

        if stop_hit:
            return 0

    return 0


def add_targets(data, design):

    target = design["target"]
    stop = design["stop"]
    horizon = design["horizon"]

    buy = []
    sell = []

    for i in range(len(data)):

        buy.append(
            outcome(
                data,
                i,
                "BUY",
                target,
                stop,
                horizon,
            )
        )

        sell.append(
            outcome(
                data,
                i,
                "SELL",
                target,
                stop,
                horizon,
            )
        )

    result = data.copy()

    result["BUY_TARGET"] = buy
    result["SELL_TARGET"] = sell

    result = result.dropna(
        subset=[
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ).copy()

    result["BUY_TARGET"] = (
        result["BUY_TARGET"].astype(int)
    )

    result["SELL_TARGET"] = (
        result["SELL_TARGET"].astype(int)
    )

    return result


def model():

    return RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def simulate(
    data,
    buy_probability,
    sell_probability,
    threshold,
    design,
):

    target = design["target"]
    stop = design["stop"]
    horizon = design["horizon"]

    trades = []

    next_available = 0

    for i in range(len(data)):

        if i < next_available:
            continue

        buy_p = float(
            buy_probability[i]
        )

        sell_p = float(
            sell_probability[i]
        )

        buy_valid = buy_p >= threshold
        sell_valid = sell_p >= threshold

        direction = None

        if buy_valid and sell_valid:

            if buy_p > sell_p:
                direction = "BUY"
            elif sell_p > buy_p:
                direction = "SELL"

        elif buy_valid:
            direction = "BUY"

        elif sell_valid:
            direction = "SELL"

        if direction is None:
            continue

        entry_index = i + 1

        if entry_index >= len(data):
            continue

        entry = float(
            data.iloc[entry_index]["Open"]
        )

        if direction == "BUY":

            target_price = entry * (
                1 + target / 100
            )

            stop_price = entry * (
                1 - stop / 100
            )

        else:

            target_price = entry * (
                1 - target / 100
            )

            stop_price = entry * (
                1 + stop / 100
            )

        last = min(
            entry_index + horizon,
            len(data) - 1
        )

        exit_price = None

        for j in range(
            entry_index,
            last + 1
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            if direction == "BUY":

                target_hit = high >= target_price
                stop_hit = low <= stop_price

            else:

                target_hit = low <= target_price
                stop_hit = high >= stop_price

            if target_hit and stop_hit:

                exit_price = stop_price
                break

            if target_hit:

                exit_price = target_price
                break

            if stop_hit:

                exit_price = stop_price
                break

        if exit_price is None:

            exit_price = float(
                data.iloc[last]["Close"]
            )

        if direction == "BUY":

            pnl = (
                (exit_price - entry)
                / entry
            ) * 100

        else:

            pnl = (
                (entry - exit_price)
                / entry
            ) * 100

        trades.append({
            "direction": direction,
            "pnl": pnl,
        })

        next_available = min(
            i + horizon + 2,
            len(data)
        )

    return trades


def metrics(trades):

    if not trades:
        return {
            "trades": 0,
            "win_rate": 0,
            "pnl": 0,
            "pf": 0,
            "dd": 0,
        }

    pnl = np.array(
        [x["pnl"] for x in trades],
        dtype=float,
    )

    wins = (pnl > 0).sum()

    profit = pnl[pnl > 0].sum()

    loss = abs(
        pnl[pnl < 0].sum()
    )

    pf = (
        profit / loss
        if loss > 0
        else (float("inf") if profit > 0 else 0)
    )

    equity = np.cumsum(pnl)

    peak = np.maximum.accumulate(equity)

    dd = (
        equity - peak
    ).min()

    return {
        "trades": len(trades),
        "win_rate": wins / len(trades) * 100,
        "pnl": pnl.sum(),
        "pf": pf,
        "dd": dd,
    }


def main():

    print("\n" + "=" * 70)
    print("INTRADAY TARGET / HORIZON COMPARISON")
    print("=" * 70)

    raw, features = download_data()

    all_results = []

    for design_number, design in enumerate(
        DESIGNS,
        start=1
    ):

        print("\n" + "=" * 70)

        print(
            f"DESIGN {design_number}"
        )

        print(
            f"Target={design['target']:.2f}% | "
            f"Stop={design['stop']:.2f}% | "
            f"Horizon={design['horizon']} bars"
        )

        data = add_targets(
            raw,
            design
        )

        start = 0
        window = 1

        while True:

            train_end = (
                start + TRAIN_BARS
            )

            validation_end = (
                train_end + VALIDATION_BARS
            )

            test_end = (
                validation_end + TEST_BARS
            )

            if test_end > len(data):
                break

            train = data.iloc[
                start:train_end
            ]

            validation = data.iloc[
                train_end:validation_end
            ]

            test = data.iloc[
                validation_end:test_end
            ]

            buy_model = model()

            sell_model = model()

            buy_model.fit(
                train[features],
                train["BUY_TARGET"]
            )

            sell_model.fit(
                train[features],
                train["SELL_TARGET"]
            )

            # ----------------------------------------------
            # SELECT THRESHOLD ON VALIDATION ONLY
            # ----------------------------------------------

            X_val = validation[features]

            buy_val = (
                buy_model
                .predict_proba(X_val)[:, 1]
            )

            sell_val = (
                sell_model
                .predict_proba(X_val)[:, 1]
            )

            best_threshold = None
            best_validation = None

            for threshold in THRESHOLDS:

                trades = simulate(
                    validation,
                    buy_val,
                    sell_val,
                    threshold,
                    design,
                )

                m = metrics(trades)

                if m["trades"] < 5:
                    continue

                if (
                    best_validation is None
                    or m["pnl"]
                    > best_validation["pnl"]
                ):

                    best_validation = m
                    best_threshold = threshold

            if best_threshold is None:

                start += STEP_BARS
                window += 1
                continue

            # ----------------------------------------------
            # UNSEEN TEST
            # ----------------------------------------------

            X_test = test[features]

            buy_test = (
                buy_model
                .predict_proba(X_test)[:, 1]
            )

            sell_test = (
                sell_model
                .predict_proba(X_test)[:, 1]
            )

            test_trades = simulate(
                test,
                buy_test,
                sell_test,
                best_threshold,
                design,
            )

            test_metrics = metrics(
                test_trades
            )

            print(
                f"\nWindow {window}"
                f" | threshold={best_threshold:.2f}"
                f" | test trades={test_metrics['trades']}"
                f" | win={test_metrics['win_rate']:.1f}%"
                f" | P&L={test_metrics['pnl']:.2f}%"
                f" | PF={test_metrics['pf']:.2f}"
            )

            all_results.append({
                "design": design_number,
                "target": design["target"],
                "stop": design["stop"],
                "horizon": design["horizon"],
                "window": window,
                "threshold": best_threshold,
                "test_trades": test_metrics["trades"],
                "test_win_rate": test_metrics["win_rate"],
                "test_pnl": test_metrics["pnl"],
                "test_pf": test_metrics["pf"],
                "test_dd": test_metrics["dd"],
            })

            start += STEP_BARS
            window += 1

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("FINAL DESIGN COMPARISON")
    print("=" * 70)

    results = pd.DataFrame(
        all_results
    )

    if results.empty:

        print("No results produced.")
        return

    summary = (
        results
        .groupby(
            [
                "design",
                "target",
                "stop",
                "horizon",
            ],
            as_index=False,
        )
        .agg(
            windows=(
                "window",
                "count",
            ),
            total_trades=(
                "test_trades",
                "sum",
            ),
            total_pnl=(
                "test_pnl",
                "sum",
            ),
            avg_pnl=(
                "test_pnl",
                "mean",
            ),
            positive_windows=(
                "test_pnl",
                lambda x: (x > 0).sum(),
            ),
            avg_pf=(
                "test_pf",
                "mean",
            ),
        )
    )

    print(
        summary.to_string(
            index=False
        )
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT,
        index=False
    )

    print(
        f"\nDetailed results saved:"
        f"\n{OUTPUT}"
    )


if __name__ == "__main__":
    main()