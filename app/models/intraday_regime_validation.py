"""
Walk-forward regime-filter validation.

Base strategy:
    Target = 0.20%
    Stop   = 0.15%
    Horizon = 3 bars

Filters:
    NONE
    TREND
    VOLATILITY
    MOMENTUM

Threshold is selected on validation only.
Final test remains unseen.
"""

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


SYMBOL = "HDFCBANK.NS"
INTERVAL = "5m"
PERIOD = "1mo"

TARGET = 0.20
STOP = 0.15
HORIZON = 3

TRAIN_BARS = 500
VALIDATION_BARS = 150
TEST_BARS = 150
STEP_BARS = 100

THRESHOLDS = [0.50, 0.55, 0.60, 0.65]

FILTERS = [
    "NONE",
    "TREND",
    "VOLATILITY",
    "MOMENTUM",
]


def download_data():

    print("\nDownloading data...")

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

    data = add_technical_indicators(data)

    features = [
        c for c in INTRADAY_FEATURE_COLUMNS
        if c in data.columns
    ]

    data = data.dropna(
        subset=features
    ).copy()

    print(f"Raw rows: {len(data)}")
    print(f"Usable rows: {len(data)}")

    return data, features


def make_targets(data):

    data = data.copy()

    buy_target = []
    sell_target = []

    for i in range(len(data)):

        entry_index = i + 1

        if entry_index >= len(data):

            buy_target.append(np.nan)
            sell_target.append(np.nan)
            continue

        entry = float(
            data.iloc[entry_index]["Open"]
        )

        buy_tp = entry * (1 + TARGET / 100)
        buy_sl = entry * (1 - STOP / 100)

        sell_tp = entry * (1 - TARGET / 100)
        sell_sl = entry * (1 + STOP / 100)

        buy_result = 0
        sell_result = 0

        last = min(
            entry_index + HORIZON,
            len(data) - 1
        )

        for j in range(
            entry_index,
            last + 1
        ):

            high = float(data.iloc[j]["High"])
            low = float(data.iloc[j]["Low"])

            # BUY
            buy_tp_hit = high >= buy_tp
            buy_sl_hit = low <= buy_sl

            if buy_tp_hit and buy_sl_hit:
                buy_result = 0
                break

            if buy_tp_hit:
                buy_result = 1
                break

            if buy_sl_hit:
                buy_result = 0
                break

        for j in range(
            entry_index,
            last + 1
        ):

            high = float(data.iloc[j]["High"])
            low = float(data.iloc[j]["Low"])

            # SELL
            sell_tp_hit = low <= sell_tp
            sell_sl_hit = high >= sell_sl

            if sell_tp_hit and sell_sl_hit:
                sell_result = 0
                break

            if sell_tp_hit:
                sell_result = 1
                break

            if sell_sl_hit:
                sell_result = 0
                break

        buy_target.append(buy_result)
        sell_target.append(sell_result)

    data["BUY_TARGET"] = buy_target
    data["SELL_TARGET"] = sell_target

    data = data.dropna(
        subset=[
            "BUY_TARGET",
            "SELL_TARGET",
        ]
    ).copy()

    data["BUY_TARGET"] = data["BUY_TARGET"].astype(int)
    data["SELL_TARGET"] = data["SELL_TARGET"].astype(int)

    return data


def make_model():

    return RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def filter_mask(data, filter_name, direction):

    mask = np.ones(
        len(data),
        dtype=bool
    )

    if filter_name == "NONE":
        return mask

    if filter_name == "TREND":

        if direction == "BUY":

            mask &= (
                data["EMA9_vs_EMA20"] > 0
            )

            mask &= (
                data["Price_vs_EMA20"] > 0
            )

        else:

            mask &= (
                data["EMA9_vs_EMA20"] < 0
            )

            mask &= (
                data["Price_vs_EMA20"] < 0
            )

    elif filter_name == "VOLATILITY":

        # Avoid extremely low-volatility bars.
        median_atr = data["ATR_Percent"].median()

        mask &= (
            data["ATR_Percent"]
            >= median_atr
        )

    elif filter_name == "MOMENTUM":

        if direction == "BUY":

            mask &= (
                data["RSI_14"] > 50
            )

            mask &= (
                data["ROC_10"] > 0
            )

        else:

            mask &= (
                data["RSI_14"] < 50
            )

            mask &= (
                data["ROC_10"] < 0
            )

    return mask


def simulate(
    data,
    buy_prob,
    sell_prob,
    threshold,
    filter_name,
):

    trades = []

    next_available = 0

    for i in range(len(data)):

        if i < next_available:
            continue

        buy_p = float(
            buy_prob[i]
        )

        sell_p = float(
            sell_prob[i]
        )

        candidates = []

        if buy_p >= threshold:

            if filter_mask(
                data.iloc[[i]],
                filter_name,
                "BUY"
            )[0]:

                candidates.append(
                    ("BUY", buy_p)
                )

        if sell_p >= threshold:

            if filter_mask(
                data.iloc[[i]],
                filter_name,
                "SELL"
            )[0]:

                candidates.append(
                    ("SELL", sell_p)
                )

        if not candidates:
            continue

        candidates.sort(
            key=lambda x: x[1],
            reverse=True
        )

        direction = candidates[0][0]

        entry_index = i + 1

        if entry_index >= len(data):
            continue

        entry = float(
            data.iloc[entry_index]["Open"]
        )

        if direction == "BUY":

            target_price = (
                entry * (1 + TARGET / 100)
            )

            stop_price = (
                entry * (1 - STOP / 100)
            )

        else:

            target_price = (
                entry * (1 - TARGET / 100)
            )

            stop_price = (
                entry * (1 + STOP / 100)
            )

        last = min(
            entry_index + HORIZON,
            len(data) - 1
        )

        pnl = None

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

                tp_hit = high >= target_price
                sl_hit = low <= stop_price

            else:

                tp_hit = low <= target_price
                sl_hit = high >= stop_price

            if tp_hit and sl_hit:

                pnl = -STOP
                break

            if tp_hit:

                pnl = TARGET
                break

            if sl_hit:

                pnl = -STOP
                break

        if pnl is None:

            close = float(
                data.iloc[last]["Close"]
            )

            if direction == "BUY":

                pnl = (
                    (close - entry)
                    / entry
                    * 100
                )

            else:

                pnl = (
                    (entry - close)
                    / entry
                    * 100
                )

        trades.append(
            {
                "direction": direction,
                "pnl": pnl,
            }
        )

        next_available = min(
            i + HORIZON + 2,
            len(data)
        )

    return trades


def metrics(trades):

    if not trades:

        return {
            "trades": 0,
            "win": 0,
            "pnl": 0,
            "pf": 0,
            "dd": 0,
        }

    pnl = np.array(
        [x["pnl"] for x in trades]
    )

    wins = pnl[pnl > 0].sum()
    losses = abs(
        pnl[pnl < 0].sum()
    )

    pf = (
        wins / losses
        if losses > 0
        else 0
    )

    equity = np.cumsum(pnl)

    peak = np.maximum.accumulate(
        equity
    )

    dd = (
        equity - peak
    ).min()

    return {
        "trades": len(trades),
        "win": (
            (pnl > 0).sum()
            / len(pnl)
            * 100
        ),
        "pnl": pnl.sum(),
        "pf": pf,
        "dd": dd,
    }


def main():

    print("\n" + "=" * 70)
    print("INTRADAY REGIME FILTER WALK-FORWARD TEST")
    print("=" * 70)

    raw, features = download_data()

    data = make_targets(raw)

    results = []

    for filter_name in FILTERS:

        print("\n" + "=" * 70)
        print(f"FILTER: {filter_name}")
        print("=" * 70)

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

            buy_model = make_model()
            sell_model = make_model()

            buy_model.fit(
                train[features],
                train["BUY_TARGET"]
            )

            sell_model.fit(
                train[features],
                train["SELL_TARGET"]
            )

            buy_val = buy_model.predict_proba(
                validation[features]
            )[:, 1]

            sell_val = sell_model.predict_proba(
                validation[features]
            )[:, 1]

            best_threshold = None
            best_validation = None

            for threshold in THRESHOLDS:

                validation_trades = simulate(
                    validation,
                    buy_val,
                    sell_val,
                    threshold,
                    filter_name,
                )

                m = metrics(
                    validation_trades
                )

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

            buy_test = buy_model.predict_proba(
                test[features]
            )[:, 1]

            sell_test = sell_model.predict_proba(
                test[features]
            )[:, 1]

            test_trades = simulate(
                test,
                buy_test,
                sell_test,
                best_threshold,
                filter_name,
            )

            m = metrics(
                test_trades
            )

            print(
                f"Window {window}"
                f" | threshold={best_threshold:.2f}"
                f" | trades={m['trades']}"
                f" | win={m['win']:.1f}%"
                f" | P&L={m['pnl']:.2f}%"
                f" | PF={m['pf']:.2f}"
                f" | DD={m['dd']:.2f}%"
            )

            results.append(
                {
                    "filter": filter_name,
                    "window": window,
                    "threshold": best_threshold,
                    "trades": m["trades"],
                    "win": m["win"],
                    "pnl": m["pnl"],
                    "pf": m["pf"],
                    "dd": m["dd"],
                }
            )

            start += STEP_BARS
            window += 1

    result_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("FINAL FILTER COMPARISON")
    print("=" * 70)

    summary = (
        result_df
        .groupby("filter")
        .agg(
            windows=("window", "count"),
            total_trades=("trades", "sum"),
            total_pnl=("pnl", "sum"),
            avg_pnl=("pnl", "mean"),
            positive_windows=(
                "pnl",
                lambda x: (x > 0).sum()
            ),
            avg_pf=("pf", "mean"),
        )
        .reset_index()
    )

    print(
        summary.to_string(
            index=False
        )
    )

    output = (
        "data/intraday/"
        "intraday_regime_results.csv"
    )

    result_df.to_csv(
        output,
        index=False
    )

    print(
        f"\nSaved detailed results:"
        f"\n{output}"
    )


if __name__ == "__main__":
    main()