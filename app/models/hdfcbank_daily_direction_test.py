from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))

from app.analysis.indicators import add_technical_indicators


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "HDFCBANK.NS"

# The two setups that survived the previous experiment.
SCENARIOS = [
    {
        "name": "A",
        "target": 0.75,
        "stop": 0.50,
        "horizon": 2,
    },
    {
        "name": "B",
        "target": 1.00,
        "stop": 0.50,
        "horizon": 3,
    },
]

# 70% development / 30% untouched test.
DEVELOPMENT_PERCENT = 0.70

# Development portion:
# 70% training / 30% validation.
VALIDATION_PERCENT = 0.30

MIN_VALIDATION_TRADES = 10

CONFIDENCE_THRESHOLDS = [
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]


# ============================================================
# FEATURES
# ============================================================

FEATURE_COLUMNS = [
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ROC_10",
    "ATR_14",
    "ATR_Percent",
    "BB_Width",
    "BB_Position",
    "Volatility_20D",
    "Volume_Ratio",
    "OBV",
    "Price_vs_SMA20",
    "Price_vs_SMA50",
    "Price_vs_SMA200",
    "Price_vs_EMA20",
    "EMA9_vs_EMA20",
    "EMA20_vs_EMA50",
    "SMA50_vs_SMA200",
]


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data():

    print("=" * 80)
    print("DOWNLOADING HDFCBANK DAILY DATA")
    print("=" * 80)

    data = yf.download(
        SYMBOL,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise RuntimeError(
            "Could not download HDFCBANK daily data."
        )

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
        col
        for col in required
        if col not in data.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns: {missing}"
        )

    data = data[required].copy()

    data.index = pd.to_datetime(data.index)

    data.sort_index(inplace=True)

    print(
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# CREATE DIRECTION TARGET
# ============================================================

def create_target(
    data,
    target_pct,
    stop_pct,
    horizon,
    direction,
):
    """
    Creates a binary target for ONE direction.

    BUY:
        1 = BUY target reached before BUY stop
        0 = otherwise

    SELL:
        1 = SELL target reached before SELL stop
        0 = otherwise

    Entry = next day's OPEN.

    Ambiguous candle:
        target and stop both hit
        -> 0

    This allows us to test BUY and SELL independently.
    """

    data = data.copy()

    targets = []

    for i in range(len(data)):

        entry_index = i + 1

        if (
            entry_index >= len(data)
            or entry_index + horizon > len(data)
        ):
            targets.append(np.nan)
            continue

        entry_price = float(
            data.iloc[entry_index]["Open"]
        )

        if direction == "BUY":

            target_price = (
                entry_price
                * (1 + target_pct / 100)
            )

            stop_price = (
                entry_price
                * (1 - stop_pct / 100)
            )

        else:

            target_price = (
                entry_price
                * (1 - target_pct / 100)
            )

            stop_price = (
                entry_price
                * (1 + stop_pct / 100)
            )

        result = 0

        for j in range(
            entry_index,
            entry_index + horizon,
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            if direction == "BUY":

                target_hit = (
                    high >= target_price
                )

                stop_hit = (
                    low <= stop_price
                )

            else:

                target_hit = (
                    low <= target_price
                )

                stop_hit = (
                    high >= stop_price
                )

            # Conservative ambiguity handling.
            if target_hit and stop_hit:

                result = 0
                break

            if stop_hit:

                result = 0
                break

            if target_hit:

                result = 1
                break

        targets.append(result)

    data["Target"] = targets

    return data


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_dataset(
    raw_data,
    target_pct,
    stop_pct,
    horizon,
    direction,
):

    data = add_technical_indicators(
        raw_data.copy()
    )

    data = create_target(
        data,
        target_pct,
        stop_pct,
        horizon,
        direction,
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    data["Target"] = (
        data["Target"].astype(int)
    )

    return data


# ============================================================
# MODEL
# ============================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    )


# ============================================================
# SIMULATE ONE TRADE
# ============================================================

def simulate_trade(
    data,
    index,
    direction,
    target_pct,
    stop_pct,
    horizon,
):

    entry_index = index + 1

    if (
        entry_index >= len(data)
        or entry_index + horizon > len(data)
    ):
        return 0.0

    entry_price = float(
        data.iloc[entry_index]["Open"]
    )

    if direction == "BUY":

        target_price = (
            entry_price
            * (1 + target_pct / 100)
        )

        stop_price = (
            entry_price
            * (1 - stop_pct / 100)
        )

    else:

        target_price = (
            entry_price
            * (1 - target_pct / 100)
        )

        stop_price = (
            entry_price
            * (1 + stop_pct / 100)
        )

    for j in range(
        entry_index,
        entry_index + horizon,
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        if direction == "BUY":

            target_hit = (
                high >= target_price
            )

            stop_hit = (
                low <= stop_price
            )

        else:

            target_hit = (
                low <= target_price
            )

            stop_hit = (
                high >= stop_price
            )

        # Conservative:
        # if both occur on same candle,
        # assume stop first.
        if target_hit and stop_hit:

            return -stop_pct

        if stop_hit:

            return -stop_pct

        if target_hit:

            return target_pct

    # Neither target nor stop.
    # Exit at final close.

    final_close = float(
        data.iloc[
            entry_index + horizon - 1
        ]["Close"]
    )

    if direction == "BUY":

        return (
            (final_close - entry_price)
            / entry_price
            * 100
        )

    return (
        (entry_price - final_close)
        / entry_price
        * 100
    )


# ============================================================
# STATISTICS
# ============================================================

def calculate_stats(
    returns
):

    returns = list(returns)

    if not returns:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    series = pd.Series(
        returns,
        dtype=float,
    )

    wins = series[
        series > 0
    ]

    losses = series[
        series < 0
    ]

    trades = len(series)

    wins_count = len(wins)

    losses_count = len(losses)

    win_rate = (
        wins_count
        / trades
        * 100
    )

    pnl = series.sum()

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    else:

        profit_factor = float("inf")

    equity = series.cumsum()

    peak = equity.cummax()

    drawdown = (
        equity - peak
    )

    max_drawdown = drawdown.min()

    return {
        "trades": trades,
        "wins": wins_count,
        "losses": losses_count,
        "win_rate": win_rate,
        "pnl": pnl,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# GET POSITIVE-CLASS PROBABILITY
# ============================================================

def get_success_probability(
    model,
    X,
):

    probabilities = model.predict_proba(X)

    positive_index = list(
        model.classes_
    ).index(1)

    return probabilities[
        :,
        positive_index,
    ]


# ============================================================
# GENERATE SIGNALS
# ============================================================

def generate_signals(
    probabilities,
    threshold,
):

    return (
        probabilities >= threshold
    ).astype(int)


# ============================================================
# EVALUATE ONE DIRECTION
# ============================================================

def evaluate_direction(
    data,
    signals,
    start_index,
    direction,
    target_pct,
    stop_pct,
    horizon,
):

    returns = []

    for local_index, signal in enumerate(
        signals
    ):

        if signal != 1:
            continue

        absolute_index = (
            start_index
            + local_index
        )

        result = simulate_trade(
            data,
            absolute_index,
            direction,
            target_pct,
            stop_pct,
            horizon,
        )

        returns.append(result)

    return calculate_stats(
        returns
    )


# ============================================================
# RUN ONE DIRECTION
# ============================================================

def run_direction(
    raw_data,
    target_pct,
    stop_pct,
    horizon,
    direction,
):

    data = prepare_dataset(
        raw_data,
        target_pct,
        stop_pct,
        horizon,
        direction,
    )

    if len(data) < 500:

        return None

    X = data[
        FEATURE_COLUMNS
    ]

    y = data["Target"]

    # --------------------------------------------------------
    # DEVELOPMENT / TEST
    # --------------------------------------------------------

    development_end = int(
        len(data)
        * DEVELOPMENT_PERCENT
    )

    X_development = X.iloc[
        :development_end
    ]

    y_development = y.iloc[
        :development_end
    ]

    # --------------------------------------------------------
    # TRAIN / VALIDATION
    # --------------------------------------------------------

    validation_split = int(
        len(X_development)
        * (1 - VALIDATION_PERCENT)
    )

    X_train = X_development.iloc[
        :validation_split
    ]

    y_train = y_development.iloc[
        :validation_split
    ]

    X_validation = X_development.iloc[
        validation_split:
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    validation_probability = (
        get_success_probability(
            model,
            X_validation,
        )
    )

    # --------------------------------------------------------
    # THRESHOLD VALIDATION
    # --------------------------------------------------------

    best_threshold = None

    best_stats = None

    for threshold in CONFIDENCE_THRESHOLDS:

        signals = generate_signals(
            validation_probability,
            threshold,
        )

        stats = evaluate_direction(
            data,
            signals,
            validation_split,
            direction,
            target_pct,
            stop_pct,
            horizon,
        )

        if (
            stats["trades"]
            < MIN_VALIDATION_TRADES
        ):
            continue

        if best_stats is None:

            best_threshold = threshold

            best_stats = stats

        elif (
            stats["pnl"]
            > best_stats["pnl"]
        ):

            best_threshold = threshold

            best_stats = stats

    if best_stats is None:

        return None

    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    final_model = create_model()

    final_model.fit(
        X_development,
        y_development,
    )

    X_test = X.iloc[
        development_end:
    ]

    test_probability = (
        get_success_probability(
            final_model,
            X_test,
        )
    )

    test_signals = generate_signals(
        test_probability,
        best_threshold,
    )

    test_stats = evaluate_direction(
        data,
        test_signals,
        development_end,
        direction,
        target_pct,
        stop_pct,
        horizon,
    )

    return {
        "direction": direction,
        "target": target_pct,
        "stop": stop_pct,
        "horizon": horizon,
        "threshold": best_threshold,

        "validation_trades":
            best_stats["trades"],

        "validation_win_rate":
            best_stats["win_rate"],

        "validation_pnl":
            best_stats["pnl"],

        "validation_pf":
            best_stats["profit_factor"],

        "test_trades":
            test_stats["trades"],

        "test_win_rate":
            test_stats["win_rate"],

        "test_pnl":
            test_stats["pnl"],

        "test_pf":
            test_stats["profit_factor"],

        "test_dd":
            test_stats["max_drawdown"],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    raw_data = download_data()

    print()
    print("=" * 80)
    print("HDFCBANK BUY vs SELL DIRECTION TEST")
    print("=" * 80)

    results = []

    for scenario in SCENARIOS:

        print()
        print(
            f"SCENARIO {scenario['name']}"
        )

        print(
            f"Target : "
            f"{scenario['target']:.2f}%"
        )

        print(
            f"Stop   : "
            f"{scenario['stop']:.2f}%"
        )

        print(
            f"Horizon: "
            f"{scenario['horizon']} days"
        )

        for direction in [
            "BUY",
            "SELL",
        ]:

            print()
            print(
                f"Testing {direction}..."
            )

            result = run_direction(
                raw_data,
                scenario["target"],
                scenario["stop"],
                scenario["horizon"],
                direction,
            )

            if result is None:

                print(
                    "Insufficient trades/data."
                )

                continue

            results.append(
                result
            )

            print(
                f"Threshold      : "
                f"{result['threshold']:.2f}"
            )

            print(
                f"Validation     : "
                f"{result['validation_trades']} trades | "
                f"{result['validation_win_rate']:.2f}% | "
                f"{result['validation_pnl']:+.2f}% | "
                f"PF {result['validation_pf']:.3f}"
            )

            print(
                f"FINAL TEST     : "
                f"{result['test_trades']} trades | "
                f"{result['test_win_rate']:.2f}% | "
                f"{result['test_pnl']:+.2f}% | "
                f"PF {result['test_pf']:.3f} | "
                f"DD {result['test_dd']:+.2f}%"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 80)
    print("BUY vs SELL FINAL TEST SUMMARY")
    print("=" * 80)

    if not results:

        print(
            "No valid results."
        )

        return

    results_df = pd.DataFrame(
        results
    )

    print(
        results_df[
            [
                "direction",
                "target",
                "stop",
                "horizon",
                "threshold",
                "test_trades",
                "test_win_rate",
                "test_pnl",
                "test_pf",
                "test_dd",
            ]
        ].to_string(
            index=False
        )
    )

    # ========================================================
    # POSITIVE TEST RESULTS
    # ========================================================

    print()
    print("=" * 80)
    print("POSITIVE FINAL TEST RESULTS")
    print("=" * 80)

    positive = results_df[
        results_df["test_pnl"] > 0
    ]

    if positive.empty:

        print(
            "NONE"
        )

    else:

        print(
            positive[
                [
                    "direction",
                    "target",
                    "stop",
                    "horizon",
                    "threshold",
                    "test_trades",
                    "test_win_rate",
                    "test_pnl",
                    "test_pf",
                    "test_dd",
                ]
            ].to_string(
                index=False
            )
        )

    # ========================================================
    # SAVE
    # ========================================================

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_daily_direction_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        "Results saved to:"
    )

    print(output_file)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()