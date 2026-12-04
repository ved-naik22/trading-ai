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

SYMBOLS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

TARGET_PCT = 0.75
STOP_PCT = 0.50
HORIZON_DAYS = 2

DEVELOPMENT_PERCENT = 0.70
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
# DOWNLOAD
# ============================================================

def download_data(symbol, name):

    print()
    print("=" * 80)
    print(f"DOWNLOADING {name}")
    print("=" * 80)

    data = yf.download(
        symbol,
        period="5y",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        print(
            f"{name}: no data"
        )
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
        col
        for col in required
        if col not in data.columns
    ]

    if missing:
        print(
            f"{name}: missing {missing}"
        )
        return None

    data = data[required].copy()

    data.index = pd.to_datetime(
        data.index
    )

    data.sort_index(inplace=True)

    print(
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# CREATE SELL TARGET
# ============================================================

def create_sell_target(data):

    """
    SELL = 1 when:

        Entry = next day's open

        -0.75% target is reached before
        +0.50% stop

    Otherwise:

        0 = NO SELL

    Ambiguous candle:
        target and stop both hit
        -> 0

    Horizon:
        2 trading days
    """

    data = data.copy()

    targets = []

    for i in range(len(data)):

        entry_index = i + 1

        if (
            entry_index >= len(data)
            or entry_index + HORIZON_DAYS > len(data)
        ):
            targets.append(np.nan)
            continue

        entry_price = float(
            data.iloc[entry_index]["Open"]
        )

        target_price = (
            entry_price
            * (1 - TARGET_PCT / 100)
        )

        stop_price = (
            entry_price
            * (1 + STOP_PCT / 100)
        )

        result = 0

        for j in range(
            entry_index,
            entry_index + HORIZON_DAYS,
        ):

            high = float(
                data.iloc[j]["High"]
            )

            low = float(
                data.iloc[j]["Low"]
            )

            target_hit = (
                low <= target_price
            )

            stop_hit = (
                high >= stop_price
            )

            # Conservative ambiguity.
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

def prepare_dataset(raw_data):

    data = add_technical_indicators(
        raw_data.copy()
    )

    data = create_sell_target(
        data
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
# PROBABILITY
# ============================================================

def get_sell_probability(
    model,
    X,
):

    probabilities = model.predict_proba(X)

    classes = list(
        model.classes_
    )

    if 1 not in classes:

        return np.zeros(
            len(X)
        )

    sell_index = classes.index(1)

    return probabilities[
        :,
        sell_index,
    ]


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    data,
    index,
):

    entry_index = index + 1

    if (
        entry_index >= len(data)
        or entry_index + HORIZON_DAYS > len(data)
    ):
        return 0.0

    entry_price = float(
        data.iloc[entry_index]["Open"]
    )

    target_price = (
        entry_price
        * (1 - TARGET_PCT / 100)
    )

    stop_price = (
        entry_price
        * (1 + STOP_PCT / 100)
    )

    for j in range(
        entry_index,
        entry_index + HORIZON_DAYS,
    ):

        high = float(
            data.iloc[j]["High"]
        )

        low = float(
            data.iloc[j]["Low"]
        )

        target_hit = (
            low <= target_price
        )

        stop_hit = (
            high >= stop_price
        )

        # Conservative same-candle handling.
        if target_hit and stop_hit:
            return -STOP_PCT

        if stop_hit:
            return -STOP_PCT

        if target_hit:
            return TARGET_PCT

    # Time exit.
    final_close = float(
        data.iloc[
            entry_index + HORIZON_DAYS - 1
        ]["Close"]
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

    win_count = len(wins)

    loss_count = len(losses)

    win_rate = (
        win_count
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
        "wins": win_count,
        "losses": loss_count,
        "win_rate": win_rate,
        "pnl": pnl,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# EVALUATE
# ============================================================

def evaluate(
    data,
    probabilities,
    threshold,
    start_index,
):

    returns = []

    for local_index, probability in enumerate(
        probabilities
    ):

        if probability < threshold:
            continue

        absolute_index = (
            start_index
            + local_index
        )

        result = simulate_trade(
            data,
            absolute_index,
        )

        returns.append(result)

    return calculate_stats(
        returns
    )


# ============================================================
# RUN ONE STOCK
# ============================================================

def run_stock(
    name,
    raw_data,
):

    data = prepare_dataset(
        raw_data
    )

    if len(data) < 500:

        print(
            f"{name}: insufficient data"
        )

        return None

    X = data[
        FEATURE_COLUMNS
    ]

    y = data["Target"]

    # ========================================================
    # DEVELOPMENT / TEST
    # ========================================================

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

    # ========================================================
    # TRAIN / VALIDATION
    # ========================================================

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

    # ========================================================
    # TRAIN
    # ========================================================

    model = create_model()

    model.fit(
        X_train,
        y_train,
    )

    validation_probability = (
        get_sell_probability(
            model,
            X_validation,
        )
    )

    # ========================================================
    # THRESHOLD SELECTION
    # ========================================================

    threshold_results = []

    for threshold in CONFIDENCE_THRESHOLDS:

        stats = evaluate(
            data,
            validation_probability,
            threshold,
            validation_split,
        )

        if (
            stats["trades"]
            >= MIN_VALIDATION_TRADES
        ):

            threshold_results.append(
                (
                    threshold,
                    stats,
                )
            )

    if not threshold_results:

        print(
            f"{name}: no valid threshold"
        )

        return None

    best_threshold, best_validation = max(
        threshold_results,
        key=lambda item: (
            item[1]["pnl"],
            item[1]["profit_factor"],
        ),
    )

    # ========================================================
    # FINAL MODEL
    # ========================================================

    final_model = create_model()

    final_model.fit(
        X_development,
        y_development,
    )

    X_test = X.iloc[
        development_end:
    ]

    test_probability = (
        get_sell_probability(
            final_model,
            X_test,
        )
    )

    test_stats = evaluate(
        data,
        test_probability,
        best_threshold,
        development_end,
    )

    return {
        "stock": name,

        "threshold":
            best_threshold,

        "validation_trades":
            best_validation["trades"],

        "validation_win_rate":
            best_validation["win_rate"],

        "validation_pnl":
            best_validation["pnl"],

        "validation_pf":
            best_validation["profit_factor"],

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

    print()
    print("=" * 80)
    print("MULTI-STOCK DAILY SELL-ONLY TEST")
    print("=" * 80)

    print()
    print(
        f"Target  : {TARGET_PCT:.2f}%"
    )

    print(
        f"Stop    : {STOP_PCT:.2f}%"
    )

    print(
        f"Horizon : {HORIZON_DAYS} days"
    )

    results = []

    # ========================================================
    # RUN ALL STOCKS
    # ========================================================

    for name, symbol in SYMBOLS.items():

        raw_data = download_data(
            symbol,
            name,
        )

        if raw_data is None:
            continue

        result = run_stock(
            name,
            raw_data,
        )

        if result is not None:

            results.append(
                result
            )

            print()
            print(
                f"{name} RESULT"
            )

            print(
                f"Locked threshold : "
                f"{result['threshold']:.2f}"
            )

            print(
                f"Validation      : "
                f"{result['validation_trades']} trades | "
                f"{result['validation_win_rate']:.2f}% | "
                f"{result['validation_pnl']:+.2f}% | "
                f"PF {result['validation_pf']:.3f}"
            )

            print(
                f"FINAL TEST      : "
                f"{result['test_trades']} trades | "
                f"{result['test_win_rate']:.2f}% | "
                f"{result['test_pnl']:+.2f}% | "
                f"PF {result['test_pf']:.3f} | "
                f"DD {result['test_dd']:+.2f}%"
            )

    # ========================================================
    # RESULTS TABLE
    # ========================================================

    if not results:

        print()
        print(
            "No valid results."
        )

        return

    results_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 100)
    print("MULTI-STOCK FINAL TEST")
    print("=" * 100)

    print(
        results_df[
            [
                "stock",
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
    # COMBINED PORTFOLIO
    # ========================================================

    combined_returns = []

    for name, symbol in SYMBOLS.items():

        raw_data = download_data(
            symbol,
            name,
        )

        if raw_data is None:
            continue

        data = prepare_dataset(
            raw_data
        )

        result_row = results_df[
            results_df["stock"] == name
        ]

        if result_row.empty:
            continue

        threshold = float(
            result_row.iloc[0]["threshold"]
        )

        X = data[
            FEATURE_COLUMNS
        ]

        y = data["Target"]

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

        X_test = X.iloc[
            development_end:
        ]

        final_model = create_model()

        final_model.fit(
            X_development,
            y_development,
        )

        probabilities = (
            get_sell_probability(
                final_model,
                X_test,
            )
        )

        for local_index, probability in enumerate(
            probabilities
        ):

            if probability < threshold:
                continue

            absolute_index = (
                development_end
                + local_index
            )

            result = simulate_trade(
                data,
                absolute_index,
            )

            combined_returns.append(
                result
            )

    combined_stats = calculate_stats(
        combined_returns
    )

    print()
    print("=" * 100)
    print("COMBINED PORTFOLIO")
    print("=" * 100)

    print(
        f"Trades          : "
        f"{combined_stats['trades']}"
    )

    print(
        f"Win rate        : "
        f"{combined_stats['win_rate']:.2f}%"
    )

    print(
        f"P&L             : "
        f"{combined_stats['pnl']:+.2f}%"
    )

    print(
        f"Profit factor   : "
        f"{combined_stats['profit_factor']:.3f}"
    )

    print(
        f"Max drawdown    : "
        f"{combined_stats['max_drawdown']:+.2f}%"
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "daily_sell_multi_stock_results.csv"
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