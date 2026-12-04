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

# We test different trade definitions.
#
# target %, stop %, horizon in trading days
#
# Example:
# (0.75, 0.50, 3)
#
# means:
# target = +0.75%
# stop   = -0.50%
# horizon = 3 days

SCENARIOS = [
    (0.50, 0.50, 2),
    (0.75, 0.50, 2),
    (1.00, 0.50, 2),

    (0.50, 0.50, 3),
    (0.75, 0.50, 3),
    (1.00, 0.50, 3),

    (0.75, 0.75, 3),
    (1.00, 0.75, 3),

    (1.00, 0.50, 5),
    (1.25, 0.50, 5),
    (1.50, 0.75, 5),

    (1.00, 1.00, 5),
    (1.50, 1.00, 5),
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
# MODEL SETTINGS
# ============================================================

DEVELOPMENT_PERCENT = 0.70
VALIDATION_PERCENT = 0.30

MIN_VALIDATION_TRADES = 20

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
# DOWNLOAD DAILY DATA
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
            "Could not download HDFCBANK data."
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

    data.index = pd.to_datetime(
        data.index
    )

    data.sort_index(inplace=True)

    print(
        f"Raw rows: {len(data)}"
    )

    return data


# ============================================================
# CREATE TARGET FOR ONE SCENARIO
# ============================================================

def create_target(
    data,
    target_pct,
    stop_pct,
    horizon,
):

    """
    Creates mutually-exclusive targets:

    0 = NO TRADE
    1 = BUY
    2 = SELL

    Entry = next day's OPEN.

    BUY:
        target +target_pct
        stop   -stop_pct

    SELL:
        target -target_pct
        stop   +stop_pct

    If target and stop are both hit on the
    same candle -> NO TRADE.

    If neither target is reached -> NO TRADE.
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

        buy_target = (
            entry_price
            * (1 + target_pct / 100)
        )

        buy_stop = (
            entry_price
            * (1 - stop_pct / 100)
        )

        sell_target = (
            entry_price
            * (1 - target_pct / 100)
        )

        sell_stop = (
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

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            # ------------------------------------------------
            # Ambiguous candle
            # ------------------------------------------------

            if (
                buy_target_hit
                and buy_stop_hit
            ):
                result = 0
                break

            if (
                sell_target_hit
                and sell_stop_hit
            ):
                result = 0
                break

            # ------------------------------------------------
            # BUY
            # ------------------------------------------------

            if buy_target_hit:
                result = 1
                break

            # ------------------------------------------------
            # SELL
            # ------------------------------------------------

            if sell_target_hit:
                result = 2
                break

        targets.append(result)

    data["Target"] = targets

    return data


# ============================================================
# PREPARE DATA
# ============================================================

def prepare_dataset(
    data,
    target_pct,
    stop_pct,
    horizon,
):

    working = add_technical_indicators(
        data.copy()
    )

    working = create_target(
        working,
        target_pct,
        stop_pct,
        horizon,
    )

    working = working.dropna(
        subset=FEATURE_COLUMNS + ["Target"]
    )

    working["Target"] = (
        working["Target"].astype(int)
    )

    return working


# ============================================================
# RANDOM FOREST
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
# PROBABILITIES
# ============================================================

def get_probabilities(
    model,
    X,
):

    probabilities = model.predict_proba(X)

    result = {
        "BUY": np.zeros(len(X)),
        "SELL": np.zeros(len(X)),
        "NO_TRADE": np.zeros(len(X)),
    }

    for i, class_value in enumerate(
        model.classes_
    ):

        if class_value == 0:
            result["NO_TRADE"] = (
                probabilities[:, i]
            )

        elif class_value == 1:
            result["BUY"] = (
                probabilities[:, i]
            )

        elif class_value == 2:
            result["SELL"] = (
                probabilities[:, i]
            )

    return result


# ============================================================
# GENERATE SIGNAL
# ============================================================

def generate_signals(
    probabilities,
    threshold,
):

    signals = []

    for buy_probability, sell_probability in zip(
        probabilities["BUY"],
        probabilities["SELL"],
    ):

        if (
            buy_probability >= threshold
            and buy_probability > sell_probability
        ):

            signals.append(1)

        elif (
            sell_probability >= threshold
            and sell_probability > buy_probability
        ):

            signals.append(2)

        else:

            signals.append(0)

    return np.array(
        signals,
        dtype=int,
    )


# ============================================================
# SIMULATE TRADE
# ============================================================

def simulate_trade(
    data,
    index,
    signal,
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

    if signal == 1:

        target_price = (
            entry_price
            * (1 + target_pct / 100)
        )

        stop_price = (
            entry_price
            * (1 - stop_pct / 100)
        )

    elif signal == 2:

        target_price = (
            entry_price
            * (1 - target_pct / 100)
        )

        stop_price = (
            entry_price
            * (1 + stop_pct / 100)
        )

    else:

        return 0.0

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

        if signal == 1:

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
        # if both happen on the same candle,
        # assume stop happened first.

        if target_hit and stop_hit:
            return -stop_pct

        if stop_hit:
            return -stop_pct

        if target_hit:
            return target_pct

    # If neither target nor stop was reached,
    # calculate return at final candle close.

    final_close = float(
        data.iloc[
            entry_index + horizon - 1
        ]["Close"]
    )

    if signal == 1:

        return (
            (final_close - entry_price)
            / entry_price
            * 100
        )

    else:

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
# EVALUATE SIGNALS
# ============================================================

def evaluate(
    data,
    signals,
    start_index,
    target_pct,
    stop_pct,
    horizon,
):

    returns = []

    directions = []

    for local_index, signal in enumerate(
        signals
    ):

        if signal == 0:
            continue

        absolute_index = (
            start_index
            + local_index
        )

        result = simulate_trade(
            data,
            absolute_index,
            signal,
            target_pct,
            stop_pct,
            horizon,
        )

        returns.append(result)

        directions.append(
            signal
        )

    stats = calculate_stats(
        returns
    )

    return stats


# ============================================================
# TEST ONE SCENARIO
# ============================================================

def run_scenario(
    raw_data,
    target_pct,
    stop_pct,
    horizon,
):

    data = prepare_dataset(
        raw_data,
        target_pct,
        stop_pct,
        horizon,
    )

    if len(data) < 500:

        return None

    X = data[
        FEATURE_COLUMNS
    ]

    y = data["Target"]

    # --------------------------------------------------------
    # DEVELOPMENT / FINAL TEST
    # --------------------------------------------------------

    development_end = int(
        len(data)
        * DEVELOPMENT_PERCENT
    )

    development_data = data.iloc[
        :development_end
    ]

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
        len(development_data)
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

    validation_probabilities = (
        get_probabilities(
            model,
            X_validation,
        )
    )

    validation_start = (
        validation_split
    )

    # --------------------------------------------------------
    # FIND BEST THRESHOLD
    # --------------------------------------------------------

    validation_candidates = []

    for threshold in CONFIDENCE_THRESHOLDS:

        signals = generate_signals(
            validation_probabilities,
            threshold,
        )

        stats = evaluate(
            data,
            signals,
            validation_start,
            target_pct,
            stop_pct,
            horizon,
        )

        if (
            stats["trades"]
            >= MIN_VALIDATION_TRADES
        ):

            validation_candidates.append(
                (
                    threshold,
                    stats,
                )
            )

    if not validation_candidates:

        return None

    best_threshold, best_validation = max(
        validation_candidates,
        key=lambda x: (
            x[1]["pnl"],
            x[1]["profit_factor"],
        ),
    )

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

    test_probabilities = (
        get_probabilities(
            final_model,
            X_test,
        )
    )

    test_signals = generate_signals(
        test_probabilities,
        best_threshold,
    )

    test_stats = evaluate(
        data,
        test_signals,
        development_end,
        target_pct,
        stop_pct,
        horizon,
    )

    return {
        "target": target_pct,
        "stop": stop_pct,
        "horizon": horizon,
        "rows": len(data),
        "threshold": best_threshold,
        "validation_trades": (
            best_validation["trades"]
        ),
        "validation_win_rate": (
            best_validation["win_rate"]
        ),
        "validation_pnl": (
            best_validation["pnl"]
        ),
        "validation_pf": (
            best_validation["profit_factor"]
        ),
        "test_trades": (
            test_stats["trades"]
        ),
        "test_win_rate": (
            test_stats["win_rate"]
        ),
        "test_pnl": (
            test_stats["pnl"]
        ),
        "test_pf": (
            test_stats["profit_factor"]
        ),
        "test_dd": (
            test_stats["max_drawdown"]
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    raw_data = download_data()

    print()
    print("=" * 80)
    print("DAILY HDFCBANK HORIZON / TARGET-STOP TEST")
    print("=" * 80)

    print()
    print(
        "Each scenario uses the same chronological "
        "validation/test methodology."
    )

    print()
    print(
        "Target | Stop | Days | "
        "Val Trades | Val P&L | "
        "Test Trades | Test Win | Test P&L | Test PF | Test DD"
    )

    print("-" * 120)

    results = []

    for (
        target_pct,
        stop_pct,
        horizon,
    ) in SCENARIOS:

        result = run_scenario(
            raw_data,
            target_pct,
            stop_pct,
            horizon,
        )

        if result is None:

            print(
                f"{target_pct:6.2f} | "
                f"{stop_pct:4.2f} | "
                f"{horizon:4d} | "
                f"INSUFFICIENT DATA"
            )

            continue

        results.append(result)

        print(
            f"{target_pct:6.2f} | "
            f"{stop_pct:4.2f} | "
            f"{horizon:4d} | "
            f"{result['validation_trades']:10d} | "
            f"{result['validation_pnl']:+8.2f}% | "
            f"{result['test_trades']:11d} | "
            f"{result['test_win_rate']:8.2f}% | "
            f"{result['test_pnl']:+9.2f}% | "
            f"{result['test_pf']:7.3f} | "
            f"{result['test_dd']:+8.2f}%"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    if not results:

        print()
        print(
            "No valid scenarios."
        )

        return

    results_df = pd.DataFrame(
        results
    )

    output_file = (
        PROJECT_ROOT
        / "data"
        / "options"
        / "historical"
        / "hdfcbank_daily_horizon_results.csv"
    )

    results_df.to_csv(
        output_file,
        index=False,
    )

    # ========================================================
    # IMPORTANT SUMMARY
    # ========================================================

    print()
    print("=" * 80)
    print("SCENARIOS WITH POSITIVE FINAL TEST P&L")
    print("=" * 80)

    positive = results_df[
        results_df["test_pnl"] > 0
    ].copy()

    if positive.empty:

        print(
            "NONE"
        )

    else:

        positive = positive.sort_values(
            by="test_pnl",
            ascending=False,
        )

        print(
            positive[
                [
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