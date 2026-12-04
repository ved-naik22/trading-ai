from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


# ============================================================
# CONFIG
# ============================================================

SYMBOLS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

# LOCKED confidence thresholds from previous experiment.
LOCKED_THRESHOLDS = {
    "HDFCBANK": 0.55,
    "ICICIBANK": 0.65,
    "SBIN": 0.70,
    "RELIANCE": 0.50,
    "INFY": 0.60,
    "TCS": 0.50,
}

# SELL target / stop / horizon
TARGET_PCT = 0.0075
STOP_PCT = 0.0050
HORIZON_BARS = 3

# Walk-forward
TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100

# Random Forest
N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8
RANDOM_STATE = 42
N_JOBS = 2

# Minimum number of validation trades required
MIN_VALIDATION_TRADES = 20

# Candidate filters.
#
# These are intentionally simple and interpretable.
#
# ATR_PERCENT:
#   Require enough volatility for a 0.75% target to be realistic.
#
# VOLUME_RATIO:
#   Require stronger-than-normal volume.
#
# BB_POSITION:
#   For a SELL, prefer price toward the upper part
#   of the Bollinger Band range.
#
# RSI:
#   Test whether avoiding extremely weak/oversold conditions
#   improves SELL entries.
#
# COMBINED:
#   Require several conditions simultaneously.
FILTERS = {
    "BASELINE": {},

    "ATR_0.20": {
        "ATR_Percent": 0.20,
    },

    "ATR_0.30": {
        "ATR_Percent": 0.30,
    },

    "ATR_0.40": {
        "ATR_Percent": 0.40,
    },

    "VOL_1.00": {
        "Volume_Ratio": 1.00,
    },

    "VOL_1.20": {
        "Volume_Ratio": 1.20,
    },

    "VOL_1.50": {
        "Volume_Ratio": 1.50,
    },

    "BB_0.60": {
        "BB_Position": 0.60,
    },

    "BB_0.70": {
        "BB_Position": 0.70,
    },

    "BB_0.80": {
        "BB_Position": 0.80,
    },

    "RSI_45": {
        "RSI_14": 45.0,
    },

    "RSI_50": {
        "RSI_14": 50.0,
    },

    "RSI_55": {
        "RSI_14": 55.0,
    },

    "ATR20_VOL120": {
        "ATR_Percent": 0.20,
        "Volume_Ratio": 1.20,
    },

    "ATR30_VOL120": {
        "ATR_Percent": 0.30,
        "Volume_Ratio": 1.20,
    },

    "ATR30_BB70": {
        "ATR_Percent": 0.30,
        "BB_Position": 0.70,
    },

    "ATR30_BB70_VOL120": {
        "ATR_Percent": 0.30,
        "BB_Position": 0.70,
        "Volume_Ratio": 1.20,
    },
}


# ============================================================
# DATA
# ============================================================

def download_data(ticker):

    print(f"Downloading {ticker}...")

    data = yf.download(
        ticker,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"No data returned for {ticker}"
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

    data = data[required].dropna()

    return data


# ============================================================
# TARGET
# ============================================================

def create_target(data):

    data = data.copy()

    labels = []

    for i in range(len(data)):

        if (
            i + HORIZON_BARS
            >= len(data)
        ):
            labels.append(np.nan)
            continue

        entry = float(
            data["Open"].iloc[i + 1]
        )

        target_price = (
            entry * (1 - TARGET_PCT)
        )

        stop_price = (
            entry * (1 + STOP_PCT)
        )

        label = 0

        for j in range(
            i + 1,
            i + 1 + HORIZON_BARS,
        ):

            high = float(
                data["High"].iloc[j]
            )

            low = float(
                data["Low"].iloc[j]
            )

            hit_target = (
                low <= target_price
            )

            hit_stop = (
                high >= stop_price
            )

            # Conservative ambiguity handling.
            if hit_target and hit_stop:
                label = 1
                break

            if hit_target:
                label = 1
                break

            if hit_stop:
                label = 0
                break

        labels.append(label)

    data["Target"] = labels

    return data


# ============================================================
# WALK FORWARD WINDOWS
# ============================================================

def generate_windows(n):

    start = TRAIN_SIZE

    while (
        start + TEST_SIZE
        <= n
    ):

        yield (
            start - TRAIN_SIZE,
            start,
            start,
            start + TEST_SIZE,
        )

        start += STEP_SIZE


# ============================================================
# MODEL
# ============================================================

def create_model():

    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


# ============================================================
# FILTER LOGIC
# ============================================================

def filter_passes(
    row,
    filter_config,
):

    # ATR condition:
    # current ATR% must be >= threshold
    if "ATR_Percent" in filter_config:

        if (
            row["ATR_Percent"]
            < filter_config["ATR_Percent"]
        ):
            return False

    # Volume condition:
    # current volume must be >= normal volume ratio
    if "Volume_Ratio" in filter_config:

        if (
            row["Volume_Ratio"]
            < filter_config["Volume_Ratio"]
        ):
            return False

    # Bollinger condition:
    # SELL entries prefer upper portion.
    if "BB_Position" in filter_config:

        if (
            row["BB_Position"]
            < filter_config["BB_Position"]
        ):
            return False

    # RSI condition:
    # SELL only when RSI is >= threshold.
    if "RSI_14" in filter_config:

        if (
            row["RSI_14"]
            < filter_config["RSI_14"]
        ):
            return False

    return True


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    symbol,
    data,
    signal_position,
    confidence,
):

    entry_position = (
        signal_position + 1
    )

    if entry_position >= len(data):
        return None

    entry_price = float(
        data["Open"].iloc[
            entry_position
        ]
    )

    target_price = (
        entry_price
        * (1 - TARGET_PCT)
    )

    stop_price = (
        entry_price
        * (1 + STOP_PCT)
    )

    last_position = min(
        entry_position
        + HORIZON_BARS
        - 1,
        len(data) - 1,
    )

    exit_position = last_position

    exit_price = float(
        data["Close"].iloc[
            last_position
        ]
    )

    exit_reason = "TIME_EXIT"

    for position in range(
        entry_position,
        last_position + 1,
    ):

        high = float(
            data["High"].iloc[position]
        )

        low = float(
            data["Low"].iloc[position]
        )

        hit_target = (
            low <= target_price
        )

        hit_stop = (
            high >= stop_price
        )

        if hit_target and hit_stop:

            exit_position = position
            exit_price = stop_price
            exit_reason = "STOP_AMBIGUOUS"

            break

        if hit_stop:

            exit_position = position
            exit_price = stop_price
            exit_reason = "STOP"

            break

        if hit_target:

            exit_position = position
            exit_price = target_price
            exit_reason = "TARGET"

            break

    # SELL return
    return_pct = (
        (
            entry_price
            - exit_price
        )
        / entry_price
        * 100
    )

    return {
        "symbol": symbol,
        "signal_time": data.index[
            signal_position
        ],
        "entry_time": data.index[
            entry_position
        ],
        "exit_time": data.index[
            exit_position
        ],
        "confidence": confidence,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "return_pct": return_pct,
        "exit_reason": exit_reason,
    }


# ============================================================
# STATISTICS
# ============================================================

def statistics(
    trades,
    cost=0.0,
):

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "return": 0.0,
            "pf": 0.0,
            "dd": 0.0,
            "avg": 0.0,
        }

    returns = np.array(
        [
            t["return_pct"] / 100
            for t in trades
        ]
    )

    net = returns - cost

    cumulative = np.cumsum(net)

    running_max = np.maximum.accumulate(
        cumulative
    )

    drawdown = (
        cumulative
        - running_max
    )

    wins = net[net > 0]
    losses = net[net < 0]

    gross_profit = wins.sum()
    gross_loss = abs(
        losses.sum()
    )

    if gross_loss == 0:

        pf = (
            np.inf
            if gross_profit > 0
            else 0
        )

    else:

        pf = (
            gross_profit
            / gross_loss
        )

    return {
        "trades": len(trades),

        "win_rate": (
            net > 0
        ).mean(),

        "return": (
            net.sum() * 100
        ),

        "pf": pf,

        "dd": (
            drawdown.min()
            * 100
        ),

        "avg": (
            net.mean() * 100
        ),
    }


# ============================================================
# RUN ONE SYMBOL
# ============================================================

def run_symbol(
    name,
    ticker,
):

    raw = download_data(
        ticker
    )

    data = add_technical_indicators(
        raw
    )

    data = create_target(
        data
    )

    required = (
        INTRADAY_FEATURE_COLUMNS
        + [
            "Target",
            "ATR_Percent",
            "Volume_Ratio",
            "BB_Position",
            "RSI_14",
        ]
    )

    data = data.dropna(
        subset=required
    ).copy()

    windows = list(
        generate_windows(
            len(data)
        )
    )

    if len(windows) < 2:

        raise ValueError(
            f"{name}: not enough "
            f"walk-forward windows"
        )

    # 70% validation / 30% untouched test
    split = max(
        1,
        int(
            len(windows) * 0.70
        ),
    )

    validation_windows = (
        windows[:split]
    )

    test_windows = (
        windows[split:]
    )

    threshold = (
        LOCKED_THRESHOLDS[name]
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    validation_trades = {
        filter_name: []
        for filter_name in FILTERS
    }

    for (
        train_start,
        train_end,
        test_start,
        test_end,
    ) in validation_windows:

        train = data.iloc[
            train_start:train_end
        ]

        test = data.iloc[
            test_start:test_end
        ]

        X_train = train[
            INTRADAY_FEATURE_COLUMNS
        ]

        y_train = train[
            "Target"
        ].astype(int)

        model = create_model()

        model.fit(
            X_train,
            y_train,
        )

        probabilities = (
            model.predict_proba(
                test[
                    INTRADAY_FEATURE_COLUMNS
                ]
            )
        )

        classes = list(
            model.classes_
        )

        if 1 not in classes:
            continue

        sell_index = classes.index(
            1
        )

        sell_probability = (
            probabilities[
                :,
                sell_index
            ]
        )

        for local_index, probability in enumerate(
            sell_probability
        ):

            if probability < threshold:
                continue

            row = test.iloc[
                local_index
            ]

            row_position = (
                data.index.get_loc(
                    test.index[
                        local_index
                    ]
                )
            )

            for (
                filter_name,
                filter_config,
            ) in FILTERS.items():

                if not filter_passes(
                    row,
                    filter_config,
                ):
                    continue

                trade = simulate_trade(
                    name,
                    data,
                    row_position,
                    float(probability),
                )

                if trade:
                    validation_trades[
                        filter_name
                    ].append(trade)

    # --------------------------------------------------------
    # Select best filter on validation.
    #
    # We optimize GROSS RETURN, not cost-adjusted
    # return, because cost assumptions are tested later.
    # --------------------------------------------------------

    validation_summary = []

    for (
        filter_name,
        trades,
    ) in validation_trades.items():

        stats = statistics(
            trades
        )

        if (
            stats["trades"]
            >= MIN_VALIDATION_TRADES
        ):

            validation_summary.append(
                (
                    stats["return"],
                    filter_name,
                    stats,
                )
            )

    if not validation_summary:

        raise ValueError(
            f"{name}: no filter has "
            f"enough validation trades"
        )

    validation_summary.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    best_return = (
        validation_summary[0][0]
    )

    selected_filter = (
        validation_summary[0][1]
    )

    print()
    print(
        f"{name} validation filter selection:"
    )

    for (
        gross_return,
        filter_name,
        stats,
    ) in validation_summary:

        print(
            f"  {filter_name:<25} "
            f"Trades={stats['trades']:4d} "
            f"Win={stats['win_rate']:.2%} "
            f"Return={gross_return:8.2f}% "
            f"PF={stats['pf']:.3f}"
        )

    print(
        f"SELECTED: {selected_filter}"
    )

    # --------------------------------------------------------
    # Untouched test
    # --------------------------------------------------------

    test_trades = []

    selected_config = FILTERS[
        selected_filter
    ]

    for (
        train_start,
        train_end,
        test_start,
        test_end,
    ) in test_windows:

        train = data.iloc[
            train_start:train_end
        ]

        test = data.iloc[
            test_start:test_end
        ]

        X_train = train[
            INTRADAY_FEATURE_COLUMNS
        ]

        y_train = train[
            "Target"
        ].astype(int)

        model = create_model()

        model.fit(
            X_train,
            y_train,
        )

        probabilities = (
            model.predict_proba(
                test[
                    INTRADAY_FEATURE_COLUMNS
                ]
            )
        )

        classes = list(
            model.classes_
        )

        if 1 not in classes:
            continue

        sell_index = classes.index(
            1
        )

        sell_probability = (
            probabilities[
                :,
                sell_index
            ]
        )

        for local_index, probability in enumerate(
            sell_probability
        ):

            if probability < threshold:
                continue

            row = test.iloc[
                local_index
            ]

            if not filter_passes(
                row,
                selected_config,
            ):
                continue

            row_position = (
                data.index.get_loc(
                    test.index[
                        local_index
                    ]
                )
            )

            trade = simulate_trade(
                name,
                data,
                row_position,
                float(probability),
            )

            if trade:
                test_trades.append(
                    trade
                )

    return {
        "symbol": name,
        "threshold": threshold,
        "selected_filter": selected_filter,
        "validation_return": best_return,
        "validation_trades": validation_trades[
            selected_filter
        ],
        "test_trades": test_trades,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 100)
    print(
        "ENTRY FILTER WALK-FORWARD VALIDATION"
    )
    print("=" * 100)

    print()
    print(
        "SELL-only strategy"
    )

    print(
        "Target = 0.75%"
    )

    print(
        "Stop = 0.50%"
    )

    print(
        "Horizon = 3 hours"
    )

    print(
        "Confidence thresholds LOCKED"
    )

    print()

    results = {}

    for name, ticker in SYMBOLS.items():

        print()
        print("=" * 100)
        print(name)
        print("=" * 100)

        try:

            result = run_symbol(
                name,
                ticker,
            )

            results[name] = result

            stats = statistics(
                result["test_trades"]
            )

            print()
            print(
                f"TEST RESULT | "
                f"Filter={result['selected_filter']} | "
                f"Trades={stats['trades']} | "
                f"Win={stats['win_rate']:.2%} | "
                f"Return={stats['return']:.2f}% | "
                f"PF={stats['pf']:.3f} | "
                f"DD={stats['dd']:.2f}% | "
                f"Avg={stats['avg']:.4f}%"
            )

        except Exception as exc:

            print(
                f"ERROR {name}: {exc}"
            )

    # ========================================================
    # COMBINED TEST
    # ========================================================

    all_test_trades = []

    for result in results.values():

        all_test_trades.extend(
            result["test_trades"]
        )

    print()
    print("#" * 100)
    print(
        "COMBINED UNTOUCHED TEST"
    )
    print("#" * 100)

    combined = statistics(
        all_test_trades
    )

    print(
        f"Trades={combined['trades']} "
        f"Win={combined['win_rate']:.2%} "
        f"Return={combined['return']:.2f}% "
        f"PF={combined['pf']:.3f} "
        f"DD={combined['dd']:.2f}% "
        f"Avg={combined['avg']:.4f}%"
    )

    # ========================================================
    # COST SENSITIVITY
    # ========================================================

    print()
    print(
        "COST SENSITIVITY"
    )

    for cost in [
        0.000,
        0.00025,
        0.00050,
        0.00075,
        0.00100,
    ]:

        stats = statistics(
            all_test_trades,
            cost=cost,
        )

        print(
            f"Cost {cost:.3%}: "
            f"Net={stats['return']:.2f}% "
            f"PF={stats['pf']:.3f} "
            f"DD={stats['dd']:.2f}%"
        )

    # ========================================================
    # PER-STOCK SUMMARY
    # ========================================================

    print()
    print("#" * 100)
    print(
        "PER-STOCK TEST SUMMARY"
    )
    print("#" * 100)

    summary_rows = []

    for name, result in results.items():

        stats = statistics(
            result["test_trades"]
        )

        print(
            f"{name:<12} "
            f"Filter={result['selected_filter']:<25} "
            f"Trades={stats['trades']:4d} "
            f"Win={stats['win_rate']:.2%} "
            f"Return={stats['return']:8.2f}% "
            f"PF={stats['pf']:.3f} "
            f"DD={stats['dd']:8.2f}% "
            f"Avg={stats['avg']:.4f}%"
        )

        summary_rows.append(
            {
                "symbol": name,
                "threshold":
                    result["threshold"],
                "selected_filter":
                    result["selected_filter"],
                "validation_return":
                    result["validation_return"],
                "test_trades":
                    stats["trades"],
                "test_win_rate":
                    stats["win_rate"],
                "test_return":
                    stats["return"],
                "test_pf":
                    stats["pf"],
                "test_dd":
                    stats["dd"],
                "test_avg_trade":
                    stats["avg"],
            }
        )

    # ========================================================
    # SAVE
    # ========================================================

    pd.DataFrame(
        summary_rows
    ).to_csv(
        "entry_filter_summary.csv",
        index=False,
    )

    pd.DataFrame(
        all_test_trades
    ).to_csv(
        "entry_filter_trades.csv",
        index=False,
    )

    print()
    print(
        "Saved:"
    )

    print(
        "entry_filter_summary.csv"
    )

    print(
        "entry_filter_trades.csv"
    )

    print()
    print(
        "Experiment complete."
    )


if __name__ == "__main__":
    main()