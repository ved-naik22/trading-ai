from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS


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

# These thresholds were selected in the previous
# validation experiment and are now LOCKED.
LOCKED_THRESHOLDS = {
    "HDFCBANK": 0.55,
    "ICICIBANK": 0.65,
    "SBIN": 0.70,
    "RELIANCE": 0.50,
    "INFY": 0.60,
    "TCS": 0.50,
}

TARGET_PCT = 0.0075
STOP_PCT = 0.0050
HORIZON_BARS = 3

TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100

N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8

RANDOM_STATE = 42
N_JOBS = 2

COST_LEVELS = [
    0.0000,
    0.00025,
    0.00050,
]


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data(symbol: str) -> pd.DataFrame:

    print(f"Downloading {symbol}...")

    data = yf.download(
        symbol,
        period="max",
        interval="1h",
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"No data returned for {symbol}"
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
        column
        for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{symbol}: missing columns {missing}"
        )

    data = data[required].copy()

    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# CREATE TARGET
# ============================================================

def prepare_dataset(
    data: pd.DataFrame,
) -> pd.DataFrame:

    data = add_technical_indicators(
        data
    ).copy()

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
            entry
            * (1.0 - TARGET_PCT)
        )

        stop_price = (
            entry
            * (1.0 + STOP_PCT)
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
            if (
                hit_target
                and hit_stop
            ):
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

    data = data.dropna(
        subset=(
            INTRADAY_FEATURE_COLUMNS
            + ["Target"]
        )
    ).copy()

    return data


# ============================================================
# WALK-FORWARD WINDOWS
# ============================================================

def generate_windows(
    n_rows: int,
):

    start = TRAIN_SIZE

    while (
        start + TEST_SIZE
        <= n_rows
    ):

        train_start = (
            start - TRAIN_SIZE
        )

        train_end = start

        test_start = start

        test_end = (
            start + TEST_SIZE
        )

        yield (
            train_start,
            train_end,
            test_start,
            test_end,
        )

        start += STEP_SIZE


# ============================================================
# RANDOM FOREST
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
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    symbol: str,
    data: pd.DataFrame,
    signal_position: int,
    confidence: float,
):

    entry_position = (
        signal_position + 1
    )

    if (
        entry_position
        >= len(data)
    ):
        return None

    entry_price = float(
        data["Open"].iloc[
            entry_position
        ]
    )

    target_price = (
        entry_price
        * (1.0 - TARGET_PCT)
    )

    stop_price = (
        entry_price
        * (1.0 + STOP_PCT)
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

        # Conservative assumption:
        # if both target and stop occur
        # in the same candle, count STOP.
        if (
            hit_target
            and hit_stop
        ):

            exit_position = position

            exit_price = stop_price

            exit_reason = (
                "STOP_AMBIGUOUS"
            )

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

    # SELL return.
    return_pct = (
        (
            entry_price
            - exit_price
        )
        / entry_price
        * 100.0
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

def calculate_statistics(
    trades,
    cost=0.0,
):

    if not trades:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "avg_trade": 0.0,
        }

    returns = np.array(
        [
            trade["return_pct"]
            / 100.0
            for trade in trades
        ],
        dtype=float,
    )

    net_returns = (
        returns - cost
    )

    cumulative = np.cumsum(
        net_returns
    )

    running_max = np.maximum.accumulate(
        cumulative
    )

    drawdown = (
        cumulative
        - running_max
    )

    max_drawdown = (
        drawdown.min()
        * 100.0
    )

    wins = net_returns[
        net_returns > 0
    ]

    losses = net_returns[
        net_returns < 0
    ]

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss == 0:

        profit_factor = (
            float("inf")
            if gross_profit > 0
            else 0.0
        )

    else:

        profit_factor = (
            gross_profit
            / gross_loss
        )

    return {
        "trades": len(trades),

        "win_rate": (
            net_returns > 0
        ).mean(),

        "return": (
            net_returns.sum()
            * 100.0
        ),

        "profit_factor": (
            profit_factor
        ),

        "max_drawdown": (
            max_drawdown
        ),

        "avg_trade": (
            net_returns.mean()
            * 100.0
        ),
    }


# ============================================================
# RUN ONE SYMBOL
# ============================================================

def run_symbol(
    name: str,
    ticker: str,
):

    raw = download_data(
        ticker
    )

    data = prepare_dataset(
        raw
    )

    print(
        f"Usable rows: {len(data)}"
    )

    windows = list(
        generate_windows(
            len(data)
        )
    )

    if len(windows) < 2:

        raise ValueError(
            f"{name}: insufficient "
            f"walk-forward windows"
        )

    # Same 70/30 validation/test
    # structure as previous experiment.
    split_index = max(
        1,
        int(
            len(windows)
            * 0.70
        ),
    )

    test_windows = windows[
        split_index:
    ]

    threshold = (
        LOCKED_THRESHOLDS[name]
    )

    trades = []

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

        X_test = test[
            INTRADAY_FEATURE_COLUMNS
        ]

        model = create_model()

        model.fit(
            X_train,
            y_train,
        )

        probabilities = (
            model.predict_proba(
                X_test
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

        signals = (
            sell_probability
            >= threshold
        )

        for local_index, signal in enumerate(
            signals
        ):

            if not signal:
                continue

            row_index = (
                test.index[
                    local_index
                ]
            )

            row_position = (
                data.index.get_loc(
                    row_index
                )
            )

            confidence = float(
                sell_probability[
                    local_index
                ]
            )

            trade = simulate_trade(
                symbol=name,
                data=data,
                signal_position=row_position,
                confidence=confidence,
            )

            if trade is not None:
                trades.append(
                    trade
                )

    return trades


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 95)
    print(
        "D LEAVE-ONE-STOCK-OUT TEST"
    )
    print("=" * 95)

    print()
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
        "Thresholds are LOCKED "
        "from previous validation."
    )

    print()

    # --------------------------------------------------------
    # Run each stock once.
    # --------------------------------------------------------

    stock_trades = {}

    for name, ticker in SYMBOLS.items():

        print()
        print("=" * 95)
        print(name)
        print("=" * 95)

        try:

            trades = run_symbol(
                name,
                ticker,
            )

            stock_trades[name] = (
                trades
            )

            stats = (
                calculate_statistics(
                    trades
                )
            )

            print()
            print(
                f"Threshold="
                f"{LOCKED_THRESHOLDS[name]:.0%}"
            )

            print(
                f"Trades={stats['trades']} "
                f"Win={stats['win_rate']:.2%} "
                f"Return={stats['return']:.2f}% "
                f"PF={stats['profit_factor']:.3f} "
                f"DD={stats['max_drawdown']:.2f}%"
            )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{name}: {exc}"
            )

            stock_trades[name] = []

    # ========================================================
    # ALL STOCKS
    # ========================================================

    all_trades = []

    for trades in stock_trades.values():
        all_trades.extend(
            trades
        )

    print()
    print("#" * 95)
    print(
        "BASELINE: ALL STOCKS"
    )
    print("#" * 95)

    baseline = (
        calculate_statistics(
            all_trades
        )
    )

    print(
        f"Trades={baseline['trades']} "
        f"Win={baseline['win_rate']:.2%} "
        f"Return={baseline['return']:.2f}% "
        f"PF={baseline['profit_factor']:.3f} "
        f"DD={baseline['max_drawdown']:.2f}% "
        f"Avg={baseline['avg_trade']:.4f}%"
    )

    for cost in COST_LEVELS:

        stats = (
            calculate_statistics(
                all_trades,
                cost=cost,
            )
        )

        print(
            f"Cost {cost:.3%}: "
            f"Net={stats['return']:.2f}% "
            f"PF={stats['profit_factor']:.3f} "
            f"DD={stats['max_drawdown']:.2f}%"
        )

    # ========================================================
    # LEAVE ONE OUT
    # ========================================================

    print()
    print("#" * 95)
    print(
        "LEAVE-ONE-STOCK-OUT RESULTS"
    )
    print("#" * 95)

    leave_one_out_results = []

    for removed_stock in SYMBOLS:

        remaining_trades = []

        for name, trades in stock_trades.items():

            if name == removed_stock:
                continue

            remaining_trades.extend(
                trades
            )

        stats = (
            calculate_statistics(
                remaining_trades
            )
        )

        print()
        print(
            f"WITHOUT {removed_stock}"
        )

        print(
            f"Trades={stats['trades']} "
            f"Win={stats['win_rate']:.2%} "
            f"Return={stats['return']:.2f}% "
            f"PF={stats['profit_factor']:.3f} "
            f"DD={stats['max_drawdown']:.2f}% "
            f"Avg={stats['avg_trade']:.4f}%"
        )

        for cost in COST_LEVELS:

            cost_stats = (
                calculate_statistics(
                    remaining_trades,
                    cost=cost,
                )
            )

            print(
                f"  Cost {cost:.3%}: "
                f"Net={cost_stats['return']:.2f}% "
                f"PF={cost_stats['profit_factor']:.3f} "
                f"DD={cost_stats['max_drawdown']:.2f}%"
            )

        leave_one_out_results.append(
            {
                "removed_stock":
                    removed_stock,
                "trades":
                    stats["trades"],
                "win_rate":
                    stats["win_rate"],
                "return":
                    stats["return"],
                "profit_factor":
                    stats["profit_factor"],
                "max_drawdown":
                    stats["max_drawdown"],
                "avg_trade":
                    stats["avg_trade"],
            }
        )

    # ========================================================
    # STOCK CONTRIBUTION
    # ========================================================

    print()
    print("#" * 95)
    print(
        "INDIVIDUAL STOCK CONTRIBUTION"
    )
    print("#" * 95)

    contribution_results = []

    for name, trades in stock_trades.items():

        stats = (
            calculate_statistics(
                trades
            )
        )

        print(
            f"{name:<12} "
            f"Trades={stats['trades']:4d} "
            f"Return={stats['return']:8.2f}% "
            f"PF={stats['profit_factor']:6.3f} "
            f"DD={stats['max_drawdown']:8.2f}%"
        )

        contribution_results.append(
            {
                "symbol": name,
                "threshold":
                    LOCKED_THRESHOLDS[name],
                "trades":
                    stats["trades"],
                "win_rate":
                    stats["win_rate"],
                "return":
                    stats["return"],
                "profit_factor":
                    stats["profit_factor"],
                "max_drawdown":
                    stats["max_drawdown"],
                "avg_trade":
                    stats["avg_trade"],
            }
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    pd.DataFrame(
        leave_one_out_results
    ).to_csv(
        "d_leave_one_out_results.csv",
        index=False,
    )

    pd.DataFrame(
        contribution_results
    ).to_csv(
        "d_stock_contributions.csv",
        index=False,
    )

    all_trade_rows = []

    for name, trades in stock_trades.items():

        for trade in trades:

            all_trade_rows.append(
                trade
            )

    pd.DataFrame(
        all_trade_rows
    ).to_csv(
        "d_leave_one_out_trades.csv",
        index=False,
    )

    print()
    print("#" * 95)
    print(
        "EXPERIMENT FINISHED"
    )
    print("#" * 95)

    print()
    print("Saved:")
    print(
        "d_leave_one_out_results.csv"
    )
    print(
        "d_stock_contributions.csv"
    )
    print(
        "d_leave_one_out_trades.csv"
    )


if __name__ == "__main__":
    main()