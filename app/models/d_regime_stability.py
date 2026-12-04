from __future__ import annotations

from pathlib import Path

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

# Locked from the previous validation experiment.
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

# Four chronological sections of the untouched test set.
REGIME_COUNT = 4

COST_LEVELS = [
    0.0000,
    0.00025,
    0.00050,
]


# ============================================================
# DATA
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
# DATASET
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
            entry * (1.0 - TARGET_PCT)
        )

        stop_price = (
            entry * (1.0 + STOP_PCT)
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
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "avg_trade": (
            net_returns.mean()
            * 100.0
        ),
    }


# ============================================================
# WALK-FORWARD TEST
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
            f"{name}: not enough "
            f"walk-forward windows"
        )

    # --------------------------------------------------------
    # Same 70/30 validation/test split used previously.
    # The threshold is NOT re-selected here.
    # It is already locked from the previous experiment.
    # --------------------------------------------------------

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

    threshold = LOCKED_THRESHOLDS[
        name
    ]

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
# REGIME SPLIT
# ============================================================

def split_into_regimes(
    trades,
    count=REGIME_COUNT,
):

    if not trades:
        return []

    trades = sorted(
        trades,
        key=lambda x: x[
            "entry_time"
        ],
    )

    chunks = np.array_split(
        trades,
        count,
    )

    return [
        list(chunk)
        for chunk in chunks
        if len(chunk) > 0
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 95)
    print(
        "D REGIME STABILITY "
        "WALK-FORWARD TEST"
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
        "Thresholds LOCKED "
        "from previous validation"
    )

    print()

    all_trades = []

    stock_results = []

    regime_results = []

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

            stats = (
                calculate_statistics(
                    trades
                )
            )

            print()
            print(
                f"LOCKED THRESHOLD: "
                f"{LOCKED_THRESHOLDS[name]:.0%}"
            )

            print(
                f"TEST: "
                f"Trades={stats['trades']} "
                f"Win={stats['win_rate']:.2%} "
                f"Return={stats['return']:.2f}% "
                f"PF={stats['profit_factor']:.3f} "
                f"DD={stats['max_drawdown']:.2f}% "
                f"Avg={stats['avg_trade']:.4f}%"
            )

            stock_results.append(
                {
                    "symbol": name,
                    "threshold": (
                        LOCKED_THRESHOLDS[
                            name
                        ]
                    ),
                    "trades": stats[
                        "trades"
                    ],
                    "win_rate": stats[
                        "win_rate"
                    ],
                    "return": stats[
                        "return"
                    ],
                    "profit_factor": stats[
                        "profit_factor"
                    ],
                    "max_drawdown": stats[
                        "max_drawdown"
                    ],
                    "avg_trade": stats[
                        "avg_trade"
                    ],
                }
            )

            regimes = (
                split_into_regimes(
                    trades
                )
            )

            print()
            print(
                "REGIME BREAKDOWN"
            )

            for index, regime in enumerate(
                regimes,
                start=1,
            ):

                regime_stats = (
                    calculate_statistics(
                        regime
                    )
                )

                start_time = regime[
                    0
                ]["entry_time"]

                end_time = regime[
                    -1
                ]["entry_time"]

                print(
                    f"Regime {index}: "
                    f"{start_time} -> "
                    f"{end_time}"
                )

                print(
                    f"  Trades="
                    f"{regime_stats['trades']} "
                    f"Win="
                    f"{regime_stats['win_rate']:.2%} "
                    f"Return="
                    f"{regime_stats['return']:.2f}% "
                    f"PF="
                    f"{regime_stats['profit_factor']:.3f} "
                    f"DD="
                    f"{regime_stats['max_drawdown']:.2f}% "
                    f"Avg="
                    f"{regime_stats['avg_trade']:.4f}%"
                )

                for cost in COST_LEVELS:

                    cost_stats = (
                        calculate_statistics(
                            regime,
                            cost=cost,
                        )
                    )

                    print(
                        f"  Cost "
                        f"{cost:.3%}: "
                        f"Net="
                        f"{cost_stats['return']:.2f}% "
                        f"PF="
                        f"{cost_stats['profit_factor']:.3f}"
                    )

                regime_results.append(
                    {
                        "symbol": name,
                        "regime": index,
                        "start": start_time,
                        "end": end_time,
                        "trades": regime_stats[
                            "trades"
                        ],
                        "win_rate": regime_stats[
                            "win_rate"
                        ],
                        "return": regime_stats[
                            "return"
                        ],
                        "profit_factor": regime_stats[
                            "profit_factor"
                        ],
                        "max_drawdown": regime_stats[
                            "max_drawdown"
                        ],
                        "avg_trade": regime_stats[
                            "avg_trade"
                        ],
                    }
                )

            all_trades.extend(
                trades
            )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{name}: {exc}"
            )

    # ========================================================
    # COMBINED
    # ========================================================

    print()
    print("#" * 95)
    print(
        "COMBINED TEST RESULT"
    )
    print("#" * 95)

    combined = (
        calculate_statistics(
            all_trades
        )
    )

    print(
        f"Trades={combined['trades']} "
        f"Win={combined['win_rate']:.2%} "
        f"Return={combined['return']:.2f}% "
        f"PF={combined['profit_factor']:.3f} "
        f"DD={combined['max_drawdown']:.2f}% "
        f"Avg={combined['avg_trade']:.4f}%"
    )

    # ========================================================
    # COMBINED CHRONOLOGICAL REGIMES
    # ========================================================

    print()
    print("#" * 95)
    print(
        "COMBINED CHRONOLOGICAL REGIMES"
    )
    print("#" * 95)

    combined_regimes = (
        split_into_regimes(
            all_trades
        )
    )

    for index, regime in enumerate(
        combined_regimes,
        start=1,
    ):

        stats = calculate_statistics(
            regime
        )

        start_time = regime[
            0
        ]["entry_time"]

        end_time = regime[
            -1
        ]["entry_time"]

        print()
        print(
            f"REGIME {index}: "
            f"{start_time} -> "
            f"{end_time}"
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
                    regime,
                    cost=cost,
                )
            )

            print(
                f"  Cost "
                f"{cost:.3%}: "
                f"Net={cost_stats['return']:.2f}% "
                f"PF={cost_stats['profit_factor']:.3f} "
                f"DD={cost_stats['max_drawdown']:.2f}%"
            )

    # ========================================================
    # EXIT BREAKDOWN
    # ========================================================

    print()
    print("#" * 95)
    print(
        "COMBINED EXIT BREAKDOWN"
    )
    print("#" * 95)

    for exit_reason in [
        "STOP",
        "STOP_AMBIGUOUS",
        "TARGET",
        "TIME_EXIT",
    ]:

        subset = [
            trade
            for trade in all_trades
            if trade[
                "exit_reason"
            ] == exit_reason
        ]

        if not subset:
            continue

        returns = np.array(
            [
                trade[
                    "return_pct"
                ]
                for trade in subset
            ]
        )

        print(
            f"{exit_reason:<18} "
            f"Trades={len(subset):4d} "
            f"Return={returns.sum():8.2f}% "
            f"Avg={returns.mean():8.4f}%"
        )

    # ========================================================
    # SAVE
    # ========================================================

    pd.DataFrame(
        stock_results
    ).to_csv(
        "d_regime_stock_results.csv",
        index=False,
    )

    pd.DataFrame(
        regime_results
    ).to_csv(
        "d_regime_results.csv",
        index=False,
    )

    pd.DataFrame(
        all_trades
    ).to_csv(
        "d_regime_trades.csv",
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
        "d_regime_stock_results.csv"
    )
    print(
        "d_regime_results.csv"
    )
    print(
        "d_regime_trades.csv"
    )


if __name__ == "__main__":
    main()