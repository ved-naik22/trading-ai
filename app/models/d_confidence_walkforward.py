from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS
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

TARGET_PCT = 0.0075       # +0.75%
STOP_PCT = 0.0050         # -0.50%
HORIZON_BARS = 3           # 3 hourly candles

TRAIN_SIZE = 500
TEST_SIZE = 100
STEP_SIZE = 100

CONFIDENCE_THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
]

MIN_VALIDATION_TRADES = 20

COST_LEVELS = [
    0.0000,
    0.00025,
    0.0005,
    0.00075,
    0.0010,
]

N_ESTIMATORS = 500
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 8
RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# RESULT STRUCTURE
# ============================================================

@dataclass
class Trade:
    symbol: str
    signal_time: object
    entry_time: object
    exit_time: object

    confidence: float

    entry_price: float
    exit_price: float

    return_pct: float
    exit_reason: str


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
        raise ValueError(f"No data returned for {symbol}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "High", "Low", "Close", "Volume"]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{symbol}: missing columns: {missing}"
        )

    data = data[required].copy()

    data = data.dropna()

    print(f"Raw rows: {len(data)}")

    return data


# ============================================================
# FEATURES
# ============================================================

def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:
    data = add_technical_indicators(data)

    data = data.copy()

    # --------------------------------------------------------
    # Directional target
    #
    # SELL signal:
    # Future price reaches -0.75%
    # before +0.50%
    #
    # We only train the classifier to distinguish:
    #
    # SELL = 1
    # NO TRADE = 0
    # --------------------------------------------------------

    labels = []

    for i in range(len(data)):
        if i + HORIZON_BARS >= len(data):
            labels.append(np.nan)
            continue

        entry = float(data["Open"].iloc[i + 1])

        target_price = entry * (1.0 - TARGET_PCT)
        stop_price = entry * (1.0 + STOP_PCT)

        label = 0

        for j in range(i + 1, i + 1 + HORIZON_BARS):

            high = float(data["High"].iloc[j])
            low = float(data["Low"].iloc[j])

            hit_target = low <= target_price
            hit_stop = high >= stop_price

            if hit_target and hit_stop:
                # Conservative treatment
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
        subset=INTRADAY_FEATURE_COLUMNS + ["Target"]
    ).copy()

    return data


# ============================================================
# MODEL
# ============================================================

def create_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )


# ============================================================
# WALK-FORWARD WINDOWS
# ============================================================

def generate_windows(n_rows: int):
    start = TRAIN_SIZE

    while start + TEST_SIZE <= n_rows:

        train_start = start - TRAIN_SIZE
        train_end = start

        test_start = start
        test_end = start + TEST_SIZE

        yield (
            train_start,
            train_end,
            test_start,
            test_end,
        )

        start += STEP_SIZE


# ============================================================
# RUN WALK-FORWARD MODEL
# ============================================================

def run_walk_forward(
    symbol: str,
    data: pd.DataFrame,
):
    features = INTRADAY_FEATURE_COLUMNS

    validation_trades = {
        threshold: []
        for threshold in CONFIDENCE_THRESHOLDS
    }

    test_trades_by_threshold = {
        threshold: []
        for threshold in CONFIDENCE_THRESHOLDS
    }

    windows = list(generate_windows(len(data)))

    if not windows:
        print(f"{symbol}: insufficient data")
        return [], []

    # --------------------------------------------------------
    # Use approximately the first 70% of windows for
    # threshold selection and remaining windows for
    # untouched testing.
    # --------------------------------------------------------

    split_index = max(
        1,
        int(len(windows) * 0.70)
    )

    validation_windows = windows[:split_index]
    test_windows = windows[split_index:]

    # ========================================================
    # VALIDATION
    # ========================================================

    for (
        train_start,
        train_end,
        test_start,
        test_end,
    ) in validation_windows:

        train = data.iloc[train_start:train_end]
        test = data.iloc[test_start:test_end]

        X_train = train[features]
        y_train = train["Target"].astype(int)

        X_test = test[features]

        model = create_model()

        model.fit(
            X_train,
            y_train,
        )

        probabilities = model.predict_proba(X_test)

        classes = list(model.classes_)

        if 1 in classes:
            sell_index = classes.index(1)
            sell_probability = probabilities[:, sell_index]
        else:
            sell_probability = np.zeros(len(test))

        for threshold in CONFIDENCE_THRESHOLDS:

            signals = sell_probability >= threshold

            for row_index, signal in zip(
                test.index,
                signals,
            ):

                if not signal:
                    continue

                row_position = data.index.get_loc(row_index)

                if row_position + HORIZON_BARS >= len(data):
                    continue

                entry_position = row_position + 1

                entry_price = float(
                    data["Open"].iloc[entry_position]
                )

                confidence = float(
                    sell_probability[
                        list(test.index).index(row_index)
                    ]
                )

                trade = simulate_trade(
                    symbol=symbol,
                    data=data,
                    signal_position=row_position,
                    entry_position=entry_position,
                    confidence=confidence,
                )

                if trade is not None:
                    validation_trades[threshold].append(
                        trade
                    )

    # ========================================================
    # SELECT THRESHOLD USING VALIDATION ONLY
    # ========================================================

    print()
    print(f"{symbol} VALIDATION")

    validation_summary = []

    for threshold in CONFIDENCE_THRESHOLDS:

        trades = validation_trades[threshold]

        if len(trades) < MIN_VALIDATION_TRADES:
            print(
                f"{threshold:.0%}: "
                f"{len(trades)} trades "
                f"(insufficient)"
            )
            continue

        returns = np.array(
            [trade.return_pct for trade in trades]
        )

        gross_return = returns.sum()

        wins = (returns > 0).sum()

        win_rate = (
            wins / len(returns)
            if len(returns)
            else 0
        )

        validation_summary.append(
            {
                "threshold": threshold,
                "trades": len(trades),
                "return": gross_return,
                "win_rate": win_rate,
            }
        )

        print(
            f"{threshold:.0%}: "
            f"Trades={len(trades)} "
            f"Win={win_rate:.2%} "
            f"Return={gross_return:.2f}%"
        )

    if not validation_summary:
        print(
            f"{symbol}: no threshold met "
            f"minimum validation trades"
        )
        return [], []

    # --------------------------------------------------------
    # Select highest validation return.
    # --------------------------------------------------------

    selected = max(
        validation_summary,
        key=lambda x: x["return"]
    )

    selected_threshold = selected["threshold"]

    print(
        f"SELECTED THRESHOLD: "
        f"{selected_threshold:.0%}"
    )

    # ========================================================
    # UNTOUCHED TEST
    # ========================================================

    selected_test_trades = []

    for (
        train_start,
        train_end,
        test_start,
        test_end,
    ) in test_windows:

        train = data.iloc[train_start:train_end]
        test = data.iloc[test_start:test_end]

        X_train = train[features]
        y_train = train["Target"].astype(int)

        X_test = test[features]

        model = create_model()

        model.fit(
            X_train,
            y_train,
        )

        probabilities = model.predict_proba(X_test)

        classes = list(model.classes_)

        if 1 in classes:
            sell_index = classes.index(1)
            sell_probability = probabilities[:, sell_index]
        else:
            sell_probability = np.zeros(len(test))

        signals = (
            sell_probability >= selected_threshold
        )

        for local_index, signal in enumerate(signals):

            if not signal:
                continue

            row_index = test.index[local_index]

            row_position = data.index.get_loc(row_index)

            if row_position + HORIZON_BARS >= len(data):
                continue

            entry_position = row_position + 1

            confidence = float(
                sell_probability[local_index]
            )

            trade = simulate_trade(
                symbol=symbol,
                data=data,
                signal_position=row_position,
                entry_position=entry_position,
                confidence=confidence,
            )

            if trade is not None:
                selected_test_trades.append(trade)

    return (
        selected_test_trades,
        validation_summary,
    )


# ============================================================
# TRADE SIMULATION
# ============================================================

def simulate_trade(
    symbol: str,
    data: pd.DataFrame,
    signal_position: int,
    entry_position: int,
    confidence: float,
) -> Trade | None:

    if entry_position >= len(data):
        return None

    entry_price = float(
        data["Open"].iloc[entry_position]
    )

    target_price = (
        entry_price * (1.0 - TARGET_PCT)
    )

    stop_price = (
        entry_price * (1.0 + STOP_PCT)
    )

    last_position = min(
        entry_position + HORIZON_BARS - 1,
        len(data) - 1,
    )

    exit_position = last_position
    exit_price = float(
        data["Close"].iloc[last_position]
    )

    exit_reason = "TIME_EXIT"

    for position in range(
        entry_position,
        last_position + 1,
    ):

        high = float(data["High"].iloc[position])
        low = float(data["Low"].iloc[position])

        hit_target = low <= target_price
        hit_stop = high >= stop_price

        # Conservative assumption:
        # if both happen inside the same candle,
        # assume STOP happened first.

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
        (entry_price - exit_price)
        / entry_price
        * 100.0
    )

    return Trade(
        symbol=symbol,
        signal_time=data.index[signal_position],
        entry_time=data.index[entry_position],
        exit_time=data.index[exit_position],
        confidence=confidence,
        entry_price=entry_price,
        exit_price=exit_price,
        return_pct=return_pct,
        exit_reason=exit_reason,
    )


# ============================================================
# STATISTICS
# ============================================================

def calculate_statistics(
    trades: list[Trade],
    cost: float = 0.0,
):
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    returns = np.array(
        [trade.return_pct / 100.0 for trade in trades],
        dtype=float,
    )

    net_returns = returns - cost

    cumulative = np.cumsum(net_returns)

    running_max = np.maximum.accumulate(
        cumulative
    )

    drawdown = cumulative - running_max

    max_drawdown = (
        drawdown.min() * 100.0
    )

    wins = net_returns[net_returns > 0]
    losses = net_returns[net_returns < 0]

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    if gross_loss == 0:
        profit_factor = (
            float("inf")
            if gross_profit > 0
            else 0.0
        )
    else:
        profit_factor = (
            gross_profit / gross_loss
        )

    return {
        "trades": len(trades),
        "win_rate": (
            (net_returns > 0).mean()
        ),
        "return": (
            net_returns.sum() * 100.0
        ),
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    all_test_trades = []
    stock_results = []

    print()
    print("=" * 90)
    print("D CONFIDENCE WALK-FORWARD VALIDATION")
    print("=" * 90)

    print()
    print("Strategy:")
    print("SELL only")
    print("Target = 0.75%")
    print("Stop   = 0.50%")
    print("Horizon = 3 hours")
    print("Confidence threshold selected from validation")
    print()

    for name, ticker in SYMBOLS.items():

        print()
        print("=" * 90)
        print(name)
        print("=" * 90)

        try:
            raw = download_data(ticker)

            data = prepare_dataset(raw)

            print(
                f"Usable rows: {len(data)}"
            )

            trades, validation_summary = (
                run_walk_forward(
                    name,
                    data,
                )
            )

            stats = calculate_statistics(
                trades
            )

            print()
            print(
                f"{name} TEST RESULT"
            )

            print(
                f"Trades={stats['trades']} "
                f"Win={stats['win_rate']:.2%} "
                f"Return={stats['return']:.2f}% "
                f"PF={stats['profit_factor']:.3f} "
                f"DD={stats['max_drawdown']:.2f}%"
            )

            stock_results.append(
                {
                    "symbol": name,
                    "trades": stats["trades"],
                    "win_rate": stats["win_rate"],
                    "return": stats["return"],
                    "profit_factor": stats[
                        "profit_factor"
                    ],
                    "max_drawdown": stats[
                        "max_drawdown"
                    ],
                }
            )

            all_test_trades.extend(
                trades
            )

        except Exception as exc:

            print(
                f"ERROR processing {name}: {exc}"
            )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    print()
    print("#" * 90)
    print("COMBINED TEST RESULTS")
    print("#" * 90)

    combined = calculate_statistics(
        all_test_trades
    )

    print(
        f"Trades={combined['trades']} "
        f"Win={combined['win_rate']:.2%} "
        f"Return={combined['return']:.2f}% "
        f"PF={combined['profit_factor']:.3f} "
        f"DD={combined['max_drawdown']:.2f}%"
    )

    # ========================================================
    # COST SENSITIVITY
    # ========================================================

    print()
    print("#" * 90)
    print("COMBINED COST SENSITIVITY")
    print("#" * 90)

    for cost in COST_LEVELS:

        stats = calculate_statistics(
            all_test_trades,
            cost=cost,
        )

        print(
            f"{cost:.3%} "
            f"Trades={stats['trades']:4d} "
            f"Win={stats['win_rate']:.2%} "
            f"Net={stats['return']:8.2f}% "
            f"PF={stats['profit_factor']:6.3f} "
            f"DD={stats['max_drawdown']:8.2f}%"
        )

    # ========================================================
    # EXIT BREAKDOWN
    # ========================================================

    print()
    print("#" * 90)
    print("EXIT BREAKDOWN")
    print("#" * 90)

    if all_test_trades:

        exit_types = [
            "STOP",
            "STOP_AMBIGUOUS",
            "TARGET",
            "TIME_EXIT",
        ]

        for exit_type in exit_types:

            trades = [
                trade
                for trade in all_test_trades
                if trade.exit_reason == exit_type
            ]

            if not trades:
                continue

            returns = np.array(
                [
                    trade.return_pct
                    for trade in trades
                ]
            )

            print(
                f"{exit_type:<18} "
                f"Trades={len(trades):4d} "
                f"Return={returns.sum():8.2f}% "
                f"Avg={returns.mean():8.4f}%"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    output_dir = Path(".")

    results_df = pd.DataFrame(
        stock_results
    )

    results_df.to_csv(
        output_dir /
        "d_confidence_walkforward_results.csv",
        index=False,
    )

    trades_df = pd.DataFrame(
        [
            {
                "symbol": trade.symbol,
                "signal_time": trade.signal_time,
                "entry_time": trade.entry_time,
                "exit_time": trade.exit_time,
                "confidence": trade.confidence,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "return_pct": trade.return_pct,
                "exit_reason": trade.exit_reason,
            }
            for trade in all_test_trades
        ]
    )

    trades_df.to_csv(
        output_dir /
        "d_confidence_walkforward_trades.csv",
        index=False,
    )

    print()
    print("#" * 90)
    print("EXPERIMENT FINISHED")
    print("#" * 90)

    print()
    print("Saved:")
    print("d_confidence_walkforward_results.csv")
    print("d_confidence_walkforward_trades.csv")


if __name__ == "__main__":
    main()