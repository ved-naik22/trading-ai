from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier

from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import INTRADAY_FEATURE_COLUMNS

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

# Candidate A
HORIZON = 6
TARGET_PCT = 0.002       # 0.20%
STOP_PCT = 0.002         # 0.20%

# Locked from validation experiment
CONFIDENCE_THRESHOLD = 0.50

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

RANDOM_STATE = 42

# Round-trip costs.
# These are scenario assumptions, not actual broker costs.
COST_SCENARIOS = {
    "ZERO_COST": 0.0000,
    "0.05%_ROUND_TRIP": 0.0005,
    "0.10%_ROUND_TRIP": 0.0010,
    "0.20%_ROUND_TRIP": 0.0020,
}


# ============================================================
# DOWNLOAD
# ============================================================

def download_data(symbol: str) -> pd.DataFrame:

    data = yf.download(
        symbol,
        period="1mo",
        interval="5m",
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

    data = data[required].dropna()

    return data


# ============================================================
# TARGET
# ============================================================

def create_target(
    data: pd.DataFrame,
) -> pd.Series:

    target = pd.Series(
        "NO TRADE",
        index=data.index,
        dtype="object",
    )

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()

    n = len(data)

    for i in range(
        n - HORIZON - 1
    ):

        entry_index = i + 1

        entry = opens[entry_index]

        if not np.isfinite(entry) or entry <= 0:
            continue

        buy_target = (
            entry * (1 + TARGET_PCT)
        )

        buy_stop = (
            entry * (1 - STOP_PCT)
        )

        sell_target = (
            entry * (1 - TARGET_PCT)
        )

        sell_stop = (
            entry * (1 + STOP_PCT)
        )

        label = "NO TRADE"

        for j in range(
            entry_index,
            min(
                entry_index + HORIZON,
                n,
            ),
        ):

            high = highs[j]
            low = lows[j]

            buy_target_hit = (
                high >= buy_target
            )

            buy_stop_hit = (
                low <= buy_stop
            )

            sell_target_hit = (
                low <= sell_target
            )

            sell_stop_hit = (
                high >= sell_stop
            )

            # Conservative ambiguity handling.
            if (
                buy_target_hit
                and buy_stop_hit
            ):
                label = "NO TRADE"
                break

            if (
                sell_target_hit
                and sell_stop_hit
            ):
                label = "NO TRADE"
                break

            if buy_target_hit:
                label = "BUY"
                break

            if sell_target_hit:
                label = "SELL"
                break

        target.iloc[i] = label

    return target


# ============================================================
# PREPARE
# ============================================================

def prepare_dataset(
    data: pd.DataFrame,
) -> pd.DataFrame:

    data = add_technical_indicators(
        data.copy()
    )

    data["Target"] = create_target(
        data
    )

    data = data.iloc[
        : -(HORIZON + 1)
    ].copy()

    features = [
        feature
        for feature in INTRADAY_FEATURE_COLUMNS
        if feature in data.columns
    ]

    data = data.dropna(
        subset=features + ["Target"]
    )

    return data


# ============================================================
# MODEL
# ============================================================

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
) -> RandomForestClassifier:

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X, y)

    return model


# ============================================================
# TRADE GENERATION
# ============================================================

def generate_trades(
    data: pd.DataFrame,
    model: RandomForestClassifier,
    features: list[str],
) -> list[dict]:

    test = data.copy()

    X = test[features]

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    opens = test["Open"].to_numpy()
    highs = test["High"].to_numpy()
    lows = test["Low"].to_numpy()
    closes = test["Close"].to_numpy()

    trades = []

    for i in range(
        len(test) - HORIZON - 1
    ):

        prediction = predictions[i]

        confidence = float(
            np.max(probabilities[i])
        )

        # Locked threshold.
        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if prediction == "NO TRADE":
            continue

        entry_index = i + 1

        entry = opens[entry_index]

        if (
            not np.isfinite(entry)
            or entry <= 0
        ):
            continue

        if prediction == "BUY":

            target = (
                entry * (1 + TARGET_PCT)
            )

            stop = (
                entry * (1 - STOP_PCT)
            )

        else:

            target = (
                entry * (1 - TARGET_PCT)
            )

            stop = (
                entry * (1 + STOP_PCT)
            )

        result = None

        exit_reason = "TIME_EXIT"

        for j in range(
            entry_index,
            min(
                entry_index + HORIZON,
                len(test),
            ),
        ):

            high = highs[j]
            low = lows[j]

            if prediction == "BUY":

                target_hit = (
                    high >= target
                )

                stop_hit = (
                    low <= stop
                )

                if (
                    target_hit
                    and stop_hit
                ):
                    result = -STOP_PCT
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = TARGET_PCT
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -STOP_PCT
                    exit_reason = "STOP"
                    break

            else:

                target_hit = (
                    low <= target
                )

                stop_hit = (
                    high >= stop
                )

                if (
                    target_hit
                    and stop_hit
                ):
                    result = -STOP_PCT
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = TARGET_PCT
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -STOP_PCT
                    exit_reason = "STOP"
                    break

        # ----------------------------------------------------
        # TIME EXIT
        # ----------------------------------------------------

        if result is None:

            final_index = min(
                entry_index + HORIZON - 1,
                len(test) - 1,
            )

            final_price = closes[
                final_index
            ]

            if prediction == "BUY":

                result = (
                    final_price / entry
                ) - 1

            else:

                result = (
                    entry / final_price
                ) - 1

        trades.append(
            {
                "stock": None,
                "timestamp": test.index[i],
                "direction": prediction,
                "confidence": confidence,
                "gross_return": result,
                "exit_reason": exit_reason,
            }
        )

    return trades


# ============================================================
# STATISTICS
# ============================================================

def calculate_stats(
    trades: list[dict],
    round_trip_cost: float,
) -> dict:

    if not trades:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_return": 0.0,
            "net_return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }

    gross_returns = np.array(
        [
            trade["gross_return"]
            for trade in trades
        ],
        dtype=float,
    )

    # Cost is applied once per complete round trip.
    net_returns = (
        gross_returns
        - round_trip_cost
    )

    wins = net_returns[
        net_returns > 0
    ]

    losses = net_returns[
        net_returns < 0
    ]

    win_rate = (
        len(wins) / len(net_returns)
    )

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

        profit_factor = np.inf

    equity = np.cumsum(
        net_returns
    )

    running_max = np.maximum.accumulate(
        equity
    )

    drawdown = (
        equity - running_max
    )

    max_drawdown = (
        drawdown.min()
    )

    return {
        "trades": len(net_returns),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "gross_return": gross_returns.sum(),
        "net_return": net_returns.sum(),
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 70)
    print(
        "LOCKED 50% CONFIDENCE - COST SENSITIVITY"
    )
    print("#" * 70)

    all_trades = []

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 70)
        print(stock)
        print("=" * 70)

        print("Downloading...")

        try:

            raw = download_data(
                symbol
            )

            data = prepare_dataset(
                raw
            )

        except Exception as exc:

            print(
                f"ERROR: {exc}"
            )

            continue

        n = len(data)

        train_end = int(
            n * TRAIN_RATIO
        )

        validation_end = int(
            n
            * (
                TRAIN_RATIO
                + VALIDATION_RATIO
            )
        )

        features = [
            feature
            for feature in INTRADAY_FEATURE_COLUMNS
            if feature in data.columns
        ]

        train_data = data.iloc[
            :train_end
        ]

        test_data = data.iloc[
            validation_end:
        ]

        X_train = train_data[
            features
        ]

        y_train = train_data[
            "Target"
        ]

        print(
            f"Train={len(train_data)} "
            f"Test={len(test_data)}"
        )

        model = train_model(
            X_train,
            y_train,
        )

        trades = generate_trades(
            test_data,
            model,
            features,
        )

        for trade in trades:
            trade["stock"] = stock

        all_trades.extend(
            trades
        )

        print(
            f"Test trades: {len(trades)}"
        )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    print()
    print("#" * 70)
    print("COMBINED COST SENSITIVITY")
    print("#" * 70)

    print()
    print(
        f"{'Scenario':<22}"
        f"{'Trades':<10}"
        f"{'Win Rate':<12}"
        f"{'Net Return':<14}"
        f"{'PF':<10}"
        f"{'Max DD':<12}"
    )

    print("-" * 80)

    results = []

    for name, cost in COST_SCENARIOS.items():

        stats = calculate_stats(
            all_trades,
            cost,
        )

        print(
            f"{name:<22}"
            f"{stats['trades']:<10}"
            f"{stats['win_rate'] * 100:>8.2f}%"
            f"{stats['net_return'] * 100:>11.2f}%"
            f"{stats['profit_factor']:>10.3f}"
            f"{stats['max_drawdown'] * 100:>10.2f}%"
        )

        results.append(
            {
                "Scenario": name,
                "Round_Trip_Cost": cost,
                **stats,
            }
        )

    # ========================================================
    # BY STOCK
    # ========================================================

    print()
    print("#" * 70)
    print("BY STOCK - 0.10% ROUND-TRIP COST")
    print("#" * 70)

    cost = 0.0010

    for stock in STOCKS:

        stock_trades = [
            trade
            for trade in all_trades
            if trade["stock"] == stock
        ]

        stats = calculate_stats(
            stock_trades,
            cost,
        )

        print(
            f"{stock:<12}"
            f"Trades={stats['trades']:3d}  "
            f"Win={stats['win_rate'] * 100:6.2f}%  "
            f"Net={stats['net_return'] * 100:7.2f}%  "
            f"PF={stats['profit_factor']:.3f}  "
            f"DD={stats['max_drawdown'] * 100:7.2f}%"
        )

    # ========================================================
    # SAVE
    # ========================================================

    pd.DataFrame(
        all_trades
    ).to_csv(
        "locked_threshold_trades.csv",
        index=False,
    )

    pd.DataFrame(
        results
    ).to_csv(
        "cost_sensitivity_results.csv",
        index=False,
    )

    print()
    print("#" * 70)
    print("Saved:")
    print("locked_threshold_trades.csv")
    print("cost_sensitivity_results.csv")
    print("#" * 70)


if __name__ == "__main__":
    main()