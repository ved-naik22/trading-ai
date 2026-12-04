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


# ------------------------------------------------------------
# Trade designs
# ------------------------------------------------------------

TRADE_DESIGNS = {
    "A_30m_020": {
        "horizon": 6,
        "target": 0.0020,
        "stop": 0.0020,
    },
    "B_30m_030": {
        "horizon": 6,
        "target": 0.0030,
        "stop": 0.0030,
    },
    "C_60m_030": {
        "horizon": 12,
        "target": 0.0030,
        "stop": 0.0030,
    },
}


# ------------------------------------------------------------
# Locked model settings
# ------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.50

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

RANDOM_STATE = 42


# ------------------------------------------------------------
# Cost scenarios
# ------------------------------------------------------------

COST_SCENARIOS = {
    "ZERO_COST": 0.0000,
    "0.05%_ROUND_TRIP": 0.0005,
    "0.10%_ROUND_TRIP": 0.0010,
    "0.20%_ROUND_TRIP": 0.0020,
}


# ============================================================
# DOWNLOAD DATA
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
# CREATE TARGET
# ============================================================

def create_target(
    data: pd.DataFrame,
    horizon: int,
    target_pct: float,
    stop_pct: float,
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
        n - horizon - 1
    ):

        entry_index = i + 1

        entry = opens[entry_index]

        if (
            not np.isfinite(entry)
            or entry <= 0
        ):
            continue

        buy_target = (
            entry * (1 + target_pct)
        )

        buy_stop = (
            entry * (1 - stop_pct)
        )

        sell_target = (
            entry * (1 - target_pct)
        )

        sell_stop = (
            entry * (1 + stop_pct)
        )

        label = "NO TRADE"

        for j in range(
            entry_index,
            min(
                entry_index + horizon,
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

            # Conservative treatment when both
            # target and stop occur in the same candle.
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
# PREPARE DATA
# ============================================================

def prepare_dataset(
    raw_data: pd.DataFrame,
    horizon: int,
    target_pct: float,
    stop_pct: float,
) -> pd.DataFrame:

    data = add_technical_indicators(
        raw_data.copy()
    )

    data["Target"] = create_target(
        data,
        horizon,
        target_pct,
        stop_pct,
    )

    # Remove rows that cannot have a complete target window.
    if horizon + 1 < len(data):
        data = data.iloc[
            : -(horizon + 1)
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
# TRAIN MODEL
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

    model.fit(
        X,
        y,
    )

    return model


# ============================================================
# SIMULATE TRADES
# ============================================================

def simulate_trades(
    data: pd.DataFrame,
    model: RandomForestClassifier,
    features: list[str],
    horizon: int,
    target_pct: float,
    stop_pct: float,
) -> list[dict]:

    X = data[features]

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    opens = data["Open"].to_numpy()
    highs = data["High"].to_numpy()
    lows = data["Low"].to_numpy()
    closes = data["Close"].to_numpy()

    trades = []

    for i in range(
        len(data) - horizon - 1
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

            target_price = (
                entry * (1 + target_pct)
            )

            stop_price = (
                entry * (1 - stop_pct)
            )

        else:

            target_price = (
                entry * (1 - target_pct)
            )

            stop_price = (
                entry * (1 + stop_pct)
            )

        result = None
        exit_reason = "TIME_EXIT"

        for j in range(
            entry_index,
            min(
                entry_index + horizon,
                len(data),
            ),
        ):

            high = highs[j]
            low = lows[j]

            if prediction == "BUY":

                target_hit = (
                    high >= target_price
                )

                stop_hit = (
                    low <= stop_price
                )

                if (
                    target_hit
                    and stop_hit
                ):
                    result = -stop_pct
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = target_pct
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -stop_pct
                    exit_reason = "STOP"
                    break

            else:

                target_hit = (
                    low <= target_price
                )

                stop_hit = (
                    high >= stop_price
                )

                if (
                    target_hit
                    and stop_hit
                ):
                    result = -stop_pct
                    exit_reason = (
                        "STOP_AMBIGUOUS"
                    )
                    break

                if target_hit:
                    result = target_pct
                    exit_reason = "TARGET"
                    break

                if stop_hit:
                    result = -stop_pct
                    exit_reason = "STOP"
                    break

        # ----------------------------------------------------
        # TIME EXIT
        # ----------------------------------------------------

        if result is None:

            final_index = min(
                entry_index + horizon - 1,
                len(data) - 1,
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
                "timestamp": data.index[i],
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
        len(wins)
        / len(net_returns)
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

    max_drawdown = drawdown.min()

    return {
        "trades": len(net_returns),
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

    print("#" * 78)
    print(
        "TRADE DESIGN COST COMPARISON"
    )
    print("#" * 78)

    print()
    print(
        "Confidence threshold: 50% LOCKED"
    )

    print()
    print(
        "A = 30m / 0.20%"
    )
    print(
        "B = 30m / 0.30%"
    )
    print(
        "C = 60m / 0.30%"
    )

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    all_results = []

    all_trades = []

    # --------------------------------------------------------
    # Process every stock and design
    # --------------------------------------------------------

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 78)
        print(stock)
        print("=" * 78)

        print("Downloading...")

        try:
            raw_data = download_data(
                symbol
            )

        except Exception as exc:

            print(
                f"ERROR downloading {stock}: {exc}"
            )

            continue

        for design_name, config in TRADE_DESIGNS.items():

            horizon = config["horizon"]
            target_pct = config["target"]
            stop_pct = config["stop"]

            print()
            print(
                f"Testing {design_name}..."
            )

            try:

                data = prepare_dataset(
                    raw_data,
                    horizon,
                    target_pct,
                    stop_pct,
                )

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

                model = train_model(
                    train_data[features],
                    train_data["Target"],
                )

                trades = simulate_trades(
                    test_data,
                    model,
                    features,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                for trade in trades:
                    trade["stock"] = stock
                    trade["design"] = design_name

                all_trades.extend(
                    trades
                )

                print(
                    f"Train={len(train_data)} "
                    f"Test={len(test_data)} "
                    f"Trades={len(trades)}"
                )

                # ------------------------------------------------
                # Cost scenarios for this stock/design
                # ------------------------------------------------

                for (
                    cost_name,
                    cost,
                ) in COST_SCENARIOS.items():

                    stats = calculate_stats(
                        trades,
                        cost,
                    )

                    all_results.append(
                        {
                            "stock": stock,
                            "design": design_name,
                            "cost_scenario": cost_name,
                            "round_trip_cost": cost,
                            **stats,
                        }
                    )

            except Exception as exc:

                print(
                    f"ERROR testing "
                    f"{design_name}: {exc}"
                )

    # ========================================================
    # COMBINED RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    print()
    print("#" * 78)
    print(
        "COMBINED RESULTS"
    )
    print("#" * 78)

    for design_name in TRADE_DESIGNS:

        print()
        print("=" * 78)
        print(design_name)
        print("=" * 78)

        design_trades = [
            trade
            for trade in all_trades
            if trade["design"] == design_name
        ]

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

        for (
            cost_name,
            cost,
        ) in COST_SCENARIOS.items():

            stats = calculate_stats(
                design_trades,
                cost,
            )

            print(
                f"{cost_name:<22}"
                f"{stats['trades']:<10}"
                f"{stats['win_rate'] * 100:>8.2f}%"
                f"{stats['net_return'] * 100:>11.2f}%"
                f"{stats['profit_factor']:>10.3f}"
                f"{stats['max_drawdown'] * 100:>10.2f}%"
            )

    # ========================================================
    # ZERO-COST COMPARISON
    # ========================================================

    print()
    print("#" * 78)
    print(
        "DESIGN COMPARISON - ZERO COST"
    )
    print("#" * 78)

    print()
    print(
        f"{'Design':<18}"
        f"{'Trades':<10}"
        f"{'Win Rate':<12}"
        f"{'Gross Return':<15}"
        f"{'PF':<10}"
        f"{'Max DD':<12}"
    )

    print("-" * 78)

    for design_name in TRADE_DESIGNS:

        design_trades = [
            trade
            for trade in all_trades
            if trade["design"] == design_name
        ]

        stats = calculate_stats(
            design_trades,
            0.0,
        )

        print(
            f"{design_name:<18}"
            f"{stats['trades']:<10}"
            f"{stats['win_rate'] * 100:>8.2f}%"
            f"{stats['gross_return'] * 100:>12.2f}%"
            f"{stats['profit_factor']:>10.3f}"
            f"{stats['max_drawdown'] * 100:>10.2f}%"
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df.to_csv(
        "trade_design_cost_results.csv",
        index=False,
    )

    pd.DataFrame(
        all_trades
    ).to_csv(
        "trade_design_trades.csv",
        index=False,
    )

    print()
    print("#" * 78)
    print("Saved:")
    print("trade_design_cost_results.csv")
    print("trade_design_trades.csv")
    print("#" * 78)


if __name__ == "__main__":
    main()