from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from app.models.trade_design_cost_test import (
    STOCKS,
    TRADE_DESIGNS,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    RANDOM_STATE,
    download_data,
    prepare_dataset,
)
from app.models.intraday_features import (
    INTRADAY_FEATURE_COLUMNS,
)

warnings.filterwarnings("ignore")


# ============================================================
# LOCKED STRATEGIES
# ============================================================

STRATEGIES = {
    "B_SELL_50": {
        "design": "B_30m_030",
        "direction": "SELL",
        "confidence": 0.50,
    },

    "C_SELL_55": {
        "design": "C_60m_030",
        "direction": "SELL",
        "confidence": 0.55,
    },
}


# ============================================================
# COST SCENARIOS
# ============================================================

COST_SCENARIOS = {
    "ZERO_COST": 0.00000,
    "0.025%_ROUND_TRIP": 0.00025,
    "0.05%_ROUND_TRIP": 0.00050,
    "0.075%_ROUND_TRIP": 0.00075,
    "0.10%_ROUND_TRIP": 0.00100,
    "0.15%_ROUND_TRIP": 0.00150,
    "0.20%_ROUND_TRIP": 0.00200,
}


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
# GENERATE RAW TRADES
# ============================================================

def generate_trades(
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

        # ----------------------------------------------------
        # LOCKED FILTER
        # ----------------------------------------------------

        if prediction != "SELL":
            continue

        if confidence < 0.55:
            continue

        entry_index = i + 1

        entry = opens[entry_index]

        if (
            not np.isfinite(entry)
            or entry <= 0
        ):
            continue

        target_price = (
            entry * (1 - target_pct)
        )

        stop_price = (
            entry * (1 + stop_pct)
        )

        result = None
        exit_reason = "TIME_EXIT"

        # ----------------------------------------------------
        # TRADE PATH
        # ----------------------------------------------------

        for j in range(
            entry_index,
            min(
                entry_index + horizon,
                len(data),
            ),
        ):

            high = highs[j]
            low = lows[j]

            target_hit = (
                low <= target_price
            )

            stop_hit = (
                high >= stop_price
            )

            # Conservative ambiguity rule.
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
    cost: float,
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

    gross = np.array(
        [
            trade["gross_return"]
            for trade in trades
        ],
        dtype=float,
    )

    net = gross - cost

    wins = net[net > 0]
    losses = net[net < 0]

    gross_profit = wins.sum()

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        pf = (
            gross_profit
            / gross_loss
        )

    else:

        pf = np.inf

    equity = np.cumsum(net)

    running_max = np.maximum.accumulate(
        equity
    )

    drawdown = (
        equity - running_max
    )

    return {
        "trades": len(net),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (
            len(wins) / len(net)
        ),
        "gross_return": gross.sum(),
        "net_return": net.sum(),
        "profit_factor": pf,
        "max_drawdown": drawdown.min(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 82)
    print(
        "LOCKED FILTER COST SENSITIVITY"
    )
    print("#" * 82)

    print()
    print(
        "NO FURTHER FILTER TUNING"
    )

    print()
    print(
        "B = SELL >= 50%"
    )

    print(
        "C = SELL >= 55%"
    )

    all_trades = []

    # ========================================================
    # PROCESS STOCKS
    # ========================================================

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 82)
        print(stock)
        print("=" * 82)

        try:

            raw_data = download_data(
                symbol
            )

        except Exception as exc:

            print(
                f"Download error: {exc}"
            )

            continue

        for strategy_name, strategy in STRATEGIES.items():

            design_name = strategy[
                "design"
            ]

            config = TRADE_DESIGNS[
                design_name
            ]

            horizon = config[
                "horizon"
            ]

            target_pct = config[
                "target"
            ]

            stop_pct = config[
                "stop"
            ]

            print(
                f"\nRunning {strategy_name}..."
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
                    for feature
                    in INTRADAY_FEATURE_COLUMNS
                    if feature in data.columns
                ]

                train_data = data.iloc[
                    :train_end
                ]

                # IMPORTANT:
                # The model is trained only on the
                # original training period.
                # Validation remains used for filter
                # selection from the previous experiment.
                #
                # Here we evaluate the already locked
                # filter on the untouched test period.

                test_data = data.iloc[
                    validation_end:
                ]

                model = train_model(
                    train_data[features],
                    train_data["Target"],
                )

                trades = generate_trades(
                    test_data,
                    model,
                    features,
                    horizon,
                    target_pct,
                    stop_pct,
                )

                for trade in trades:

                    trade["stock"] = stock
                    trade["strategy"] = (
                        strategy_name
                    )

                all_trades.extend(
                    trades
                )

                print(
                    f"Test trades: {len(trades)}"
                )

            except Exception as exc:

                print(
                    f"Error: {exc}"
                )

    # ========================================================
    # COMBINED COST SENSITIVITY
    # ========================================================

    print()
    print("#" * 82)
    print(
        "COMBINED COST SENSITIVITY"
    )
    print("#" * 82)

    for strategy_name in STRATEGIES:

        print()
        print("=" * 82)
        print(strategy_name)
        print("=" * 82)

        trades = [
            trade
            for trade in all_trades
            if trade["strategy"]
            == strategy_name
        ]

        print()
        print(
            f"{'Scenario':<24}"
            f"{'Trades':<10}"
            f"{'Win Rate':<12}"
            f"{'Net Return':<14}"
            f"{'PF':<10}"
            f"{'Max DD':<12}"
        )

        print("-" * 82)

        for name, cost in COST_SCENARIOS.items():

            s = calculate_stats(
                trades,
                cost,
            )

            print(
                f"{name:<24}"
                f"{s['trades']:<10}"
                f"{s['win_rate'] * 100:>8.2f}%"
                f"{s['net_return'] * 100:>11.2f}%"
                f"{s['profit_factor']:>10.3f}"
                f"{s['max_drawdown'] * 100:>10.2f}%"
            )

    # ========================================================
    # EXIT BREAKDOWN
    # ========================================================

    print()
    print("#" * 82)
    print(
        "EXIT BREAKDOWN"
    )
    print("#" * 82)

    for strategy_name in STRATEGIES:

        trades = [
            trade
            for trade in all_trades
            if trade["strategy"]
            == strategy_name
        ]

        df = pd.DataFrame(trades)

        print()
        print(
            f"--- {strategy_name} ---"
        )

        if df.empty:
            continue

        for reason in sorted(
            df["exit_reason"].unique()
        ):

            subset = df[
                df["exit_reason"]
                == reason
            ]

            returns = subset[
                "gross_return"
            ]

            print(
                f"{reason:<18}"
                f" Trades={len(subset):4d}"
                f"  Return={returns.sum() * 100:8.2f}%"
                f"  Avg={returns.mean() * 100:8.4f}%"
            )

    # ========================================================
    # PER STOCK AT 0.10% COST
    # ========================================================

    print()
    print("#" * 82)
    print(
        "PER STOCK - 0.10% ROUND-TRIP COST"
    )
    print("#" * 82)

    for strategy_name in STRATEGIES:

        print()
        print(
            f"--- {strategy_name} ---"
        )

        for stock in STOCKS:

            trades = [
                trade
                for trade in all_trades
                if trade["strategy"]
                == strategy_name
                and trade["stock"]
                == stock
            ]

            s = calculate_stats(
                trades,
                0.0010,
            )

            print(
                f"{stock:<12}"
                f" Trades={s['trades']:4d}"
                f"  Win={s['win_rate'] * 100:7.2f}%"
                f"  Net={s['net_return'] * 100:8.2f}%"
                f"  PF={s['profit_factor']:.3f}"
                f"  DD={s['max_drawdown'] * 100:8.2f}%"
            )

    # ========================================================
    # SAVE
    # ========================================================

    pd.DataFrame(
        all_trades
    ).to_csv(
        "locked_filter_trades.csv",
        index=False,
    )

    print()
    print("#" * 82)
    print(
        "Saved: locked_filter_trades.csv"
    )
    print("#" * 82)


if __name__ == "__main__":
    main()