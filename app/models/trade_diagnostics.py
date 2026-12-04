from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from app.models.trade_design_cost_test import (
    STOCKS,
    TRADE_DESIGNS,
    CONFIDENCE_THRESHOLD,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    RANDOM_STATE,
    download_data,
    prepare_dataset,
    simulate_trades,
)
from app.models.intraday_features import (
    INTRADAY_FEATURE_COLUMNS,
)


# ============================================================
# ONLY DIAGNOSE B AND C
# ============================================================

DESIGNS = {
    "B_30m_030",
    "C_60m_030",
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
# SAFE PROFIT FACTOR
# ============================================================

def profit_factor(
    returns: pd.Series,
) -> float:

    wins = returns[returns > 0].sum()
    losses = abs(
        returns[returns < 0].sum()
    )

    if losses == 0:
        return float("inf")

    return wins / losses


# ============================================================
# SUMMARY
# ============================================================

def print_trade_summary(
    trades: list[dict],
    title: str,
):

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    if not trades:

        print("No trades.")
        return

    df = pd.DataFrame(trades)

    returns = df["gross_return"]

    print()
    print(f"Trades       : {len(df)}")
    print(
        f"Gross return : {returns.sum() * 100:.2f}%"
    )
    print(
        f"Win rate     : {(returns > 0).mean() * 100:.2f}%"
    )
    print(
        f"Avg trade    : {returns.mean() * 100:.4f}%"
    )
    print(
        f"Profit factor: {profit_factor(returns):.3f}"
    )

    # --------------------------------------------------------
    # Direction
    # --------------------------------------------------------

    print()
    print("BY DIRECTION")
    print("-" * 80)

    for direction in [
        "BUY",
        "SELL",
    ]:

        subset = df[
            df["direction"] == direction
        ]

        if subset.empty:
            continue

        r = subset["gross_return"]

        print(
            f"{direction:<8}"
            f" Trades={len(subset):4d}"
            f"  Win={((r > 0).mean() * 100):7.2f}%"
            f"  Return={r.sum() * 100:8.2f}%"
            f"  Avg={r.mean() * 100:8.4f}%"
            f"  PF={profit_factor(r):.3f}"
        )

    # --------------------------------------------------------
    # Exit reason
    # --------------------------------------------------------

    print()
    print("BY EXIT REASON")
    print("-" * 80)

    for reason in sorted(
        df["exit_reason"].unique()
    ):

        subset = df[
            df["exit_reason"] == reason
        ]

        r = subset["gross_return"]

        print(
            f"{reason:<18}"
            f" Trades={len(subset):4d}"
            f"  Return={r.sum() * 100:8.2f}%"
            f"  Avg={r.mean() * 100:8.4f}%"
        )

    # --------------------------------------------------------
    # Confidence bands
    # --------------------------------------------------------

    print()
    print("BY CONFIDENCE")
    print("-" * 80)

    bands = [
        ("50-55%", 0.50, 0.55),
        ("55-60%", 0.55, 0.60),
        ("60-65%", 0.60, 0.65),
        ("65-70%", 0.65, 0.70),
        ("70%+", 0.70, 1.01),
    ]

    for name, low, high in bands:

        subset = df[
            (df["confidence"] >= low)
            & (df["confidence"] < high)
        ]

        if subset.empty:
            print(
                f"{name:<10} Trades=   0"
            )
            continue

        r = subset["gross_return"]

        print(
            f"{name:<10}"
            f" Trades={len(subset):4d}"
            f"  Win={((r > 0).mean() * 100):7.2f}%"
            f"  Return={r.sum() * 100:8.2f}%"
            f"  Avg={r.mean() * 100:8.4f}%"
            f"  PF={profit_factor(r):.3f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("#" * 80)
    print("B/C TRADE DIAGNOSTICS")
    print("#" * 80)

    print()
    print(
        "Confidence threshold locked at 50%"
    )

    all_trades = []

    for stock, symbol in STOCKS.items():

        print()
        print("=" * 80)
        print(stock)
        print("=" * 80)

        try:

            raw_data = download_data(
                symbol
            )

        except Exception as exc:

            print(
                f"Download error: {exc}"
            )
            continue

        for design_name in DESIGNS:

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
                f"\nRunning {design_name}..."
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
                    f"Trades: {len(trades)}"
                )

            except Exception as exc:

                print(
                    f"Error: {exc}"
                )

    # ========================================================
    # COMBINED DIAGNOSTICS
    # ========================================================

    for design_name in DESIGNS:

        trades = [
            trade
            for trade in all_trades
            if trade["design"]
            == design_name
        ]

        print_trade_summary(
            trades,
            f"COMBINED {design_name}",
        )

    # ========================================================
    # PER STOCK
    # ========================================================

    print()
    print("#" * 80)
    print("PER-STOCK SUMMARY")
    print("#" * 80)

    for design_name in DESIGNS:

        print()
        print(
            f"--- {design_name} ---"
        )

        for stock in STOCKS:

            trades = [
                trade
                for trade in all_trades
                if trade["design"]
                == design_name
                and trade["stock"]
                == stock
            ]

            if not trades:
                continue

            returns = pd.Series(
                [
                    t["gross_return"]
                    for t in trades
                ]
            )

            print(
                f"{stock:<12}"
                f" Trades={len(trades):4d}"
                f"  Win={((returns > 0).mean() * 100):7.2f}%"
                f"  Return={returns.sum() * 100:8.2f}%"
                f"  PF={profit_factor(returns):.3f}"
            )

    # ========================================================
    # SAVE
    # ========================================================

    output = pd.DataFrame(
        all_trades
    )

    output.to_csv(
        "trade_diagnostics.csv",
        index=False,
    )

    print()
    print("#" * 80)
    print(
        "Saved: trade_diagnostics.csv"
    )
    print("#" * 80)


if __name__ == "__main__":
    main()
    