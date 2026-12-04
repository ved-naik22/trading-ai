import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/intraday_multi_stock_validation.csv"

COSTS = [
    0.00,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
]


# ============================================================
# LOAD RESULTS
# ============================================================

def load_results():

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "symbol",
        "window",
        "test_trades",
        "test_pnl",
        "test_pf",
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return df


# ============================================================
# COMBINED COST TEST
# ============================================================

def combined_cost_test(df):

    total_trades = df["test_trades"].sum()
    gross_pnl = df["test_pnl"].sum()

    results = []

    for cost in COSTS:

        total_cost = total_trades * cost

        net_pnl = gross_pnl - total_cost

        results.append(
            {
                "cost_per_trade": cost,
                "total_trades": total_trades,
                "gross_pnl": gross_pnl,
                "total_cost": total_cost,
                "net_pnl": net_pnl,
            }
        )

    return pd.DataFrame(results)


# ============================================================
# PER-STOCK COST TEST
# ============================================================

def per_stock_cost_test(df):

    rows = []

    for symbol, group in df.groupby("symbol"):

        total_trades = group[
            "test_trades"
        ].sum()

        gross_pnl = group[
            "test_pnl"
        ].sum()

        for cost in COSTS:

            total_cost = (
                total_trades * cost
            )

            net_pnl = (
                gross_pnl - total_cost
            )

            rows.append(
                {
                    "symbol": symbol,
                    "cost_per_trade": cost,
                    "trades": total_trades,
                    "gross_pnl": gross_pnl,
                    "total_cost": total_cost,
                    "net_pnl": net_pnl,
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# BREAK-EVEN COST
# ============================================================

def calculate_break_even_cost(df):

    total_trades = df["test_trades"].sum()
    gross_pnl = df["test_pnl"].sum()

    if total_trades == 0:
        return 0

    return gross_pnl / total_trades


# ============================================================
# PER-STOCK BREAK-EVEN
# ============================================================

def calculate_stock_break_even(df):

    rows = []

    for symbol, group in df.groupby("symbol"):

        trades = group[
            "test_trades"
        ].sum()

        pnl = group[
            "test_pnl"
        ].sum()

        if trades > 0:
            breakeven = pnl / trades
        else:
            breakeven = 0

        rows.append(
            {
                "symbol": symbol,
                "trades": trades,
                "gross_pnl": pnl,
                "break_even_cost": breakeven,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# PROFITABLE WINDOWS AFTER COST
# ============================================================

def window_cost_test(df):

    rows = []

    for cost in COSTS:

        adjusted = df.copy()

        adjusted["net_pnl"] = (
            adjusted["test_pnl"]
            - adjusted["test_trades"] * cost
        )

        positive_windows = (
            adjusted["net_pnl"] > 0
        ).sum()

        total_windows = len(
            adjusted
        )

        total_pnl = adjusted[
            "net_pnl"
        ].sum()

        rows.append(
            {
                "cost_per_trade": cost,
                "net_pnl": total_pnl,
                "positive_windows":
                    positive_windows,
                "total_windows":
                    total_windows,
                "positive_window_pct":
                    (
                        positive_windows
                        / total_windows
                        * 100
                    ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("MULTI-STOCK INTRADAY TRANSACTION COST TEST")
    print("=" * 70)

    df = load_results()

    total_trades = df[
        "test_trades"
    ].sum()

    gross_pnl = df[
        "test_pnl"
    ].sum()

    total_windows = len(df)

    print(
        f"\nTotal unseen trades: "
        f"{total_trades}"
    )

    print(
        f"Gross P&L: "
        f"{gross_pnl:.4f}%"
    )

    print(
        f"Total windows: "
        f"{total_windows}"
    )

    # ========================================================
    # BREAK-EVEN
    # ========================================================

    breakeven = calculate_break_even_cost(
        df
    )

    print("\n")
    print("=" * 70)
    print("COMBINED BREAK-EVEN COST")
    print("=" * 70)

    print(
        f"Break-even cost per trade: "
        f"{breakeven:.5f}%"
    )

    print(
        f"Equivalent basis points: "
        f"{breakeven * 100:.2f} bps"
    )

    # ========================================================
    # COMBINED TEST
    # ========================================================

    combined = combined_cost_test(
        df
    )

    print("\n")
    print("=" * 70)
    print("COMBINED COST SENSITIVITY")
    print("=" * 70)

    print(
        combined.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    # ========================================================
    # PER-STOCK BREAK-EVEN
    # ========================================================

    stock_break_even = (
        calculate_stock_break_even(df)
    )

    print("\n")
    print("=" * 70)
    print("PER-STOCK BREAK-EVEN COST")
    print("=" * 70)

    print(
        stock_break_even.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    # ========================================================
    # PER-STOCK COST AT 0.05%
    # ========================================================

    stock_cost = per_stock_cost_test(
        df
    )

    cost_005 = stock_cost[
        stock_cost["cost_per_trade"] == 0.05
    ].copy()

    print("\n")
    print("=" * 70)
    print("PER-STOCK RESULT AT 0.05% COST")
    print("=" * 70)

    print(
        cost_005.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    # ========================================================
    # WINDOW STABILITY
    # ========================================================

    windows = window_cost_test(
        df
    )

    print("\n")
    print("=" * 70)
    print("WINDOW STABILITY AFTER COST")
    print("=" * 70)

    print(
        windows.to_string(
            index=False,
            float_format=lambda x:
            f"{x:.4f}"
        )
    )

    # ========================================================
    # SAVE
    # ========================================================

    combined_file = (
        "data/"
        "intraday_multi_stock_cost_results.csv"
    )

    stock_file = (
        "data/"
        "intraday_multi_stock_cost_by_stock.csv"
    )

    window_file = (
        "data/"
        "intraday_multi_stock_cost_by_window.csv"
    )

    combined.to_csv(
        combined_file,
        index=False
    )

    stock_cost.to_csv(
        stock_file,
        index=False
    )

    windows.to_csv(
        window_file,
        index=False
    )

    # ========================================================
    # FINAL INTERPRETATION
    # ========================================================

    print("\n")
    print("=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if gross_pnl <= 0:

        print(
            "The strategy is already negative "
            "before transaction costs."
        )

    elif breakeven < 0.03:

        print(
            "WARNING: The edge is very thin. "
            "Small trading costs can remove it."
        )

    elif breakeven < 0.05:

        print(
            "The strategy has a modest cost buffer, "
            "but realistic execution costs need careful testing."
        )

    else:

        print(
            "The strategy has a comparatively "
            "larger gross-cost buffer."
        )

    print(
        "\nDo NOT use these results as live-trading "
        "proof. They are still backtest results."
    )

    print("\nSaved files:")

    print(combined_file)
    print(stock_file)
    print(window_file)


if __name__ == "__main__":
    main()
    