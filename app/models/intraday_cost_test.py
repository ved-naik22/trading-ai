from pathlib import Path

import pandas as pd


INPUT = Path(
    "data/intraday/intraday_target_comparison_results.csv"
)


def main():

    df = pd.read_csv(INPUT)

    # Design 1 only
    df = df[
        (df["design"] == 1)
    ].copy()

    print("\n" + "=" * 70)
    print("DESIGN 1 COST SENSITIVITY")
    print("=" * 70)

    print(
        "\nBase strategy:"
        "\nTarget = 0.20%"
        "\nStop   = 0.15%"
        "\nHorizon = 3 bars"
    )

    total_trades = int(
        df["test_trades"].sum()
    )

    gross_pnl = float(
        df["test_pnl"].sum()
    )

    print(
        f"\nTotal trades : {total_trades}"
    )

    print(
        f"Gross P&L    : {gross_pnl:.4f}%"
    )

    print("\nCost sensitivity:")
    print("-" * 70)

    # Cost per completed trade in percentage points.
    costs = [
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

    for cost in costs:

        net_pnl = (
            gross_pnl
            - total_trades * cost
        )

        print(
            f"Cost {cost:>6.3f}% "
            f"| Net P&L = {net_pnl:>8.4f}%"
        )

    print("\n" + "=" * 70)

    print(
        "\nNOTE:"
        "\nThese costs are sensitivity assumptions,"
        "\nnot claims about actual Groww charges."
    )


if __name__ == "__main__":
    main()