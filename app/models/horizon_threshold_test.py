from __future__ import annotations

import pandas as pd

from app.data.market_data import get_historical_data
from app.analysis.indicators import add_technical_indicators


STOCKS = {
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "RELIANCE": "RELIANCE.NS",
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
}

HORIZONS = {
    "5m": 1,
    "10m": 2,
    "15m": 3,
    "30m": 6,
    "60m": 12,
}

THRESHOLDS = [
    0.0010,  # 0.10%
    0.0020,  # 0.20%
    0.0030,  # 0.30%
    0.0040,  # 0.40%
    0.0050,  # 0.50%
]


def analyze_stock(name: str, symbol: str) -> pd.DataFrame | None:

    print()
    print("=" * 70)
    print(f"ANALYZING {name} ({symbol})")
    print("=" * 70)

    try:
        data = get_historical_data(
            symbol,
            period="1mo",
            interval="5m",
        )

        if data.empty:
            print("No data returned.")
            return None

        print(f"Raw candles: {len(data)}")

        # Add indicators mainly to ensure the same cleaned
        # research data pipeline is being used.
        data = add_technical_indicators(data)

        data = data.copy()

        # -------------------------------------------------
        # Calculate future returns
        # -------------------------------------------------

        for horizon_name, periods in HORIZONS.items():

            future_close = data["Close"].shift(-periods)

            column_name = (
                f"Future_Return_{horizon_name}"
            )

            data[column_name] = (
                future_close / data["Close"]
            ) - 1.0

        # Remove rows where the longest horizon
        # cannot be calculated.
        data = data.dropna(
            subset=[
                "Future_Return_60m"
            ]
        )

        results = []

        # -------------------------------------------------
        # Test every horizon + threshold combination
        # -------------------------------------------------

        for horizon_name in HORIZONS:

            return_column = (
                f"Future_Return_{horizon_name}"
            )

            future_returns = data[
                return_column
            ]

            for threshold in THRESHOLDS:

                up = (
                    future_returns
                    >= threshold
                )

                down = (
                    future_returns
                    <= -threshold
                )

                neutral = ~(
                    up | down
                )

                total = len(
                    future_returns
                )

                up_count = int(
                    up.sum()
                )

                down_count = int(
                    down.sum()
                )

                neutral_count = int(
                    neutral.sum()
                )

                # -------------------------------------------------
                # Directional opportunity rate
                # -------------------------------------------------

                directional_count = (
                    up_count + down_count
                )

                directional_rate = (
                    directional_count / total
                    if total
                    else 0
                )

                # -------------------------------------------------
                # Average absolute movement
                # -------------------------------------------------

                average_move = (
                    future_returns
                    .abs()
                    .mean()
                )

                # -------------------------------------------------
                # Average positive/negative move
                # -------------------------------------------------

                positive_returns = (
                    future_returns[
                        future_returns > 0
                    ]
                )

                negative_returns = (
                    future_returns[
                        future_returns < 0
                    ]
                )

                average_positive = (
                    positive_returns.mean()
                    if len(
                        positive_returns
                    ) > 0
                    else 0
                )

                average_negative = (
                    negative_returns.mean()
                    if len(
                        negative_returns
                    ) > 0
                    else 0
                )

                results.append(
                    {
                        "Stock": name,
                        "Horizon": horizon_name,
                        "Threshold": threshold,
                        "Total": total,
                        "UP": up_count,
                        "DOWN": down_count,
                        "NEUTRAL": neutral_count,
                        "Directional_Rate":
                            directional_rate,
                        "Average_Abs_Move":
                            average_move,
                        "Average_Up_Move":
                            average_positive,
                        "Average_Down_Move":
                            average_negative,
                    }
                )

        return pd.DataFrame(results)

    except Exception as error:

        print()
        print(
            f"ERROR for {name}:"
        )
        print(error)

        return None


def print_stock_summary(
    results: pd.DataFrame,
    stock_name: str,
) -> None:

    stock = results[
        results["Stock"] == stock_name
    ].copy()

    print()
    print("-" * 70)
    print(
        f"{stock_name} — OPPORTUNITY RATE"
    )
    print("-" * 70)

    pivot = stock.pivot(
        index="Horizon",
        columns="Threshold",
        values="Directional_Rate",
    )

    pivot = pivot.reindex(
        list(HORIZONS.keys())
    )

    pivot.columns = [
        f"{threshold:.2%}"
        for threshold in pivot.columns
    ]

    print(
        pivot.to_string(
            formatters={
                column: "{:.2%}".format
                for column in pivot.columns
            }
        )
    )


def print_overall_summary(
    results: pd.DataFrame,
) -> None:

    print()
    print("#" * 70)
    print("OVERALL OPPORTUNITY SUMMARY")
    print("#" * 70)

    grouped = (
        results
        .groupby(
            ["Horizon", "Threshold"]
        )
        .agg(
            Stocks=("Stock", "count"),
            Average_Directional_Rate=(
                "Directional_Rate",
                "mean",
            ),
            Average_Abs_Move=(
                "Average_Abs_Move",
                "mean",
            ),
            Average_Up_Move=(
                "Average_Up_Move",
                "mean",
            ),
            Average_Down_Move=(
                "Average_Down_Move",
                "mean",
            ),
        )
        .reset_index()
    )

    grouped = grouped.sort_values(
        [
            "Horizon",
            "Threshold",
        ]
    )

    print()

    print(
        grouped.to_string(
            index=False,
            formatters={
                "Threshold":
                    "{:.2%}".format,
                "Average_Directional_Rate":
                    "{:.2%}".format,
                "Average_Abs_Move":
                    "{:.3%}".format,
                "Average_Up_Move":
                    "{:.3%}".format,
                "Average_Down_Move":
                    "{:.3%}".format,
            },
        )
    )


def print_best_combinations(
    results: pd.DataFrame,
) -> None:

    print()
    print("#" * 70)
    print("HIGHEST OPPORTUNITY COMBINATIONS")
    print("#" * 70)

    grouped = (
        results
        .groupby(
            ["Horizon", "Threshold"]
        )
        .agg(
            Average_Directional_Rate=(
                "Directional_Rate",
                "mean",
            ),
            Average_Abs_Move=(
                "Average_Abs_Move",
                "mean",
            ),
        )
        .reset_index()
    )

    grouped = grouped.sort_values(
        "Average_Directional_Rate",
        ascending=False,
    )

    print()

    print(
        grouped.head(10).to_string(
            index=False,
            formatters={
                "Threshold":
                    "{:.2%}".format,
                "Average_Directional_Rate":
                    "{:.2%}".format,
                "Average_Abs_Move":
                    "{:.3%}".format,
            },
        )
    )


def main():

    print("#" * 70)
    print("INTRADAY HORIZON + THRESHOLD ANALYSIS")
    print("#" * 70)

    all_results = []

    for name, symbol in STOCKS.items():

        result = analyze_stock(
            name,
            symbol,
        )

        if result is not None:

            all_results.append(
                result
            )

    if not all_results:

        print()
        print(
            "No successful stock analysis."
        )

        return

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # -------------------------------------------------
    # Individual stock summaries
    # -------------------------------------------------

    for stock_name in STOCKS:

        print_stock_summary(
            results,
            stock_name,
        )

    # -------------------------------------------------
    # Overall summary
    # -------------------------------------------------

    print_overall_summary(
        results
    )

    # -------------------------------------------------
    # Best combinations
    # -------------------------------------------------

    print_best_combinations(
        results
    )

    # -------------------------------------------------
    # Save results
    # -------------------------------------------------

    output_file = (
        "horizon_threshold_results.csv"
    )

    results.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        f"Results saved to: {output_file}"
    )

    print()
    print("#" * 70)
    print(
        "HORIZON + THRESHOLD TEST COMPLETE"
    )
    print("#" * 70)


if __name__ == "__main__":
    main()