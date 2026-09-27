import pandas as pd

from app.data.live_data import HistoricalDataProvider
from app.analysis.indicators import add_technical_indicators
from app.models.intraday_features import (
    create_intraday_model_dataset,
)


SYMBOL = "HDFCBANK.NS"

THRESHOLDS = [
    0.0005,   # 0.05%
    0.0010,   # 0.10%
    0.0015,   # 0.15%
    0.0020,   # 0.20%
    0.0025,   # 0.25%
]


def main():

    print("=" * 60)
    print("TRADING AI - INTRADAY TARGET THRESHOLD TEST")
    print("=" * 60)

    print(f"Symbol: {SYMBOL}")
    print("Interval: 5 minutes")
    print()

    # ---------------------------------------------------------
    # LOAD MARKET DATA ONCE
    # ---------------------------------------------------------

    provider = HistoricalDataProvider()

    candles = provider.get_candles(
        symbol=SYMBOL,
        interval="5m",
        limit=5000,
        period="1mo",
    )

    print(
        f"Raw candles received: "
        f"{len(candles)}"
    )

    print(
        f"Start: {candles.index[0]}"
    )

    print(
        f"End:   {candles.index[-1]}"
    )

    print()

    # ---------------------------------------------------------
    # CALCULATE INDICATORS ONCE
    # ---------------------------------------------------------

    technical_data = add_technical_indicators(
        candles
    )

    # ---------------------------------------------------------
    # TEST EACH THRESHOLD
    # ---------------------------------------------------------

    results = []

    for threshold in THRESHOLDS:

        dataset = create_intraday_model_dataset(
            technical_data,
            threshold=threshold,
        )

        total = len(dataset)

        counts = (
            dataset["Target"]
            .value_counts()
            .reindex(
                [-1, 0, 1],
                fill_value=0,
            )
        )

        sell_count = int(
            counts.loc[-1]
        )

        no_trade_count = int(
            counts.loc[0]
        )

        buy_count = int(
            counts.loc[1]
        )

        if total > 0:

            sell_pct = (
                sell_count
                / total
                * 100
            )

            no_trade_pct = (
                no_trade_count
                / total
                * 100
            )

            buy_pct = (
                buy_count
                / total
                * 100
            )

        else:

            sell_pct = 0
            no_trade_pct = 0
            buy_pct = 0

        results.append(
            {
                "Threshold": threshold,
                "Rows": total,
                "SELL": sell_count,
                "SELL %": sell_pct,
                "NO TRADE": no_trade_count,
                "NO TRADE %": no_trade_pct,
                "BUY": buy_count,
                "BUY %": buy_pct,
            }
        )

    # ---------------------------------------------------------
    # DISPLAY RESULTS
    # ---------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    print("=" * 60)
    print("TARGET CLASS DISTRIBUTION")
    print("=" * 60)

    for _, row in results_df.iterrows():

        print()
        print(
            f"THRESHOLD: "
            f"{row['Threshold']:.2%}"
        )

        print(
            f"Usable rows : "
            f"{int(row['Rows'])}"
        )

        print(
            f"SELL        : "
            f"{int(row['SELL']):4} "
            f"({row['SELL %']:6.2f}%)"
        )

        print(
            f"NO TRADE    : "
            f"{int(row['NO TRADE']):4} "
            f"({row['NO TRADE %']:6.2f}%)"
        )

        print(
            f"BUY         : "
            f"{int(row['BUY']):4} "
            f"({row['BUY %']:6.2f}%)"
        )

    # ---------------------------------------------------------
    # COMPACT TABLE
    # ---------------------------------------------------------

    print()
    print("=" * 60)
    print("COMPARISON TABLE")
    print("=" * 60)

    display_df = results_df.copy()

    display_df["Threshold"] = (
        display_df["Threshold"] * 100
    ).map(
        lambda x: f"{x:.2f}%"
    )

    for column in [
        "SELL %",
        "NO TRADE %",
        "BUY %",
    ]:

        display_df[column] = display_df[
            column
        ].map(
            lambda x: f"{x:.2f}%"
        )

    print(
        display_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 60)
    print("THRESHOLD TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()